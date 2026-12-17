"""Single-worker clinic gateway. The caller owns the key, login and network schedule.

Capture never requires a server. Each sync step does at most one HTTP request.
Only an authenticated user session may retrieve a capture report.
"""

import base64
import hmac
import json
import os
import sqlite3
import time
from contextlib import closing
from uuid import UUID

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from sensor.binary_packet import decode_packet, packet_sha256


def check_capture(data):
    """Local repeat prompt without model weights, cloud access or a BP estimate."""
    import numpy as np
    from fusion.bayesian_fusion import MIN_QUALITY
    from sensor.feature_extraction import extract_features_with_quality

    packet = decode_packet(data)
    if (not packet.metadata.has_ecg or not packet.metadata.has_ppg
            or len(packet.ecg) != len(packet.ppg)
            or np.ptp(packet.ecg) == 0 or np.ptp(packet.ppg) == 0):
        return {"repeat": True, "reason": "Check contact and record both channels together."}
    _, info = extract_features_with_quality(packet.ecg, packet.ppg, packet.metadata.sample_rate_hz)
    repeat = bool(info["hr_fallback"] or info["ptt_fallback"] or not info["quality"] >= MIN_QUALITY)
    return {"repeat": repeat, "quality": info["quality"], "paired_beats": info["valid_beats"]}


class CaptureQueue:
    def __init__(self, path, key: bytes, *, clock=time.time, max_items=500):
        if len(key) != 32:
            raise ValueError("Supply a separately managed random 32-byte key.")
        self.path, self.clock, self.max_items = path, clock, max_items
        self.cipher = AESGCM(key)
        self.lookup_key = hmac.digest(key, b"cardiosynx-queue-v1", "sha256")
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS captures (
                id TEXT PRIMARY KEY, acquired INTEGER NOT NULL, state TEXT NOT NULL,
                attempts INTEGER NOT NULL, retry_at REAL NOT NULL, encrypted BLOB NOT NULL
            )""")

    def _seal(self, item_id, state, payload):
        nonce = os.urandom(12)
        aad = f"v1:{item_id}:{state}".encode()
        return nonce + self.cipher.encrypt(nonce, json.dumps(payload).encode(), aad)

    def _open(self, row):
        item_id, state, data = row
        aad = f"v1:{item_id}:{state}".encode()
        return json.loads(self.cipher.decrypt(data[:12], data[12:], aad))

    def enqueue(self, data: bytes, *, patient_id, device_id, consent_granted: bool):
        if consent_granted is not True:
            raise PermissionError("Verify consent before storing a capture.")
        packet = decode_packet(data)
        meta = packet.metadata
        if str(meta.patient_id) != patient_id or str(meta.device_id) != device_id:
            raise ValueError("Check the patient and sensor pairing before saving.")
        item_id = hmac.digest(self.lookup_key, data, "sha256").hex()
        payload = {"patient_id": patient_id, "device_id": device_id,
                   "capture_start_us": meta.capture_start_us, "sha": packet_sha256(data),
                   "packet": base64.b64encode(data).decode()}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM captures WHERE id=?", (item_id,)).fetchone():
                return item_id
            if db.execute("SELECT COUNT(*) FROM captures").fetchone()[0] >= self.max_items:
                raise OverflowError("Queue full. Preserve pending captures and reconcile storage.")
            db.execute("INSERT INTO captures VALUES(?,?,?,0,0,?)",
                       (item_id, meta.capture_start_us, "queued", self._seal(item_id, "queued", payload)))
        return item_id

    def status(self):
        with closing(sqlite3.connect(self.path)) as db:
            return [dict(zip(("id", "state", "attempts", "retry_at"), row)) for row in
                    db.execute("SELECT id,state,attempts,retry_at FROM captures ORDER BY acquired")]

    def report(self, item_id, *, patient_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT id,state,encrypted FROM captures WHERE id=?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(item_id)
        payload = self._open(row)
        if payload["patient_id"] != patient_id:
            raise PermissionError("Wrong patient for this capture.")
        return payload.get("report")

    def forget(self, item_id, *, patient_id):
        """Explicit removal for consent withdrawal or a completed retention period."""
        self.report(item_id, patient_id=patient_id)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM captures WHERE id=?", (item_id,))

    def resume(self, item_id, *, patient_id, consent_granted):
        """Retry a held item after the operator checks consent, login and pairing."""
        if consent_granted is not True:
            raise PermissionError("Check current consent before retrying.")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id,state,encrypted FROM captures WHERE id=?", (item_id,)).fetchone()
            if not row or row[1] != "review":
                raise ValueError("Select an item held for review.")
            payload = self._open(row)
            if payload["patient_id"] != patient_id:
                raise PermissionError("Wrong patient for this capture.")
            state = "waiting" if "upload_id" in payload else "queued"
            db.execute("UPDATE captures SET state=?,attempts=0,retry_at=0,encrypted=? WHERE id=?",
                       (state, self._seal(item_id, state, payload), item_id))

    def sync_due(self, client, *, max_requests=16):
        """Run a bounded batch on connectivity events. Stop on a transport failure or hold."""
        results = []
        for _ in range(max_requests):
            item = self.sync_one(client)
            if item is None:
                break
            results.append(item)
            if item["state"] == "review" or item.get("network_retry"):
                break
        return results

    def sync_one(self, client):
        """Use a logged-in clinic httpx client with HTTPS, timeouts and redirects disabled."""
        from httpx import TransportError

        if client.base_url.scheme != "https" or client.follow_redirects:
            raise ValueError("Use the trusted HTTPS clinic origin with redirects disabled.")
        if not client.headers.get("Authorization", "").lower().startswith("bearer "):
            raise PermissionError("Sign in with the clinic user account before syncing.")
        now = self.clock()
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("""SELECT id,state,encrypted,attempts FROM captures
                WHERE state IN ('queued','waiting') AND retry_at<=?
                ORDER BY acquired, rowid LIMIT 1""", (now,)).fetchone()
        if not row:
            return None
        item_id, state, encrypted, attempts = row
        payload = self._open(row[:3])
        target = state
        delay = 0
        network_retry = False
        try:
            if state == "queued":
                response = client.post("/sensor/uploads", content=base64.b64decode(payload["packet"]),
                                       headers={"Content-Type": "application/octet-stream",
                                                "X-Offline-Capture": "1",
                                                "X-Patient-Id": payload["patient_id"],
                                                "X-Device-Id": payload["device_id"],
                                                "Idempotency-Key": "ctb1:" + payload["sha"]})
            else:
                response = client.get(f"/sensor/uploads/{payload['upload_id']}/report")
            code = response.status_code
            if code in (408, 429) or code >= 500:
                raise TimeoutError()
            if code not in (200, 202):
                target = "review"
            else:
                receipt = response.json()
                if not isinstance(receipt, dict) or (
                    receipt.get("patient_id") != payload["patient_id"]
                    or receipt.get("packet_sha256") != payload["sha"]
                    or receipt.get("capture_start_us") != payload["capture_start_us"]
                ):
                    raise ValueError("Receipt does not identify this capture.")
                if state == "queued":
                    upload_id = str(UUID(str(receipt.get("upload_id"))))
                    if receipt.get("status") not in ("processed", "received"):
                        target = "review"
                    else:
                        payload["upload_id"] = upload_id
                        target, attempts = "waiting", 0
                elif receipt.get("upload_id") != payload["upload_id"]:
                    raise ValueError("Unexpected report ID.")
                elif code == 202:
                    delay = 15
                elif (receipt.get("status") == "ready" and receipt.get("observation_id")
                      and receipt.get("clinically_validated") is False):
                    payload["report"] = receipt
                    del payload["packet"]
                    target = "ready"
                else:
                    target = "review"
        except (TransportError, OSError):
            network_retry = True
            delay = min(3600, 5 * 2 ** min(attempts, 10))
        except ValueError:
            target = "review"
        if delay:
            attempts += 1
            if attempts >= 20:
                target, delay = "review", 0
        # A crash before this commit leaves an idempotent retry. A deleted
        # capture must never reappear because an in-flight response arrived.
        with closing(sqlite3.connect(self.path)) as db, db:
            changed = db.execute("""UPDATE captures SET state=?,attempts=?,retry_at=?,encrypted=?
                WHERE id=? AND encrypted=?""", (target, attempts, now + delay,
                self._seal(item_id, target, payload), item_id, encrypted)).rowcount
        return {"id": item_id, "state": target if changed else "superseded",
                "retry_in_seconds": delay, "network_retry": network_retry}
