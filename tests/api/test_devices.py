"""Device pairing, binary upload authorization, and edge sync tests."""

from __future__ import annotations

import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import Mock

import httpx
from cryptography.exceptions import InvalidTag

from fastapi.testclient import TestClient

from app.db import session_scope
from app.main import app
from app.persistence_models import EdgeSyncRow
from app.store import store
from sensor.binary_packet import encode_packet, packet_sha256
from sensor.offline import CaptureQueue, check_capture
from sensor.synthetic import build_synthetic_ecg_ppg


class DeviceApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _admin(self):
        suffix = uuid.uuid4().hex[:12]
        reg = self.client.post("/auth/register", json={
            "email": f"dev-{suffix}@example.com",
            "password": "StrongPass1",
            "full_name": "Device Admin",
            "hospital_name": f"Device Hospital {suffix}",
        })
        self.assertEqual(reg.status_code, 201, reg.text)
        body = reg.json()
        return body, {"Authorization": f"Bearer {body['access_token']}"}

    def _packet(self, patient_id, device_id, seed=11):
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.2, 1.0, 75.0, 80.0,
                                              seed=seed)
        return encode_packet(
            ecg, ppg, packet_id=str(uuid.uuid4()), patient_id=patient_id,
            device_id=device_id, capture_start_us=1700000000000000,
            sample_rate_hz=125)

    def test_offline_capture_reopen_lost_ack_and_exact_report(self):
        admin, headers = self._admin()
        hid = admin["user"]["memberships"][0]["hospital_id"]
        pid = self.client.post(f"/hospitals/{hid}/patients", headers=headers, json={
            "full_name": "Queue test", "consent_status": "granted"}).json()["patient_id"]
        device = self.client.post(f"/hospitals/{hid}/devices", headers=headers,
                                  json={"label": "Clinic sensor", "model": "CT-1"}).json()
        did = device["device_id"]
        self.client.post(f"/devices/{did}/pair", headers=headers, json={"patient_id": pid})
        packet = self._packet(pid, did)
        other = self._packet(pid, did, seed=99)
        key = os.urandom(32)
        now = [100]
        self.assertFalse(check_capture(packet)["repeat"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "offline.sqlite"
            def reopen():
                return CaptureQueue(path, key, clock=lambda: now[0])
            queue = reopen()
            item = queue.enqueue(packet, patient_id=pid, device_id=did, consent_granted=True)
            self.assertEqual(reopen().enqueue(packet, patient_id=pid, device_id=did,
                                              consent_granted=True), item)
            self.assertNotIn(pid.encode(), path.read_bytes())
            with self.assertRaises(InvalidTag):
                CaptureQueue(path, os.urandom(32)).report(item, patient_id=pid)
            with self.assertRaises(PermissionError):
                queue.enqueue(packet, patient_id=pid, device_id=did, consent_granted=False)
            client = TestClient(app, base_url="https://testserver", follow_redirects=False,
                                headers=headers)
            lost = Mock(wraps=client, base_url=client.base_url, follow_redirects=False,
                        headers=client.headers)
            def lose_ack(*args, **kwargs):
                self.assertEqual(client.post(*args, **kwargs).status_code, 202)
                raise httpx.ReadTimeout("reply lost")
            lost.post.side_effect = lose_ack
            self.assertEqual(reopen().sync_one(lost)["retry_in_seconds"], 5)
            first = store.latest_observation(pid)
            self.assertIsNone(reopen().sync_one(client))
            now[0] += 6
            self.assertEqual(reopen().sync_one(client)["state"], "waiting")
            self.assertEqual(len(store.get_twin_events(pid)), 1)
            conflict = client.post("/sensor/uploads", content=other, headers={
                "Idempotency-Key": "ctb1:" + packet_sha256(packet)})
            self.assertEqual(conflict.status_code, 409)
            self.assertEqual(client.post("/sensor/uploads", content=other).status_code, 202)
            self.assertEqual(reopen().sync_one(client)["state"], "ready")
            self.assertEqual(reopen().report(item, patient_id=pid)["pressures"], first["pressures"])
            with self.assertRaises(PermissionError):
                queue.report(item, patient_id="other")
            queue.forget(item, patient_id=pid)
            self.assertEqual(queue.status(), [])

    def test_queue_holds_unmatched_receipt_and_blocks_overflow(self):
        pid, did = str(uuid.uuid4()), str(uuid.uuid4())
        with tempfile.TemporaryDirectory() as d:
            q = CaptureQueue(Path(d) / "clinic.sqlite", os.urandom(32), max_items=1)
            item = q.enqueue(self._packet(pid, did), patient_id=pid, device_id=did, consent_granted=True)
            with self.assertRaises(OverflowError):
                q.enqueue(self._packet(pid, did), patient_id=pid, device_id=did, consent_granted=True)
            client = Mock(base_url=httpx.URL("http://clinic"), follow_redirects=False, headers={})
            with self.assertRaises(ValueError):
                q.sync_one(client)
            client.base_url = httpx.URL("https://clinic")
            with self.assertRaises(PermissionError):
                q.sync_one(client)
            client.headers["Authorization"] = "Bearer test"
            client.post.return_value = httpx.Response(202, json={"patient_id": "other"})
            self.assertEqual(q.sync_one(client)["state"], "review")
            self.assertIsNone(q.sync_one(client))
            q.resume(item, patient_id=pid, consent_granted=True)
            self.assertEqual(q.status()[0]["state"], "queued")

    def test_sync_due_schedules_pending_report_without_reupload(self):
        pid, did = str(uuid.uuid4()), str(uuid.uuid4())
        data = self._packet(pid, did)
        receipt = {"patient_id": pid, "capture_start_us": 1700000000000000,
                   "packet_sha256": packet_sha256(data), "upload_id": str(uuid.uuid4())}
        with tempfile.TemporaryDirectory() as d:
            now = [100]
            queue = CaptureQueue(Path(d) / "clinic.sqlite", os.urandom(32), clock=lambda: now[0])
            item = queue.enqueue(data, patient_id=pid, device_id=did, consent_granted=True)
            client = Mock(base_url=httpx.URL("https://clinic"), follow_redirects=False,
                          headers={"Authorization": "Bearer test"})
            client.post.return_value = httpx.Response(202, json={**receipt, "status": "received"})
            client.get.side_effect = [
                httpx.Response(202, json={**receipt, "status": "waiting"}),
                httpx.Response(200, json={**receipt, "status": "ready", "observation_id": "test",
                                          "clinically_validated": False})]
            self.assertEqual([x["state"] for x in queue.sync_due(client)], ["waiting", "waiting"])
            self.assertIsNone(queue.report(item, patient_id=pid))
            self.assertEqual(queue.sync_due(client), [])
            now[0] += 15
            self.assertEqual(queue.sync_due(client)[0]["state"], "ready")
            self.assertEqual(queue.report(item, patient_id=pid)["upload_id"], receipt["upload_id"])
            self.assertEqual(client.post.call_count, 1)
            self.assertEqual(client.get.call_count, 2)

    def test_reassigned_kit_and_expired_consent_hold_uploads(self):
        admin, headers = self._admin()
        hid = admin["user"]["memberships"][0]["hospital_id"]
        a, b = [self.client.post(f"/hospitals/{hid}/patients", headers=headers, json={
            "full_name": name, "consent_status": "granted"}).json()["patient_id"]
            for name in ("First patient", "Second patient")]
        did = self.client.post(f"/hospitals/{hid}/devices", headers=headers, json={
            "label": "Shared sensor", "model": "CT-1"}).json()["device_id"]
        def assign(pid):
            r = self.client.post(f"/devices/{did}/pair", headers=headers, json={"patient_id": pid})
            self.assertEqual(r.status_code, 200, r.text)
        assign(a)
        data = self._packet(a, did)
        offline = {**headers, "X-Offline-Capture": "1"}
        assign(b)
        blocked = self.client.post("/sensor/uploads", content=data, headers=offline)
        self.assertEqual(blocked.status_code, 403)
        self.assertEqual(blocked.json()["error"]["code"], "device_not_paired")
        self.assertFalse(store.get_twin_events(b))
        self.assertFalse(store.get_twin_events(a))
        assign(a)
        uploaded = self.client.post("/sensor/uploads", content=data, headers=offline)
        self.assertEqual(uploaded.status_code, 202, uploaded.text)
        report = "/sensor/uploads/" + uploaded.json()["upload_id"] + "/report"
        self.assertEqual(self.client.get(report, headers=headers).status_code, 200)
        expired = self.client.post(f"/patients/{a}/consent", headers=headers, json={
            "consent_status": "granted", "expires_at": 1.0})
        self.assertEqual(expired.status_code, 200, expired.text)
        self.assertEqual(self.client.get(report, headers=headers).status_code, 403)
        self.assertEqual(self.client.get(f"/patients/{a}/cardiologist-dossier/pdf",
                                         headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/sensor/uploads", content=data,
                                          headers=offline).status_code, 403)
        self.assertEqual(len(store.get_twin_events(a)), 1)

    def test_pair_upload_and_edge_sync(self):
        admin, headers = self._admin()
        hospital_id = admin["user"]["memberships"][0]["hospital_id"]
        patient = self.client.post(
            f"/hospitals/{hospital_id}/patients", headers=headers,
            json={"full_name": "Device Patient", "consent_status": "granted"})
        self.assertEqual(patient.status_code, 201, patient.text)
        patient_id = patient.json()["patient_id"]
        device = self.client.post(
            f"/hospitals/{hospital_id}/devices", headers=headers,
            json={"label": "Band 1", "model": "CT-1"})
        self.assertEqual(device.status_code, 201, device.text)
        device_id = device.json()["device_id"]
        credential = device.json()["credential"]
        self.assertEqual(device.json()["status"], "unpaired")

        unpaired = self.client.post(
            "/sensor/observe", content=self._packet(patient_id, device_id),
            headers={**headers, "content-type": "application/octet-stream"})
        self.assertEqual(unpaired.status_code, 403)
        self.assertEqual(unpaired.json()["error"]["code"],
                         "device_not_paired")

        paired = self.client.post(f"/devices/{device_id}/pair",
                                  headers=headers,
                                  json={"patient_id": patient_id})
        self.assertEqual(paired.status_code, 200, paired.text)
        self.assertEqual(paired.json()["status"], "active")

        patient_devices = self.client.get(
            f"/patients/{patient_id}/devices", headers=headers)
        self.assertEqual(patient_devices.status_code, 200, patient_devices.text)
        self.assertEqual(len(patient_devices.json()), 1)

        uploaded = self.client.post(
            "/sensor/uploads", content=self._packet(patient_id, device_id),
            headers={**headers, "content-type": "application/octet-stream"})
        self.assertEqual(uploaded.status_code, 202, uploaded.text)
        self.assertEqual(uploaded.json()["status"], "processed")

        sync = self.client.post(
            "/edge/sync",
            headers={"X-Device-Id": device_id,
                     "X-Device-Credential": credential},
            files=[("files", ("packet.bin",
                              self._packet(patient_id, device_id, seed=12),
                              "application/octet-stream"))])
        self.assertEqual(sync.status_code, 200, sync.text)
        self.assertEqual(sync.json()["results"][0]["status"], "accepted")
        self.assertEqual(sync.json()["status"], "completed")
        self.assertTrue(sync.json()["sync_id"])
        second = self.client.post(
            "/edge/sync", headers={"X-Device-Id": device_id, "X-Device-Credential": credential},
            files=[("files", ("packet.bin", self._packet(patient_id, device_id, seed=16),
                              "application/octet-stream"))])
        self.assertFalse(second.json()["results"][0]["duplicate"])
        self.assertNotEqual(second.json()["results"][0]["upload_id"],
                            sync.json()["results"][0]["upload_id"])
        with session_scope() as session:
            stored = session.get(EdgeSyncRow, sync.json()["sync_id"])
            self.assertIsNotNone(stored)
            self.assertEqual(stored.status, "completed")
            self.assertEqual(stored.patient_id, patient_id)

        snapshot = self.client.get(
            f"/patients/{patient_id}/edge-snapshot", headers=headers)
        self.assertEqual(snapshot.status_code, 200, snapshot.text)
        self.assertEqual(snapshot.json()["patient_id"], patient_id)
        self.assertGreater(snapshot.json()["snapshot_version"], 0)
        self.assertEqual(snapshot.json()["snapshot"]["patient_id"], patient_id)

        audit = self.client.get(f"/patients/{patient_id}/audit",
                                headers=headers)
        self.assertEqual(audit.status_code, 200, audit.text)
        sync_entries = [entry for entry in audit.json()["entries"]
                        if entry["kind"] == "edge_sync"]
        self.assertTrue(sync_entries)
        self.assertEqual({row["payload"]["sync_id"] for row in sync_entries},
                         {sync.json()["sync_id"], second.json()["sync_id"]})

        patient_sync = self.client.post(
            f"/patients/{patient_id}/edge-sync",
            headers=headers,
            files=[("files", ("packet.bin",
                              self._packet(patient_id, device_id, seed=13),
                              "application/octet-stream"))])
        self.assertEqual(patient_sync.status_code, 200, patient_sync.text)
        sync_detail = self.client.get(
            f"/patients/{patient_id}/edge-sync/{patient_sync.json()['sync_id']}",
            headers=headers)
        self.assertEqual(sync_detail.status_code, 200, sync_detail.text)

        status = self.client.get("/edge/status", headers={
            "X-Device-Id": device_id, "X-Device-Credential": credential})
        self.assertEqual(status.status_code, 200, status.text)
        self.assertEqual(status.json()["device"]["patient_id"], patient_id)

        unpaired = self.client.post(f"/devices/{device_id}/unpair",
                                    headers=headers)
        self.assertEqual(unpaired.status_code, 200, unpaired.text)
        self.assertEqual(unpaired.json()["status"], "unpaired")
        self.assertIsNone(unpaired.json()["patient_id"])

        revoked = self.client.post(f"/devices/{device_id}/revoke",
                                   headers=headers)
        self.assertEqual(revoked.status_code, 200, revoked.text)
        denied = self.client.get("/edge/status", headers={
            "X-Device-Id": device_id, "X-Device-Credential": credential})
        self.assertEqual(denied.status_code, 401)


if __name__ == "__main__":
    unittest.main()
