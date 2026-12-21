"""Device pairing, binary upload authorization, and edge sync tests."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

import httpx
from cryptography.exceptions import InvalidTag
from fastapi.testclient import TestClient

from app.db import session_scope
from app.main import app
from app.persistence_models import EdgeSyncRow
from app.security.rate_limit import reset_rate_limits
from app.store import store
from deployment.config import Settings, settings
from sensor.binary_packet import encode_packet, packet_sha256
from sensor.offline import CaptureQueue, check_capture
from sensor.synthetic import build_synthetic_ecg_ppg


class DeviceApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        reset_rate_limits()

    def _enable_test_clinic(self, hid):
        with patch.dict(os.environ, {"CARDIOTWIN_UNPAIRED_TEST_HOSPITALS": f" {hid} "}):
            config = Settings()
        config = replace(settings, auth_required=True,
                         unpaired_test_hospitals=config.unpaired_test_hospitals)
        for module in ("app.routers.sensor", "app.services.tenants", "app.security.principal"):
            self.enterContext(patch(module + ".settings", config))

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

    def _packet(self, patient_id, device_id, seed=11, captured_us=1700000000000000):
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.2, 1.0, 75.0, 80.0,
                                              seed=seed)
        return encode_packet(
            ecg, ppg, packet_id=str(uuid.uuid4()), patient_id=patient_id,
            device_id=device_id, capture_start_us=captured_us,
            sample_rate_hz=125)

    def _link_patient(self, hospital_id, staff):
        link = self.client.post(f"/hospitals/{hospital_id}/link-codes", headers=staff,
                                json={"max_uses": 1, "ttl_days": 1}).json()
        login = self.client.post("/auth/register", json={
            "email": f"demo-{uuid.uuid4().hex}@example.com",
            "password": "StrongPass1", "account_type": "patient"}).json()
        auth = {"Authorization": f"Bearer {login['access_token']}"}
        linked = self.client.post("/users/link-hospital", headers=auth, json={"code": link["code"]})
        self.assertEqual(linked.status_code, 200)
        return linked.json()["patient_id"], auth

    def test_patient_claim_record_release_and_reuse(self):
        admin, staff = self._admin()
        hid = admin["user"]["memberships"][0]["hospital_id"]
        inventory = f"/hospitals/{hid}/devices"
        kit = self.client.post(inventory, headers=staff, json={
            "label": "Demo 01", "model": "CT-1", "metadata": {"serial": "PRIVATE"}})
        self.assertEqual(kit.status_code, 201)
        did = kit.json()["device_id"]
        self.assertEqual(uuid.UUID(did).version, 4)
        self.assertEqual(kit.json()["status"], "unpaired")
        p1, a = self._link_patient(hid, staff)
        p2, b = self._link_patient(hid, staff)
        devices = f"/patients/{p1}/devices"
        other = f"/patients/{p2}/devices"
        pair = f"{devices}/{did}/pair"
        unpair = f"{devices}/{did}/unpair"
        self.assertEqual(self.client.get(devices, headers=a).json(), [])
        self.assertEqual(self.client.get(devices + "/available", headers=a).json(), [
            {"device_id": did, "label": "Demo 01", "model": "CT-1"}])
        self.assertEqual(self.client.post(pair, headers=b).status_code, 403)
        self.assertEqual(self.client.post(pair, headers=staff).status_code, 403)
        first = self.client.post(pair, headers=a)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["patient_id"], p1)
        self.assertNotIn("PRIVATE", first.text)
        self.assertNotIn("credential", first.json())
        self.assertNotIn("PRIVATE", self.client.get(devices, headers=a).text)
        self.assertIn("PRIVATE", self.client.get(inventory, headers=staff).text)
        self.assertEqual(self.client.post(pair, headers=a).json()["paired_at"], first.json()["paired_at"])
        self.assertEqual(self.client.get(devices, headers=a).json()[0]["status"], "active")
        self.assertEqual(self.client.get(other + "/available", headers=b).json(), [])
        for path in (inventory, f"/devices/{did}", devices, devices + "/available"):
            self.assertEqual(self.client.get(path, headers=b).status_code, 403)
        for action in ("pair", "unpair"):
            conflict = self.client.post(f"{other}/{did}/{action}", headers=b)
            self.assertEqual(conflict.status_code, 409)
            self.assertNotIn(p1, conflict.text)
            self.assertEqual(self.client.post(f"/devices/{did}/{action}", headers=b,
                                              json={"patient_id": p2}).status_code, 403)
        packet = self._packet(p1, did, captured_us=int(time.time() - 60) * 1_000_000)
        upload = self.client.post("/sensor/uploads", headers=a, content=packet)
        self.assertEqual(upload.status_code, 202, upload.text)
        self.assertEqual(upload.json()["status"], "processed")
        self.assertEqual(upload.json()["device_pairing"], "paired")
        self.assertEqual(self.client.post(unpair, headers=a).status_code, 200)
        self.assertEqual(self.client.get(devices, headers=a).json(), [])
        self.assertEqual(self.client.get(other + "/available", headers=b).json()[0]["device_id"], did)
        reassigned = self.client.post(f"{other}/{did}/pair", headers=b).json()
        self.assertEqual(reassigned["patient_id"], p2)
        self.assertIsNone(reassigned["last_seen_at"])
        self.assertEqual(self.client.post(unpair, headers=a).status_code, 409)
        self.assertEqual(self.client.post("/sensor/uploads", headers=a, content=packet).status_code, 403)

    def test_hardware_uuid_is_used_for_registration_pairing_and_recording(self):
        admin, staff = self._admin()
        hid = admin["user"]["memberships"][0]["hospital_id"]
        inventory = f"/hospitals/{hid}/devices"
        pid, auth = self._link_patient(hid, staff)
        devices = f"/patients/{pid}/devices"
        did = str(uuid.uuid4())
        body = {"device_id": did.upper(), "label": "Demo", "metadata": {"serial": "private"}}
        self.assertEqual(self.client.post(inventory, headers=auth, json=body).status_code, 403)
        response = self.client.post(inventory, headers=staff, json=body)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["device_id"], did)
        free = self.client.get(devices + "/available", headers=auth).json()
        self.assertEqual(free, [{"device_id": did, "label": "Demo", "model": None}])
        paired = self.client.post(f"{devices}/{did.upper()}/pair", headers=auth)
        self.assertEqual(paired.json()["device_id"], did)
        other, other_staff = self._admin()
        other_hid = other["user"]["memberships"][0]["hospital_id"]
        for path, headers in ((inventory, staff), (f"/hospitals/{other_hid}/devices", other_staff)):
            replay = self.client.post(path, headers=headers, json={"device_id": did})
            self.assertEqual(replay.status_code, 409, replay.text)
            self.assertEqual(replay.json()["error"]["code"], "device_already_registered")
            self.assertNotIn(pid, replay.text)
            self.assertNotIn(response.json()["credential"], replay.text)
        self.assertEqual(self.client.get(f"/devices/{did}", headers=staff).json()["patient_id"], pid)
        capture = self._packet(pid, did, captured_us=int(time.time() - 60) * 1_000_000)
        upload = self.client.post("/sensor/uploads", headers=auth,
                                  data={"device_id": did.upper(), "patient_id": pid},
                                  files={"file": ("capture.bin", capture)})
        self.assertEqual(upload.status_code, 202, upload.text)
        self.assertEqual(upload.json()["device_pairing"], "paired")
        self.assertEqual(upload.json()["device_id"], did)
        report = f"/sensor/uploads/{upload.json()['upload_id']}/report"
        self.assertEqual(self.client.get(report, headers=staff).status_code, 200)
        for invalid in (str(uuid.UUID(int=0)), "not-a-uuid", ""):
            self.assertEqual(self.client.post(inventory, headers=staff, json={"device_id": invalid}).status_code, 422)

    def test_simultaneous_patient_claims_have_one_winner(self):
        admin, staff = self._admin()
        hid = admin["user"]["memberships"][0]["hospital_id"]
        kit = self.client.post(f"/hospitals/{hid}/devices", headers=staff, json={"label": "Only kit"}).json()
        did = kit["device_id"]
        patients = [self._link_patient(hid, staff) for _ in range(2)]
        ready = Barrier(2, timeout=10)

        def claim(patient):
            pid, headers = patient
            ready.wait()
            return self.client.post(f"/patients/{pid}/devices/{did}/pair", headers=headers)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(claim, patients))
        self.assertEqual(sorted(r.status_code for r in responses), [200, 409])
        winner = next(r.json()["patient_id"] for r in responses if r.status_code == 200)
        self.assertEqual(self.client.get(f"/devices/{did}", headers=staff).json()["patient_id"], winner)

    def test_patient_pairing_scoped_to_operational_kits_and_active_consent(self):
        admin, staff = self._admin()
        hid = admin["user"]["memberships"][0]["hospital_id"]
        p1, auth = self._link_patient(hid, staff)
        other, other_staff = self._admin()
        foreign = other["user"]["memberships"][0]["hospital_id"]
        devices = f"/patients/{p1}/devices"

        def create(hospital, user):
            return self.client.post(f"/hospitals/{hospital}/devices", headers=user,
                                    json={}).json()["device_id"]

        excluded = [create(foreign, other_staff)]
        for status in ("maintenance", "inactive", "revoked"):
            did = create(hid, staff)
            if status == "revoked":
                self.client.post(f"/devices/{did}/revoke", headers=staff)
            else:
                self.client.patch(f"/devices/{did}", headers=staff, json={"status": status})
            excluded.append(did)
        self.assertEqual(self.client.get(devices + "/available", headers=auth).json(), [])
        for did in excluded:
            self.assertEqual(self.client.post(f"{devices}/{did}/pair", headers=auth).status_code, 409)
        did = create(hid, staff)
        self.assertEqual(self.client.post(f"{devices}/{did}/pair", headers=auth).status_code, 200)
        self.client.post(f"/patients/{p1}/consent", headers=staff,
                         json={"consent_status": "granted", "expires_at": 1.0})
        expired = self.client.post("/sensor/uploads", headers=auth, content=self._packet(p1, did))
        self.assertEqual(expired.status_code, 403)
        self.assertEqual(expired.json()["error"]["code"], "consent_required")
        self.assertEqual(self.client.post(f"{devices}/{did}/unpair", headers=auth).status_code, 200)
        self.assertEqual(self.client.post(f"{devices}/{did}/pair", headers=auth).json()["error"]["code"],
                         "consent_required")

    def test_unpaired_test_clinic_patient_to_doctor(self):
        admin, staff = self._admin()
        hid = admin["user"]["memberships"][0]["hospital_id"]
        self._enable_test_clinic(hid)
        link = self.client.post(f"/hospitals/{hid}/link-codes", headers=staff, json={
            "max_uses": 1, "doctor_id": admin["user"]["id"]}).json()
        login = self.client.post("/auth/register", json={
            "email": f"wearable-{uuid.uuid4().hex}@example.com",
            "password": "StrongPass1", "account_type": "patient"}).json()
        patient = {"Authorization": f"Bearer {login['access_token']}"}
        pid = self.client.post("/users/link-hospital", headers=patient,
                               json={"code": link["code"]}).json()["patient_id"]
        chart = f"/patients/{pid}"
        self.assertFalse(self.client.get(chart, headers=patient).json()["device_pairing_required"])
        board = f"/hospitals/{hid}/triage?assigned_to_me=true"

        def triage():
            response = self.client.get(board, headers=staff)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn("no-store", response.headers["cache-control"])
            rows = response.json()["patients"]
            self.assertEqual([row["patient_id"] for row in rows], [pid])
            return rows[0]

        self.assertIsNone(triage()["last_observation_time"])
        self.assertEqual(self.client.get(board, headers=patient).status_code, 403)
        ws = f"/ws/telemetry/{pid}"
        with self.client.websocket_connect(
                f"{ws}?role=subscriber&token={admin['access_token']}") as monitor, \
                self.client.websocket_connect(
                    f"{ws}?role=publisher&token={login['access_token']}") as phone:
            self.assertEqual(monitor.receive_json()["role"], "subscriber")
            self.assertEqual(phone.receive_json()["role"], "publisher")
            phone.send_json({"type": "telemetry", "ecg": [0, 2, 0], "ppg": [0, 1, 0]})
            self.assertEqual(phone.receive_json()["subscribers_reached"], 1)
            self.assertEqual(monitor.receive_json()["patient_id"], pid)
        self.assertIsNone(triage()["last_observation_time"])
        did = str(uuid.uuid4())
        start = int(time.time()) - 300
        packet = self._packet(pid, did, captured_us=start * 1_000_000)
        form = {"patient_id": pid, "device_id": did, "idempotency_key": str(uuid.uuid4())}
        first = self.client.post("/sensor/uploads", headers=patient, data=form,
                                 files={"file": ("capture.bin", packet)})
        self.assertEqual(first.status_code, 202, first.text)
        body = first.json()
        self.assertEqual(body["device_pairing"], "unpaired_test")
        self.assertEqual(body["status"], "processed")
        self.assertTrue(body["plausible"])
        self.assertEqual(self.client.get(f"/sensor/uploads/{body['upload_id']}/report",
                                         headers=staff).status_code, 200)
        row = triage()
        self.assertEqual(row["reading_source"], "research_estimate")
        self.assertEqual(row["last_observation_time"], start)
        self.assertEqual(row["risk_category"], "Unknown")
        self.assertFalse(row["has_emergency_alert"])
        self.assertIsNone(row["latest_clinic_cuff"])

        saved = self.client.post("/ehr/records", headers=patient, json={
            "patient_id": pid, "measurement_timestamp": start + 45,
            "structured_static": {"sbp": 120, "dbp": 80, "heart_rate": 72,
                                  "age": 54, "sex": "F"}})
        self.assertEqual(saved.status_code, 201, saved.text)
        row = triage()
        self.assertIsNone(row["latest_clinic_cuff"])
        self.assertEqual(row["latest_recorded_bp"]["sbp"], 120)
        self.assertIsNone(row["latest_recorded_bp"]["bp_source"])
        self.assertEqual(row["risk_category"], "Unknown")
        for role, path in ((staff, "/analysis"), (patient, "/reports")):
            bundle = self.client.get(chart + path, headers=role).json()
            self.assertEqual(bundle["care_plan"]["latest_recorded_bp"], row["latest_recorded_bp"])
            self.assertIn("120/80", bundle["report"]["clinician_summary"]["text"])
            self.assertIn("120/80", bundle["report"]["patient_summary"]["text"])

        cuff = self.client.post("/ehr/records", headers=staff, json={
            "patient_id": pid, "measurement_timestamp": start + 60,
            "structured_static": {"sbp": 148, "dbp": 92, "heart_rate": 75,
                                  "age": 54, "sex": "M"},
            "care_context": {"bp_source": "clinic_cuff"}})
        self.assertEqual(cuff.status_code, 201, cuff.text)
        self.assertEqual(triage()["reading_source"], "clinic_cuff")
        second = self._packet(pid, did, seed=12, captured_us=(start + 120) * 1_000_000)
        sync = self.client.post("/sensor/uploads/sync", headers=patient,
                                files={"files": ("new.bin", second)}).json()["results"][0]
        self.assertEqual(sync["status"], "accepted", sync)
        row = triage()
        self.assertEqual(row["last_observation_time"], start + 120)
        self.assertEqual(row["reading_source"], "research_estimate")
        self.assertEqual(row["latest_sbp"], sync["upload"]["pressures"]["SBP"])
        self.assertEqual(row["latest_hr"], sync["upload"]["hr_bpm"])
        self.assertEqual(row["latest_clinic_cuff"]["sbp"], 148)
        self.assertEqual(row["latest_recorded_bp"]["bp_source"], "clinic_cuff")
        self.assertEqual(row["risk_category"], "Stage 2")
        filtered = self.client.get(f"/hospitals/{hid}/triage", headers=staff,
                                   params={"assigned_to_me": True,
                                           "risk_category": "Hypertension Stage 2"})
        self.assertEqual([item["patient_id"] for item in filtered.json()["patients"]], [pid])

        late = self._packet(pid, did, seed=13, captured_us=(start + 30) * 1_000_000)
        edge = self.client.post(chart + "/edge-sync", headers=staff,
                                files={"files": ("older.bin", late)})
        self.assertEqual(edge.json()["results"][0]["status"], "accepted")
        self.assertEqual(triage()["last_observation_time"], start + 120)
        self.assertEqual(self.client.get(chart + "/devices", headers=patient).json(), [])
        self.assertEqual(self.client.get(chart + "/sensor-uploads",
                                         headers=patient).json()["count"], 3)
        route = chart + "/cardiologist-dossier/pdf?download=true"
        self.assertEqual(self.client.get(route, headers=patient).status_code, 403)
        self.assertEqual(self.client.get(route, headers=staff).status_code, 200)
        # Turning off the exception must also block retries of earlier test packets.
        strict = replace(settings, auth_required=True, unpaired_test_hospitals=())
        with patch("app.routers.sensor.settings", strict):
            retry = self.client.post("/sensor/uploads", headers=patient, content=packet)
            self.assertEqual(retry.status_code, 403)
            self.assertEqual(retry.json()["error"]["code"], "device_not_paired")
        self.client.post(chart + "/consent", headers=staff,
                         json={"consent_status": "granted", "expires_at": 1.0})
        expired = self.client.post("/sensor/uploads", headers=patient, content=packet)
        self.assertEqual(expired.status_code, 403)
        self.assertEqual(expired.json()["error"]["code"], "consent_required")
        held = self.client.post("/sensor/uploads/sync", headers=patient,
                                files={"files": ("offline.bin", packet)}).json()["results"][0]
        self.assertEqual(held["error"]["code"], "consent_required")

    def test_unpaired_exception_respects_access_device_state_and_clinic(self):
        admin, headers = self._admin()
        hid = admin["user"]["memberships"][0]["hospital_id"]
        other, outside = self._admin()
        other_hid = other["user"]["memberships"][0]["hospital_id"]
        self._enable_test_clinic(hid)

        def chart(hospital, auth):
            return self.client.post(f"/hospitals/{hospital}/patients", headers=auth,
                                    json={"consent_status": "granted"}).json()["patient_id"]

        pid, second, foreign = chart(hid, headers), chart(hid, headers), chart(other_hid, outside)
        self.assertTrue(self.client.get(f"/patients/{foreign}", headers=outside)
                        .json()["device_pairing_required"])
        device = self.client.post(f"/hospitals/{hid}/devices", headers=headers, json={}).json()
        did = device["device_id"]
        packet = self._packet(pid, did)
        capture = self.client.post("/sensor/observe", headers=headers, content=packet)
        self.assertEqual(capture.status_code, 200, capture.text)
        self.assertEqual(self.client.get(f"/devices/{did}", headers=headers).json()["status"],
                         "unpaired")
        self.assertEqual(self.client.get("/edge/status", headers={
            "X-Device-Id": did, "X-Device-Credential": device["credential"]}).status_code, 401)
        self.assertEqual(self.client.post("/sensor/uploads", content=packet).status_code, 401)
        self.assertEqual(self.client.post("/sensor/uploads", headers=outside,
                                          content=packet).status_code, 403)
        wrong_id = self.client.post("/sensor/uploads", headers={
            **headers, "X-Device-Id": str(uuid.uuid4())}, content=packet)
        self.assertEqual(wrong_id.status_code, 422)
        self.assertEqual(wrong_id.json()["error"]["code"], "device_mismatch")
        forgery = self.client.post("/sensor/uploads", headers=outside, data={"hospital_id": hid},
                                   files={"file": ("forged.bin", self._packet(foreign, str(uuid.uuid4())))})
        self.assertEqual(forgery.status_code, 403)
        self.assertEqual(forgery.json()["error"]["code"], "device_not_paired")
        foreign_did = self.client.post(f"/hospitals/{other_hid}/devices", headers=outside,
                                       json={}).json()["device_id"]
        self.assertEqual(self.client.post("/sensor/uploads", headers=headers,
                         content=self._packet(pid, foreign_did)).status_code, 403)
        denied = self.client.post(f"/patients/{pid}/edge-sync", headers=headers,
                                  files={"files": ("foreign.bin", self._packet(pid, foreign_did))})
        self.assertEqual(denied.json()["results"][0]["error"]["code"], "device_not_paired")
        for status in ("inactive", "maintenance"):
            self.client.patch(f"/devices/{did}", headers=headers, json={"status": status})
            self.assertEqual(self.client.post("/sensor/uploads", headers=headers,
                                              content=packet).status_code, 403)
        self.client.post(f"/devices/{did}/pair", headers=headers, json={"patient_id": second})
        self.assertEqual(self.client.post("/sensor/uploads", headers=headers,
                                          content=packet).status_code, 403)
        self.client.post(f"/devices/{did}/revoke", headers=headers)
        self.assertEqual(self.client.post("/sensor/uploads", headers=headers,
                         content=self._packet(second, did)).status_code, 403)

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
