"""Device pairing, binary upload authorization, and edge sync tests."""

from __future__ import annotations

import unittest
import uuid

from fastapi.testclient import TestClient

from app.db import session_scope
from app.main import app
from app.persistence_models import EdgeSyncRow
from sensor.binary_packet import encode_packet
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
        with session_scope() as session:
            stored = session.get(EdgeSyncRow, sync.json()["sync_id"])
            self.assertIsNotNone(stored)
            self.assertEqual(stored.status, "completed")
            self.assertEqual(stored.patient_id, patient_id)

        snapshot = self.client.get(
            f"/patients/{patient_id}/edge-snapshot", headers=headers)
        self.assertEqual(snapshot.status_code, 200, snapshot.text)
        self.assertEqual(snapshot.json()["patient_id"], patient_id)

        audit = self.client.get(f"/patients/{patient_id}/audit",
                                headers=headers)
        self.assertEqual(audit.status_code, 200, audit.text)
        sync_entries = [entry for entry in audit.json()["entries"]
                        if entry["kind"] == "edge_sync"]
        self.assertTrue(sync_entries)
        self.assertEqual(sync_entries[0]["payload"]["sync_id"],
                         sync.json()["sync_id"])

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
