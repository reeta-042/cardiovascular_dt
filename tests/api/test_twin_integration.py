"""API tests for event-backed twin state and analysis refresh."""

import unittest
import uuid

from fastapi.testclient import TestClient

from app.main import app
from app.store import store
from sensor.binary_packet import encode_packet
from sensor.synthetic import build_synthetic_ecg_ppg


class TwinApiIntegrationTests(unittest.TestCase):
    def test_ehr_and_sensor_update_analysis_state(self):
        patient_id = str(uuid.uuid5(uuid.NAMESPACE_URL,
                                    "cardiotwin/api-twin-integration"))
        client = TestClient(app)
        hospital = client.post("/hospitals", json={"name": "Twin Test"})
        self.assertEqual(hospital.status_code, 201, hospital.text)
        hospital_id = hospital.json()["hospital_id"]
        created = client.post(
            f"/hospitals/{hospital_id}/patients",
            json={"patient_id": patient_id, "consent_status": "granted",
                  "retention_policy": "derived_only"})
        self.assertEqual(created.status_code, 201, created.text)
        record = client.post("/ehr/records", json={
            "patient_id": patient_id,
            "measurement_timestamp": 1_700_000_000.0,
            "structured_static": {
                "sbp": 148.0, "dbp": 94.0, "heart_rate": 78.0,
                "age": 61.0, "sex": "M",
            },
        })
        self.assertEqual(record.status_code, 201)

        ecg, ppg, _ = build_synthetic_ecg_ppg(
            1.2, 1.0, 75.0, 80.0, seed=13)
        packet = encode_packet(
            ecg, ppg, packet_id=str(uuid.uuid4()), patient_id=patient_id,
            device_id=str(uuid.uuid4()), capture_start_us=1700000000000000,
            sample_rate_hz=125)
        observed = client.post(
            "/sensor/observe", content=packet,
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(observed.status_code, 200, observed.text)

        analysis = client.get(f"/patients/{patient_id}/analysis")
        self.assertEqual(analysis.status_code, 200)
        body = analysis.json()
        self.assertEqual(body["event_count"], 2)
        self.assertEqual(body["twin_state"]["patient_id"], patient_id)
        self.assertEqual(body["prognosis"]["status"], "not_ready")
        self.assertEqual(body["prognosis"]["confidence"], "low")
        replayed = store.replay_twin_state(patient_id)
        self.assertIsNotNone(replayed)
        self.assertEqual(replayed.to_dict(), body["twin_state"])


if __name__ == "__main__":
    unittest.main()
