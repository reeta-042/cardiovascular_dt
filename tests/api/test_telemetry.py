"""Tests for WebSocket real-time telemetry streaming, trends, and downsampling."""

from __future__ import annotations

import time
import unittest
import uuid

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.store import store
from sensor.feature_extraction import extract_features_with_quality
from sensor.synthetic import build_synthetic_ecg_ppg


class TelemetryApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def _setup_patient(self):
        suffix = uuid.uuid4().hex[:12]
        reg = self.client.post("/auth/register", json={
            "email": f"telem-{suffix}@example.com",
            "password": "StrongPass1",
            "full_name": "Telemetry Doctor",
            "hospital_name": f"Hospital {suffix}",
        })
        self.assertEqual(reg.status_code, 201, reg.text)
        admin = reg.json()
        token = admin["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        hospital_id = admin["user"]["memberships"][0]["hospital_id"]

        patient = self.client.post(
            f"/hospitals/{hospital_id}/patients", headers=headers,
            json={"full_name": "Telemetry Patient", "consent_status": "granted"})
        self.assertEqual(patient.status_code, 201, patient.text)
        patient_id = patient.json()["patient_id"]
        return admin, token, headers, patient_id

    def test_websocket_ping_pong_and_broadcast(self):
        _, token, _, patient_id = self._setup_patient()

        # Connect subscriber and publisher
        with self.client.websocket_connect(
                f"/ws/telemetry/{patient_id}?token={token}&role=subscriber") as sub_ws:
            # First message from subscriber connection is connected
            ack = sub_ws.receive_json()
            self.assertEqual(ack["type"], "connected")
            self.assertEqual(ack["role"], "subscriber")
            self.assertEqual(ack["patient_id"], patient_id)

            # Test ping / pong
            sub_ws.send_json({"type": "ping"})
            pong = sub_ws.receive_json()
            self.assertEqual(pong["type"], "pong")

            # Connect publisher in parallel
            with self.client.websocket_connect(
                    f"/ws/telemetry/{patient_id}?token={token}&role=publisher") as pub_ws:
                pub_ack = pub_ws.receive_json()
                self.assertEqual(pub_ack["type"], "connected")
                self.assertEqual(pub_ack["role"], "publisher")

                # Publisher broadcasts live sensor telemetry
                sample_data = {
                    "type": "live_samples",
                    "packet_index": 42,
                    "ecg": [0.12, 0.15, 0.18],
                    "ppg": [0.85, 0.88, 0.91],
                    "hr": 74,
                    "spo2": 99,
                    "temp_c": 36.6,
                }
                pub_ws.send_json(sample_data)

                # Subscriber receives the broadcasted telemetry
                received = sub_ws.receive_json()
                self.assertEqual(received["type"], "live_samples")
                self.assertEqual(received["packet_index"], 42)
                self.assertEqual(received["hr"], 74)
                self.assertEqual(received["spo2"], 99)

    def test_websocket_unauthorized_rejected(self):
        with self.assertRaises(Exception):
            with self.client.websocket_connect(
                    "/ws/telemetry/fake-pat?token=bad-token"):
                pass

    def test_vitals_trends_empty_and_populated(self):
        _, token, headers, patient_id = self._setup_patient()

        # 1. Empty trends test
        res_empty = self.client.get(
            f"/patients/{patient_id}/vitals/trends?window=7d&resolution=daily",
            headers=headers)
        self.assertEqual(res_empty.status_code, 200, res_empty.text)
        data_empty = res_empty.json()
        self.assertEqual(data_empty["patient_id"], patient_id)
        self.assertEqual(data_empty["window"], "7d")
        self.assertEqual(data_empty["summary"]["total_observations"], 0)
        self.assertEqual(data_empty["trends"], [])

        # 2. Populate synthetic observations
        now = time.time()
        for i in range(3):
            obs_id = f"obs-{uuid.uuid4().hex[:8]}"
            store.put_observation(patient_id, {
                "observation_id": obs_id,
                "patient_id": patient_id,
                "timestamp": now - (i * 3600),
                "theta_mean": [1.0 + (i * 0.05), 1.1, 72.0 + (i * 2), 70.0],
            })

        # 3. Query trends populated
        res = self.client.get(
            f"/patients/{patient_id}/vitals/trends?window=24h&resolution=hourly",
            headers=headers)
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["summary"]["total_observations"], 3)
        self.assertIsNotNone(data["summary"]["sbp_mean"])
        self.assertIsNotNone(data["summary"]["dbp_mean"])
        self.assertIsNotNone(data["summary"]["hr_mean"])
        self.assertGreaterEqual(len(data["trends"]), 1)

    def test_auto_downsampling_1000hz_and_250hz(self):
        # 30 seconds at 125 Hz = 3750 samples
        ecg_125, ppg_125, _ = build_synthetic_ecg_ppg(1.2, 1.0, 75.0, 80.0, seed=42)
        feats_125, info_125 = extract_features_with_quality(ecg_125, ppg_125, fs=125.0)

        # Upsample synthetic signals to 1000 Hz (30000 samples)
        t_125 = np.linspace(0, 30, len(ecg_125))
        t_1000 = np.linspace(0, 30, len(ecg_125) * 8)
        ecg_1000 = np.interp(t_1000, t_125, ecg_125)
        ppg_1000 = np.interp(t_1000, t_125, ppg_125)

        feats_1000, info_1000 = extract_features_with_quality(ecg_1000, ppg_1000, fs=1000.0)

        # Both should successfully produce 12 valid features
        self.assertEqual(len(feats_125), 12)
        self.assertEqual(len(feats_1000), 12)
        # HR extracted from 1000 Hz downsampled should be close to 75 bpm
        self.assertAlmostEqual(feats_1000[0], 75.0, delta=5.0)
        self.assertGreater(info_1000["quality"], 0.2)

        # Also test 250 Hz (7500 samples)
        t_250 = np.linspace(0, 30, len(ecg_125) * 2)
        ecg_250 = np.interp(t_250, t_125, ecg_125)
        ppg_250 = np.interp(t_250, t_125, ppg_125)

        feats_250, info_250 = extract_features_with_quality(ecg_250, ppg_250, fs=250.0)
        self.assertEqual(len(feats_250), 12)
        self.assertAlmostEqual(feats_250[0], 75.0, delta=5.0)


if __name__ == "__main__":
    unittest.main()
