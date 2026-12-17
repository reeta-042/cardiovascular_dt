"""End-to-end API tests for streamlined EHR + Sensor workflow shortcuts.

Verifies that:
1. POST /ehr/records automatically caches the calibrated Windkessel EHR prior
   whenever a record validates (no manual POST /ehr/priors call required).
2. POST /sensor/uploads automatically fuses with any cached EHR prior using
   cardiosynx v2b (or falls back cleanly to sensor_only), saves fusion + report
   with full clinical scores, and returns live pressures/HR/fusion_mode inline.
3. Subsequent GET /patients/{id}/analysis and POST /patients/{id}/predict ({})
   reflect the fused cardiosynx state and clinical EHR scores automatically.
4. Safety contracts stay intact: rejected demographic-only records never cache
   a prior and still return 422 on strict POST /ehr/priors.
"""
from __future__ import annotations

import os
import tempfile
import unittest
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.store import store
from sensor.binary_packet import encode_packet
from sensor.synthetic import build_synthetic_ecg_ppg


class WorkflowShortcutTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env = patch.dict(os.environ, {
            "CARDIOTWIN_AUTH_REQUIRED": "false",
            "CARDIOTWIN_SLIM_MODE": "true",
            "CARDIOTWIN_INFERENCE_BACKEND": "numpy",
        })
        self._env.start()
        self.client = TestClient(app)
        hosp = self.client.post("/hospitals", json={"name": "Shortcut Clinic"})
        self.assertEqual(hosp.status_code, 201, hosp.text)
        self.hospital_id = hosp.json()["hospital_id"]

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def _create_patient(self, tag: str) -> str:
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"cardiotwin/shortcut/{tag}/{uuid.uuid4()}"))
        r = self.client.post(
            f"/hospitals/{self.hospital_id}/patients",
            json={
                "patient_id": pid,
                "consent_status": "granted",
                "retention_policy": "derived_only",
            },
        )
        self.assertEqual(r.status_code, 201, r.text)
        return pid

    def _packet(self, patient_id: str, seed: int = 11) -> bytes:
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.15, 1.05, 74.0, 80.0, seed=seed)
        return encode_packet(
            ecg,
            ppg,
            packet_id=str(uuid.uuid4()),
            patient_id=patient_id,
            device_id=str(uuid.uuid4()),
            capture_start_us=1_700_000_000_000_000 + seed * 1_000_000,
            sample_rate_hz=125,
        )

    def test_two_call_clinic_flow_auto_prior_and_auto_cardiosynx_fusion(self):
        """Clinician posts EHR once -> hardware uploads packet -> report & analysis ready."""
        pid = self._create_patient("two-call-clinic")

        # Call 1: Save EHR intake (NO manual POST /ehr/priors call)
        rec_res = self.client.post("/ehr/records", json={
            "patient_id": pid,
            "structured_static": {
                "sbp": 146.0,
                "dbp": 92.0,
                "heart_rate": 76.0,
                "age": 58.0,
                "sex": "M",
                "height_cm": 174.0,
                "weight_kg": 82.0,
                "creatinine": 1.1,
            },
            "context": {"smoker": False, "bp_treated": True},
        })
        self.assertEqual(rec_res.status_code, 201, rec_res.text)
        self.assertEqual(rec_res.json()["status"], "validated")
        # Prior must already be cached automatically
        cached_prior = store.get_prior(pid)
        self.assertIsNotNone(cached_prior)
        self.assertEqual(cached_prior["version"], "ehr-prior-v2-windkessel-calibrated")

        # Call 2: Upload 30s binary sensor capture (NO manual POST /predict call)
        up_res = self.client.post(
            "/sensor/uploads",
            content=self._packet(pid, seed=21),
            headers={"content-type": "application/octet-stream"},
        )
        self.assertEqual(up_res.status_code, 202, up_res.text)
        up = up_res.json()
        self.assertEqual(up["fusion_mode"], "cardiosynx_prior_aware")
        self.assertIsInstance(up["pressures"], dict)
        for key in ("SBP", "DBP", "MAP", "PP"):
            self.assertIn(key, up["pressures"])
        self.assertIsNotNone(up["hr_bpm"])
        self.assertIsNotNone(up["plausible"])

        # Dashboard/Analysis immediately reflects fused cardiosynx v2b report + clinical EHR scores
        ana_res = self.client.get(f"/patients/{pid}/analysis")
        self.assertEqual(ana_res.status_code, 200, ana_res.text)
        ana = ana_res.json()
        self.assertEqual(ana["report"]["model_version"], "cardiosynx.ckpt")
        self.assertTrue(ana["report"]["clinical"]["available"])
        self.assertIn("bp_category", ana["report"]["clinical"])
        self.assertIn("egfr", ana["report"]["clinical"])
        # Event-sourced twin state stays strictly replay-consistent
        replayed = store.replay_twin_state(pid)
        self.assertIsNotNone(replayed)
        self.assertEqual(replayed.to_dict(), ana["twin_state"])

        # Calling POST /predict with empty {} also retains clinical scores
        pred_res = self.client.post(f"/patients/{pid}/predict", json={})
        self.assertEqual(pred_res.status_code, 200, pred_res.text)
        pred = pred_res.json()
        self.assertEqual(pred["fusion"]["provenance"]["mode"], "cardiosynx_prior_aware")
        self.assertTrue(pred["report"]["clinical"]["available"])

    def test_sensor_only_then_upgrade_when_ehr_arrives(self):
        """Walk-up sensor scan works in 1 call; later EHR upgrades next scan automatically."""
        pid = self._create_patient("sensor-then-ehr")

        # First scan: zero EHR -> auto sensor_only
        up1 = self.client.post(
            "/sensor/uploads",
            content=self._packet(pid, seed=31),
            headers={"content-type": "application/octet-stream"},
        )
        self.assertEqual(up1.status_code, 202, up1.text)
        body1 = up1.json()
        self.assertEqual(body1["fusion_mode"], "sensor_only")
        self.assertIn("SBP", body1["pressures"])

        ana1 = self.client.get(f"/patients/{pid}/analysis")
        self.assertEqual(ana1.status_code, 200, ana1.text)
        self.assertEqual(ana1.json()["report"]["model_version"], "cardiosynx_sensor.ckpt")
        self.assertFalse(ana1.json()["report"]["clinical"]["available"])

        # Later: clinician adds intake cuff vitals -> prior cached automatically
        rec = self.client.post("/ehr/records", json={
            "patient_id": pid,
            "structured_static": {"sbp": 134.0, "dbp": 86.0, "heart_rate": 72.0, "age": 52.0, "sex": "F"},
        })
        self.assertEqual(rec.status_code, 201, rec.text)

        # Next scan automatically upgrades to cardiosynx_prior_aware
        up2 = self.client.post(
            "/sensor/uploads",
            content=self._packet(pid, seed=32),
            headers={"content-type": "application/octet-stream"},
        )
        self.assertEqual(up2.status_code, 202, up2.text)
        self.assertEqual(up2.json()["fusion_mode"], "cardiosynx_prior_aware")

        ana2 = self.client.get(f"/patients/{pid}/analysis")
        self.assertEqual(ana2.status_code, 200, ana2.text)
        self.assertEqual(ana2.json()["report"]["model_version"], "cardiosynx.ckpt")
        self.assertTrue(ana2.json()["report"]["clinical"]["available"])

    def test_rejected_demographic_only_record_does_not_cache_prior(self):
        """Safety check: age/sex/smoker without cuff BP stays rejected & runs sensor_only."""
        pid = self._create_patient("demo-only-rejected")

        rec = self.client.post("/ehr/records", json={
            "patient_id": pid,
            "structured_static": {"age": 45.0, "sex": "F"},
            "context": {"smoker": True},
        })
        self.assertEqual(rec.status_code, 201, rec.text)
        self.assertEqual(rec.json()["status"], "rejected")
        self.assertIsNone(store.get_prior(pid))

        # Strict /ehr/priors remains 422 prior_blocked
        pr = self.client.post("/ehr/priors", json={"record_id": rec.json()["record_id"]})
        self.assertEqual(pr.status_code, 422)
        self.assertEqual(pr.json()["error"]["code"], "prior_blocked")

        # Sensor upload gracefully runs sensor_only
        up = self.client.post(
            "/sensor/uploads",
            content=self._packet(pid, seed=41),
            headers={"content-type": "application/octet-stream"},
        )
        self.assertEqual(up.status_code, 202, up.text)
        self.assertEqual(up.json()["fusion_mode"], "sensor_only")


if __name__ == "__main__":
    unittest.main()
