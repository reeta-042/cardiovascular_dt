"""Gate 9 API tests: stage separation, auth, contracts, full pipeline."""

from __future__ import annotations

import os
import time
import unittest
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app, create_app
from deployment.config import settings
from physiology.numerical_windkessel import pressure_dict
from sensor.binary_packet import encode_packet
from sensor.binary_packet_schema import PacketFlag
from sensor.synthetic import build_synthetic_ecg_ppg

PATIENT = str(uuid.uuid5(uuid.NAMESPACE_URL, "cardiotwin/api-test-patient"))
FLOW_PATIENT = str(uuid.uuid5(uuid.NAMESPACE_URL, "cardiotwin/flow-patient"))
DEVICE_ID = str(uuid.uuid5(uuid.NAMESPACE_URL, "cardiotwin/test-device"))
STATIC = {"sbp": 148.0, "dbp": 94.0, "heart_rate": 78.0, "age": 61.0,
          "sex": "M", "creatinine": 1.1, "weight_kg": 84.0,
          "height_cm": 176.0}
PRIOR = {
    "mean": [1.2, 1.0, 75.0, 80.0],
    "covariance": [[0.04, 0.0, 0.0, 0.0], [0.0, 0.02, 0.0, 0.0],
                   [0.0, 0.0, 25.0, 0.0], [0.0, 0.0, 0.0, 100.0]],
    "quality": 0.8,
    "version": "ehr-prior-v1",
    "timestamp": 1_700_000_000.0,
    "source": "ehr",
}
SENSOR = {
    "theta_mean": [1.45, 0.88, 82.0, 92.0],
    "theta_cov": [[0.02, 0.0, 0.0, 0.0], [0.0, 0.01, 0.0, 0.0],
                  [0.0, 0.0, 9.0, 0.0], [0.0, 0.0, 0.0, 50.0]],
    "quality": 0.7,
    "source": "sensor",
}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        created = cls.client.post("/hospitals", json={"name": "API Test"})
        assert created.status_code == 201, created.text
        cls.hospital_id = created.json()["hospital_id"]
        cls._ensure_patient(PATIENT)
        cls._ensure_patient("auth-patient")

    @classmethod
    def _ensure_patient(cls, patient_id):
        r = cls.client.post(
            f"/hospitals/{cls.hospital_id}/patients",
            json={"patient_id": patient_id, "consent_status": "granted",
                  "retention_policy": "raw_30d"})
        assert r.status_code in (201, 409), r.text

    @classmethod
    def _packet(cls, patient_id=PATIENT, fs=125, seed=3, flags=0):
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.2, 1.0, 75.0, 80.0, seed=seed)
        return encode_packet(
            ecg, ppg,
            packet_id=str(uuid.uuid4()), patient_id=patient_id,
            device_id=DEVICE_ID, capture_start_us=time.time_ns() // 1000,
            sample_rate_hz=fs, flags=flags)

    def _record(self, patient_id=PATIENT, **overrides):
        self._ensure_patient(patient_id)
        body = {"patient_id": patient_id, "structured_static": dict(STATIC),
                "context": {"bp_treated": True}}
        body.update(overrides)
        return self.client.post("/ehr/records", json=body)

    def test_health_is_open_and_reports_components(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["components"]["numpy"]["ok"])
        if settings.slim_mode:
            self.assertEqual(body["mode"], "slim_numpy")
            self.assertFalse(body["components"]["tesseract_binary"]["required"])
            for name in ("sensor_weights", "cardiosynx_weights", "feature_stats"):
                self.assertTrue(body["artifacts"][name]["ok"])
        else:
            self.assertTrue(body["components"]["tesseract_binary"]["ok"])
            self.assertTrue(body["artifacts"]["sensor_backbone"]["present"])
        self.assertIn("validation_status", body)
        self.assertEqual(body["validation_status"], {"deterministic": "True"})

    def test_liveness_and_readiness_are_open(self):
        live = self.client.get("/health/live")
        self.assertEqual(live.status_code, 200)
        self.assertEqual(live.json()["status"], "ok")

        ready = self.client.get("/health/ready")
        self.assertEqual(ready.status_code, 200)
        body = ready.json()
        self.assertTrue(body["ready"])
        self.assertEqual(body["status"], "ready")
        self.assertIn("components", body)
        self.assertIn("artifacts", body)

    def test_slim_mode_readiness_passes_and_serves_with_numpy_backend(self):
        with patch.dict(os.environ, {
            "CARDIOTWIN_SLIM_MODE": "true",
            "CARDIOTWIN_INFERENCE_BACKEND": "numpy",
        }):
            health = self.client.get("/health")
            self.assertEqual(health.status_code, 200)
            hbody = health.json()
            self.assertEqual(hbody["status"], "ok")
            self.assertEqual(hbody["mode"], "slim_numpy")
            self.assertTrue(hbody["artifacts"]["sensor_weights"]["ok"])
            self.assertTrue(hbody["artifacts"]["cardiosynx_weights"]["ok"])
            self.assertFalse(hbody["components"]["mindspore"]["required"])
            self.assertFalse(hbody["components"]["easyocr"]["required"])
            self.assertFalse(hbody["components"]["pytesseract"]["required"])

            ready = self.client.get("/health/ready")
            self.assertEqual(ready.status_code, 200)
            rbody = ready.json()
            self.assertTrue(rbody["ready"])
            self.assertEqual(rbody["status"], "ready")

            slim_patient = str(uuid.uuid5(uuid.NAMESPACE_URL,
                                          "cardiotwin/slim-patient"))
            self._ensure_patient(slim_patient)
            rec = self._record(patient_id=slim_patient).json()
            self.assertEqual(rec["status"], "validated")
            obs = self.client.post(
                "/sensor/observe",
                content=self._packet(patient_id=slim_patient, seed=9),
                headers={"content-type": "application/octet-stream"})
            self.assertEqual(obs.status_code, 200)

    def test_cors_allows_configured_frontend_origin_only(self):
        original = settings.cors_origins
        object.__setattr__(settings, "cors_origins",
                           ("http://localhost:5173",))
        try:
            client = TestClient(create_app())
            allowed = client.options("/health", headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            })
            self.assertEqual(allowed.status_code, 200)
            self.assertEqual(
                allowed.headers.get("access-control-allow-origin"),
                "http://localhost:5173")

            denied = client.options("/health", headers={
                "Origin": "http://evil.example",
                "Access-Control-Request-Method": "GET",
            })
            self.assertNotEqual(denied.status_code, 200)
        finally:
            object.__setattr__(settings, "cors_origins", original)

    def test_api_key_required_when_configured(self):
        original = settings.api_key
        object.__setattr__(settings, "api_key", "test-secret")
        try:
            body = {"prior": PRIOR, "sensor": SENSOR}
            self.assertEqual(self.client.post(
                "/patients/auth-patient/fuse", json=body).status_code, 401)
            r = self.client.post("/patients/auth-patient/fuse", json=body,
                                 headers={"X-API-Key": "wrong"})
            self.assertEqual(r.status_code, 401)
            r = self.client.post("/patients/auth-patient/fuse", json=body,
                                 headers={"X-API-Key": "test-secret"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(self.client.get("/health").status_code, 200)
        finally:
            object.__setattr__(settings, "api_key", original)

    def test_ehr_record_compiles_without_prediction(self):
        r = self._record()
        self.assertEqual(r.status_code, 201)
        body = r.json()
        self.assertEqual(body["status"], "validated")
        self.assertEqual(body["schema_version"], "ehr-record-v1")
        self.assertEqual(body["static"]["sbp"], 148.0)
        self.assertNotIn("theta_mean", body)
        self.assertNotIn("pressures", body)

    def test_prior_is_traceable_to_record(self):
        rec = self._record(patient_id="prior-patient").json()
        r = self.client.post("/ehr/priors",
                             json={"record_id": rec["record_id"]})
        self.assertEqual(r.status_code, 200)
        prior = r.json()
        self.assertEqual(prior["record_id"], rec["record_id"])
        self.assertEqual(len(prior["mean"]), 4)
        self.assertEqual(prior["validation_status"], "research_only")
        self.assertGreater(prior["quality"], 0.0)
        self.assertIn("assumptions", prior)
        self.assertEqual(prior["theta_names"], ["R", "C", "HR", "SV"])

    def test_supplied_record_cannot_forge_a_validated_status(self):
        rec = self._record(patient_id="forged-patient").json()
        rec["status"] = "validated"
        rec["static"] = {}
        rec["quality"]["missing_fields"] = []
        r = self.client.post("/ehr/priors", json={"record": rec})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "prior_blocked")

    def test_supplied_record_must_match_the_patient(self):
        rec = self._record(patient_id="owner-patient").json()
        r = self.client.post("/ehr/priors",
                             json={"patient_id": "someone-else",
                                   "record": rec})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "patient_mismatch")

    def test_supplied_record_with_wrong_schema_is_rejected(self):
        rec = self._record(patient_id="schema-patient").json()
        rec["schema_version"] = "ehr-record-v999"
        r = self.client.post("/ehr/priors", json={"record": rec})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "record_invalid")

    def test_resolution_conflict_blocks_prior(self):
        self._ensure_patient("conflict-patient")
        r = self.client.post("/ehr/records", json={
            "patient_id": "conflict-patient",
            "tesseract_text": "Blood Pressure 140/90 mmHg",
            "tesseract_conf": 0.95,
            "easyocr_text": "Blood Pressure 180/90 mmHg",
            "easyocr_conf": 0.95,
        })
        self.assertEqual(r.status_code, 201)
        rec = r.json()
        self.assertEqual(rec["status"], "needs_review")
        r = self.client.post("/ehr/priors", json={"record_id": rec["record_id"]})
        self.assertEqual(r.status_code, 422)
        err = r.json()["error"]
        self.assertEqual(err["stage"], "ehr")
        self.assertEqual(err["code"], "prior_blocked")

    def test_sensor_observe_returns_features_and_uncertainty(self):
        self._ensure_patient(PATIENT)
        r = self.client.post(
            "/sensor/observe", content=self._packet(seed=3),
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body["theta_mean"]), 4)
        self.assertEqual(len(body["theta_cov"]), 4)
        self.assertEqual(len(body["features"]), 12)
        self.assertGreaterEqual(body["quality"], 0.0)
        self.assertLessEqual(body["quality"], 1.0)
        self.assertEqual(body["upload_id"], body["upload_id"].strip())
        self.assertEqual(body["sample_rate_hz"], 125)

    def test_empty_bluetooth_packet_is_rejected_without_processing(self):
        r = self.client.post("/sensor/observe", content=b"",
                             headers={"content-type": "application/octet-stream"})
        self.assertEqual(r.status_code, 422)
        error = r.json()["error"]
        self.assertEqual(error["stage"], "sensor")
        self.assertEqual(error["code"], "empty_packet")

    def test_binary_packet_sampling_rate_is_preserved(self):
        self._ensure_patient(PATIENT)
        r = self.client.post(
            "/sensor/observe", content=self._packet(seed=4, fs=100),
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["fs"], 100.0)
        self.assertEqual(r.json()["sample_rate_hz"], 100)

    def test_binary_upload_is_idempotent_by_packet_hash(self):
        self._ensure_patient(PATIENT)
        packet = self._packet(seed=6)
        first = self.client.post(
            "/sensor/uploads", content=packet,
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(first.status_code, 202)
        second = self.client.post(
            "/sensor/uploads", content=packet,
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(second.status_code, 202)
        self.assertEqual(first.json()["upload_id"],
                         second.json()["upload_id"])
        self.assertTrue(second.json()["duplicate"])

    def test_raw_retention_is_skipped_without_object_store(self):
        self._ensure_patient(PATIENT)
        r = self.client.post(
            "/sensor/uploads",
            content=self._packet(seed=7,
                                 flags=int(PacketFlag.RAW_RETENTION_REQUESTED)),
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(r.status_code, 202)
        retention = r.json()["raw_retention"]
        self.assertFalse(retention["stored"])
        self.assertIn(retention["reason"],
                      {"object_store_not_configured", "not_requested"})

    @patch("app.routers.sensor.raw_store.maybe_store_raw",
           return_value={"stored": False, "reason": "object_store_error",
                         "error": "ClientError"})
    def test_raw_retention_error_type_is_reported(self, _store_raw):
        self._ensure_patient(PATIENT)
        r = self.client.post(
            "/sensor/uploads",
            content=self._packet(seed=8,
                                 flags=int(PacketFlag.RAW_RETENTION_REQUESTED)),
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(r.status_code, 202)
        self.assertEqual(r.json()["raw_retention"]["reason"],
                         "object_store_error")
        self.assertEqual(r.json()["raw_retention"]["error"], "ClientError")

    def test_fusion_contract(self):
        self._ensure_patient("fusion-patient")
        r = self.client.post("/patients/fusion-patient/fuse",
                             json={"prior": PRIOR, "sensor": SENSOR,
                                   "timestamp": 1_700_000_100.0})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["api_version"], "cardiotwin-api-v1")
        self.assertEqual(len(body["fusion"]["mean"]), 4)
        self.assertEqual(body["fusion"]["version"], "bayesian-fusion-v1")
        self.assertIn("pressures", body)
        self.assertIn("plausible", body)
        mean = body["fusion"]["mean"]
        self.assertGreater(mean[0], PRIOR["mean"][0])
        self.assertLess(mean[0], SENSOR["theta_mean"][0])
        self.assertEqual(body["validation_status"], {"deterministic": "True"})
        # Serving must use the exact solver, not the phi_M surrogate, so the
        # pressures are reproducible from the fused theta alone.
        exact = pressure_dict(*[float(v) for v in body["fusion"]["mean"]])
        for key in ("SBP", "DBP", "MAP", "PP"):
            self.assertAlmostEqual(body["pressures"][key], exact[key], places=6)

    def test_full_flow_record_prior_observe_fuse_predict_analysis(self):
        rec = self._record(patient_id=FLOW_PATIENT).json()
        self.assertEqual(self.client.post(
            "/ehr/priors", json={"record_id": rec["record_id"]}).status_code,
            200)
        obs = self.client.post(
            "/sensor/observe", content=self._packet(patient_id=FLOW_PATIENT,
                                                    seed=5),
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(obs.status_code, 200)

        r = self.client.post(f"/patients/{FLOW_PATIENT}/fuse",
                             json={"record_id": rec["record_id"]})
        self.assertEqual(r.status_code, 200)
        fused = r.json()
        self.assertEqual(fused["fusion"]["provenance"]["prior_source"], "ehr")
        self.assertIn("notes", fused["fusion"])

        r = self.client.post(f"/patients/{FLOW_PATIENT}/predict",
                             json={"record": rec,
                                   "sensor": SENSOR})
        self.assertEqual(r.status_code, 200)
        pred = r.json()
        self.assertIsNotNone(pred["report"])
        self.assertIn("summary", pred["report"])
        self.assertIn("theta", pred["report"])

        r = self.client.get(f"/patients/{FLOW_PATIENT}/analysis")
        self.assertEqual(r.status_code, 200)
        analysis = r.json()
        self.assertEqual(analysis["patient_id"], FLOW_PATIENT)
        self.assertEqual(analysis["report"]["summary"],
                         pred["report"]["summary"])

    def test_sensor_only_predict_pivots_cleanly_when_no_ehr_exists(self):
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, "cardiotwin/no-ehr-patient"))
        self._ensure_patient(pid)
        up = self.client.post(
            "/sensor/uploads",
            content=self._packet(patient_id=pid, seed=17),
            headers={"content-type": "application/octet-stream"})
        self.assertEqual(up.status_code, 202, up.text)

        pred = self.client.post(f"/patients/{pid}/predict", json={})
        self.assertEqual(pred.status_code, 200, pred.text)
        body = pred.json()
        self.assertEqual(body["fusion"]["provenance"]["mode"], "sensor_only")
        self.assertIsNotNone(body["report"])
        self.assertEqual(body["report"]["clinical"]["available"], False)
        self.assertIn("disclaimer", body["report"])
        serialized = str(body)
        for internal in ("planc_readme", "state_transition.py",
                         "clinical_scores.py", "ehr-prior-v0-placeholder"):
            self.assertNotIn(internal, serialized)

    def test_analysis_missing_returns_stage_error(self):
        self._ensure_patient("no-such-patient")
        r = self.client.get("/patients/no-such-patient/analysis")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"]["stage"], "analysis")

    def test_rejected_record_has_no_prior(self):
        r = self._record(patient_id="reject-patient",
                         structured_static={"heart_rate": 72.0, "age": 50.0})
        self.assertEqual(r.status_code, 201)
        rec = r.json()
        self.assertEqual(rec["status"], "rejected")
        r = self.client.post("/ehr/priors", json={"record_id": rec["record_id"]})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "prior_blocked")

    def test_missing_upload_file_is_structured_error(self):
        r = self.client.post("/ehr/records",
                             data={"patient_id": "upload-patient"},
                             files={"note": ("note.txt", b"no file part")})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["stage"], "ehr")


if __name__ == "__main__":
    unittest.main()
