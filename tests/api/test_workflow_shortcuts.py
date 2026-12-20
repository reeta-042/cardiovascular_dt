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
import time
import unittest
import uuid
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.store import store
from sensor.binary_packet import encode_packet
from sensor.synthetic import build_synthetic_ecg_ppg
from twin.state_schema import event_from_dict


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

    def _packet(self, patient_id: str, seed: int = 11, captured=None) -> bytes:
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.15, 1.05, 74.0, 80.0, seed=seed)
        return encode_packet(
            ecg,
            ppg,
            packet_id=str(uuid.uuid4()),
            patient_id=patient_id,
            device_id=str(uuid.uuid4()),
            capture_start_us=captured or time.time_ns() // 1000,
            sample_rate_hz=125,
        )

    def test_first_sensor_seeds_replay_without_prior_or_raw_event(self):
        pid = self._create_patient("first-scan")
        for seed in (11, 12):
            packet = self._packet(pid, seed)
            for _ in range(2):
                response = self.client.post("/sensor/uploads", content=packet,
                                            headers={"content-type": "application/octet-stream"})
                self.assertIn(response.status_code, (200, 202), response.text)
        events = store.get_twin_events(pid)
        self.assertEqual(len(events), 2)
        event = events[0].to_dict()
        self.assertEqual(event["event_type"], "sensor_estimate")
        self.assertEqual(event_from_dict(event).to_dict(), event)
        self.assertEqual(set(event["payload"]), {"theta_mean", "theta_cov"})
        self.assertEqual(store.get_twin_state(pid), store.replay_twin_state(pid).to_dict())
        self.assertIsNone(store.get_prior(pid))
        result = self.client.post(f"/patients/{pid}/predict", json={}).json()
        self.assertEqual(result["fusion"]["provenance"]["mode"], "sensor_only")
        self.assertFalse(result["report"]["pressure"]["SBP"]["clinically_validated"])
        plan = self.client.get(f"/patients/{pid}/analysis").json()["care_plan"]
        self.assertEqual(plan["trends"]["clinic_cuff"]["days"], [])
        self.assertEqual(plan["trends"]["research_estimates"]["sensor_only"]["days"][0]["count"], 2)

    def test_delayed_capture_cannot_use_a_future_cuff_or_replace_live_state(self):
        pid = self._create_patient("offline")
        self.client.post("/ehr/records", json={
            "patient_id": pid, "structured_static": {
                "sbp": 155, "dbp": 85, "heart_rate": 75, "age": 60, "sex": "M"}})
        headers = {"content-type": "application/octet-stream"}
        live = self.client.post("/sensor/observe", content=self._packet(pid), headers=headers).json()
        self.assertEqual(live["fusion_mode"], "cardiosynx_prior_aware")
        state = store.get_twin_state(pid)
        report = store.get_report(pid)
        late = self.client.post("/sensor/observe", headers=headers,
                                content=self._packet(pid, captured=1700000000000000)).json()
        self.assertTrue(late["historical"])
        self.assertEqual(late["fusion_mode"], "sensor_only")
        self.assertEqual(late["estimate_provenance"]["ehr_prior_skipped"], "no_earlier_anchor")
        self.assertEqual(store.get_twin_state(pid), state)
        self.assertEqual(store.get_report(pid), report)
        self.assertEqual(store.latest_observation(pid)["observation_id"], live["observation_id"])

    def test_flat_packet_and_retry_cannot_create_a_reading(self):
        pid = self._create_patient("flat")
        flat = np.zeros(3750)
        for with_prior in (False, True):
            if with_prior:
                self.client.post("/ehr/records", json={
                    "patient_id": pid, "structured_static": {
                        "sbp": 155, "dbp": 85, "heart_rate": 75, "age": 60, "sex": "M"}})
            state = store.get_twin_state(pid)
            packet = encode_packet(flat, flat, patient_id=pid, packet_id=str(uuid.uuid4()),
                                   device_id=str(uuid.uuid4()), sample_rate_hz=125,
                                   capture_start_us=1700000000000000)
            for _ in range(2):
                rejected = self.client.post("/sensor/uploads", content=packet,
                                            headers={"content-type": "application/octet-stream"})
                self.assertEqual(rejected.status_code, 422, rejected.text)
                self.assertIn("repeat", rejected.json()["error"]["message"])
            self.assertEqual(store.get_twin_state(pid), state)
            self.assertIsNone(store.latest_observation(pid))

    def test_counselling_and_review_without_a_cuff(self):
        pid = self._create_patient("goals")
        first = self.client.post("/ehr/records", json={
            "patient_id": pid, "structured_static": {"age": 52},
            "care_context": {"agreed_goal": "reduce_salt", "salty_seasoning": True,
                             "pregnant_or_postpartum": False, "symptoms": [],
                             "moderate_activity_minutes_week": 20, "activity_restricted": False,
                             "tobacco_use": True, "missed_medication": True,
                             "follow_up_date": "2020-01-02"}})
        self.assertEqual(first.status_code, 201, first.text)
        self.assertEqual(first.json()["intake_status"], "saved")
        self.assertEqual(first.json()["bp_prior_status"], "insufficient_vitals")
        self.assertIsNone(store.get_prior(pid))
        path = f"/patients/{pid}/care-plan"
        plan = self.client.get(path).json()
        self.assertEqual(plan["follow_up"]["status"], "overdue")
        self.assertIn("seasoning cubes", str(plan["guidance"]["diet"]))
        self.assertIn("walks", str(plan["guidance"]["activity"]))
        self.assertIn("medication", plan["guidance"])
        self.assertIn("tobacco", plan["guidance"])
        second = self.client.post("/ehr/records", json={
            "patient_id": pid, "care_context": {"previous_goal_progress": "partial",
                                                "kidney_disease": True, "activity_restricted": True}})
        self.assertEqual(second.status_code, 201, second.text)
        plan = self.client.get(path).json()
        self.assertEqual(len(plan["goal_history"]), 2)
        self.assertIn("potassium", str(plan["guidance"]["diet"]))
        self.assertNotIn("walks", str(plan["guidance"]["activity"]))
        self.client.post("/ehr/records", json={"patient_id": pid,
                         "care_context": {"symptoms": ["chest_pain"]}})
        plan = self.client.get(path).json()
        self.assertEqual(plan["review"], "emergency_symptoms")
        self.assertIn("emergency care", plan["next_action"])
        self.assertNotIn("tobacco", plan["guidance"])

    def test_separate_clinic_days_and_no_cross_patient_anchors(self):
        pid = self._create_patient("clinic-days")
        other = self._create_patient("other")
        now = time.time()
        for ago, sbp, dbp, source in [(3, 155, 85, "clinic_cuff"), (3, 151, 87, "clinic_cuff"),
                                       (2, 120, 75, "home_cuff"), (1, 135, 95, "clinic_cuff")]:
            r = self.client.post("/ehr/records", json={
                "patient_id": pid, "measurement_timestamp": now - ago * 86400,
                "structured_static": {"age": 56, "sex": "F", "sbp": sbp, "dbp": dbp,
                                      "heart_rate": 72},
                "care_context": {"bp_source": source, "pregnant_or_postpartum": False}})
            self.assertEqual(r.status_code, 201, r.text)
        self.assertEqual(r.json()["ehr_derived"]["bp_category"], "Hypertension Stage 2")
        plan = self.client.get(f"/patients/{pid}/care-plan").json()
        self.assertEqual(plan["review"], "repeated_elevation")
        self.assertEqual(plan["trends"]["clinic_cuff"]["change_mmhg"], {"sbp": -18, "dbp": 9})
        self.assertIsNone(plan["trends"]["home_cuff"]["change_mmhg"])
        for path in ("/ehr/priors", f"/patients/{other}/predict"):
            payload = {"record_id": r.json()["record_id"]}
            if path == "/ehr/priors":
                payload["patient_id"] = other
            self.assertEqual(self.client.post(path, json=payload).status_code, 404)
        self.assertIsNone(store.get_prior(other))

    def test_urgent_check_is_independent_of_prior_eligibility(self):
        pid = self._create_patient("check")
        visit = {"patient_id": pid, "care_context": {"bp_source": "clinic_cuff"},
                 "structured_static": {"sbp": 184, "dbp": 85}}
        response = self.client.post("/ehr/records", json=visit)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["care_review"], "urgent_cuff_review")
        self.assertIsNone(store.get_prior(pid))
        self.assertEqual(self.client.post("/ehr/priors", json={
            "record_id": response.json()["record_id"]}).status_code, 422)
        visit["structured_static"] = {"sbp": 70, "dbp": 100}
        self.assertEqual(self.client.post("/ehr/records", json=visit).status_code, 422)
        visit["structured_static"] = {"sbp": 180, "dbp": 80}
        visit["measurement_timestamp"] = time.time() + 1000
        self.assertEqual(self.client.post("/ehr/records", json=visit).status_code, 422)

    def test_patient_reports_refresh_care_after_interview_only_visit(self):
        pid = self._create_patient("reports-care")
        self.assertEqual(self.client.post("/sensor/uploads", content=self._packet(pid)).status_code, 202)
        original = store.get_report(pid)
        self.assertEqual(self.client.post("/ehr/records", json={
            "patient_id": pid, "care_context": {"symptoms": ["chest_pain"]}}).status_code, 201)
        bundle = self.client.get(f"/patients/{pid}/reports").json()
        self.assertEqual(bundle["care_plan"]["review"], "emergency_symptoms")
        self.assertTrue(bundle["report"]["patient_summary"]["has_emergency_alert"])
        self.assertEqual(bundle["report"]["patient_summary"]["red_flags"],
                         [bundle["care_plan"]["next_action"]])
        self.assertEqual(bundle["report"]["pressure"], original["pressure"])
        self.assertEqual(store.get_report(pid), original)

    def test_zero_quality_compatibility_payload_is_rejected(self):
        pid = self._create_patient("low")
        result = self.client.post(f"/patients/{pid}/predict", json={"sensor": {
            "theta_mean": [1, 1, 75, 80], "theta_cov": np.eye(4).tolist(), "quality": 0}})
        self.assertEqual(result.status_code, 422)
        self.assertEqual(result.json()["error"]["code"], "insufficient_quality")
        self.assertIsNone(store.get_report(pid))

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

        # The entry is already visible without another sensor reading. The app
        # may still explicitly predict from the old capture after saving it.
        entry = rec.json()
        chart = f"/patients/{pid}"
        before = self.client.get(chart + "/analysis").json()
        latest = before["care_plan"]["latest_recorded_bp"]
        self.assertEqual(latest["measurement_timestamp"], entry["measurement_timestamp"])
        self.assertIsNone(latest["bp_source"])
        self.assertEqual(before["care_plan"]["trends"]["clinic_cuff"]["days"], [])
        self.assertIn("134/86", before["report"]["clinician_summary"]["text"])
        self.assertIn("134/86", before["report"]["patient_summary"]["text"])
        self.assertEqual(before["report"]["patient_summary"]["source"], "deterministic_rules")
        self.assertEqual(self.client.post("/ehr/priors", json={
            "patient_id": pid, "record_id": entry["record_id"]}).status_code, 200)
        replay = self.client.post(chart + "/predict", json={"record_id": entry["record_id"]})
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertTrue(replay.json()["fusion"]["provenance"]["historical"])
        self.assertEqual(self.client.get(chart + "/reports").json()["report"], before["report"])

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
        self.assertEqual(ana2.json()["care_plan"]["latest_recorded_bp"], latest)

    def test_existing_safety_notice_is_not_an_active_flag(self):
        from twin.care import RED_FLAGS
        pid = self._create_patient("legacy-flag")
        summary = {"status_text": "Estimate", "red_flags": [RED_FLAGS],
                   "has_emergency_alert": False}
        store.put_report(pid, {"patient_summary": summary})
        current = self.client.get(f"/patients/{pid}/analysis").json()["report"]["patient_summary"]
        self.assertEqual(current["red_flags"], [])
        self.assertEqual(current["safety_advice"], RED_FLAGS)
        self.assertIn(RED_FLAGS, current["guidance"]["monitoring"])
        self.assertEqual(store.get_report(pid)["patient_summary"], summary)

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
