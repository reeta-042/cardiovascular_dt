"""Regression and integration tests for Gemini 4, 30 s waveform preview,
dossier fixes, 1-page vector PDF, zero-cuff fallback, timeline CSV, audit
compaction, and follow-up SMS/push notifications.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import types
import unittest
import uuid
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.db import session_scope
from app.main import app
from app.persistence_models import AuditEntryRow, PatientRow
from app.security.rate_limit import reset_rate_limits
from app.services.observations import _downsample_waveform
from app.store import store
from deployment.hosted import _clients, api_client
from twin.analysis_layer import REPORT_DISCLAIMER
from twin.state_schema import State


class _FakeHttpResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class ProductionUpgradesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        reset_rate_limits()
        _clients.cache_clear()

    def _register(self, label: str = "staff"):
        suffix = uuid.uuid4().hex[:10]
        res = self.client.post("/auth/register", json={
            "email": f"{label}-{suffix}@clinic.org",
            "password": "StrongPassword123!",
            "full_name": f"Nurse {label.title()}",
            "account_type": "staff",
            "hospital_name": f"Community Clinic {suffix}",
        })
        self.assertEqual(res.status_code, 201, res.text)
        body = res.json()
        return body, {"Authorization": f"Bearer {body['access_token']}"}

    def _create_patient(self, hospital_id: str, headers: dict, **extra) -> dict:
        pid = extra.pop("patient_id", f"pat-{uuid.uuid4().hex[:10]}")
        res = self.client.post(
            f"/hospitals/{hospital_id}/patients",
            headers=headers,
            json={"patient_id": pid, "full_name": "Amaka Okafor",
                  "consent_status": "granted", **extra},
        )
        self.assertEqual(res.status_code, 201, res.text)
        return res.json()

    def _seed_twin(self, patient_id: str, theta=(1.42, 0.68, 76.0, 74.0)):
        st = State(
            patient_id=patient_id,
            theta_mean=np.array(theta, dtype=np.float64),
            theta_cov=np.eye(4) * 0.04,
            last_updated=time.time(),
            model_version="cardiosynx.ckpt",
        )
        with session_scope() as session:
            row = session.get(PatientRow, patient_id)
            row.twin_state = st.to_dict()
            session.commit()
        if hasattr(store, "_patient"):
            try:
                store._patient(patient_id)["twin_state"] = st.to_dict()
            except TypeError:
                pass

    # 1. Gemini 4 Interactions API client & auto-routing
    def test_gemini_interactions_client_enforces_store_false_and_routing(self):
        calls = []
        outputs = [
            json.dumps({
                "action": "what_if",
                "changes": [
                    {"parameter": "sbp", "mode": "set", "value": 128},
                    {"parameter": "dbp", "mode": "set", "value": 82},
                ],
            }),
            "PATIENT SUMMARY:\n- Hypothetical check.\nCLINICIAN NOTE:\n- Lowered resistance reduces pressure.",
        ]

        class _FakeInteractions:
            def create(self, **kwargs):
                calls.append(kwargs)
                return types.SimpleNamespace(output_text=outputs.pop(0))

        init_opts = []

        class _FakeGenAIClient:
            def __init__(self, api_key=None, http_options=None):
                self.api_key = api_key
                init_opts.append(http_options)
                self.interactions = _FakeInteractions()

        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = _FakeGenAIClient
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai

        user, headers = self._register("gem")
        hid = user["user"]["memberships"][0]["hospital_id"]
        pid = self._create_patient(hid, headers)["patient_id"]
        self._seed_twin(pid, theta=(1.35, 0.90, 74.0, 78.0))

        env = {
            "OLLAMA_ENABLED": "false",
            "LLM_API_ENABLED": "true",
            "CARDIOSYNX_ALLOW_LANGUAGE_PARSER": "true",
            "LLM_PROVIDER": "auto",
            "GEMINI_API_KEY": "test-gemini-paid-key",
            # Legacy Qwen model left in env must NOT leak into Gemini requests.
            "LLM_API_MODEL": "qwen/qwen3.8-27b",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}):
            client = api_client()
            self.assertEqual(client.provider_name, "gemini")
            self.assertEqual(client.model, "gemini-4-hydrogen")

            resp = self.client.post(
                "/assistant/messages", headers=headers,
                json={"patient_id": pid, "text": "model BP 128 over 82", "use_language_parser": True},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertEqual(body["validation_status"]["parser"], "gemini")
            self.assertTrue(body["action"]["requires_confirmation"])

        self.assertEqual(len(calls), 1)
        self.assertTrue(init_opts and init_opts[0]["api_version"] == "v1beta")
        self.assertEqual(init_opts[0]["retry_options"], {"attempts": 1})
        for kw in calls:
            self.assertIs(kw["store"], False)
            self.assertIs(kw["automatic_continuation"], False)
            self.assertEqual(kw["model"], "gemini-4-hydrogen")
            self.assertEqual(kw.get("generation_config", {}).get("thinking_level"), "low")
            self.assertNotIn("temperature", kw.get("generation_config", {}))
            self.assertIn("system_instruction", kw)
        self.assertEqual(calls[0]["response_format"]["mime_type"], "application/json")
        self.assertIn("schema", calls[0]["response_format"])

    def test_gemini_deadline_guard_fails_fast_on_hung_sdk(self):
        from agents.agent_two import GeminiInteractionsClient, LLMUnavailable

        class _HungInteractions:
            def create(self, **kwargs):
                time.sleep(10.0)
                return types.SimpleNamespace(output_text="too late")

        c = GeminiInteractionsClient(api_key="k", model="gemini-4-hydrogen", timeout=2.0)
        c._client = types.SimpleNamespace(interactions=_HungInteractions())
        c.timeout = 0.2
        t0 = time.perf_counter()
        with self.assertRaises(LLMUnavailable) as ctx:
            c.generate("hello")
        self.assertLess(time.perf_counter() - t0, 3.0)
        self.assertIn("timed out", str(ctx.exception))

    def test_gemini_503_fails_over_automatically_to_groq(self):
        gemini_attempts = []

        class _OverloadedInteractions:
            def create(self, **kwargs):
                gemini_attempts.append(kwargs["model"])
                raise RuntimeError("Error code: 503 - high demand")

        class _OverloadedGenAIClient:
            def __init__(self, api_key=None, http_options=None):
                self.interactions = _OverloadedInteractions()

        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = _OverloadedGenAIClient
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai

        groq_replies = [
            _FakeHttpResponse({"choices": [{"message": {"content": json.dumps({
                "action": "what_if",
                "changes": [
                    {"parameter": "sbp", "mode": "set", "value": 128},
                    {"parameter": "dbp", "mode": "set", "value": 82},
                ],
            })}}]}),
            _FakeHttpResponse({"choices": [{"message": {
                "content": "PATIENT SUMMARY:\n- Hypothetical check.\nCLINICIAN NOTE:\n- Lowered resistance shifts pressure."
            }}]}),
        ]
        groq_urls = []

        def _fake_urlopen(req, timeout=15):
            groq_urls.append(req.full_url)
            return groq_replies.pop(0)

        user, headers = self._register("failover")
        hid = user["user"]["memberships"][0]["hospital_id"]
        pid = self._create_patient(hid, headers)["patient_id"]
        self._seed_twin(pid, theta=(1.35, 0.90, 74.0, 78.0))

        env = {
            "OLLAMA_ENABLED": "false",
            "LLM_API_ENABLED": "true",
            "CARDIOSYNX_ALLOW_LANGUAGE_PARSER": "true",
            "LLM_PROVIDER": "auto",
            "GEMINI_API_KEY": "test-gemini-key",
            "GEMINI_MODEL": "gemini-4-hydrogen",
            "GROQ_API_KEY": "test-groq-key",
            "LLM_API_URL": "https://api.groq.com/openai/v1",
            "LLM_API_MODEL": "qwen/qwen3.8-27b",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai}), \
             patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            resp = self.client.post(
                "/assistant/messages", headers=headers,
                json={"patient_id": pid, "text": "model BP 128 over 82", "use_language_parser": True},
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["validation_status"]["parser"], "llm_api")
        self.assertTrue(body["action"]["requires_confirmation"])
        # Only a parser call. No second provider call for clinical prose.
        self.assertEqual(len(gemini_attempts), 1)
        self.assertEqual(len(groq_urls), 1)
        self.assertTrue(all("api.groq.com" in u for u in groq_urls))

    # 2. Peak-preserving 30 s waveform preview
    def test_downsample_waveform_preserves_30s_and_r_peaks(self):
        fs = 200.0
        n = int(fs * 35.0)
        ecg = np.zeros(n, dtype=np.float64)
        ecg[101::200] = 2.5  # Odd-indexed sharp spikes that naive [::2] skips
        t = np.arange(n) / fs
        ppg = np.sin(2.0 * np.pi * 1.1 * t)
        wp = _downsample_waveform(ecg, ppg, fs=fs)
        self.assertIsNotNone(wp)
        self.assertEqual(wp["ecg_fs_hz"], 100.0)
        self.assertEqual(wp["ppg_fs_hz"], 50.0)
        self.assertEqual(wp["duration_s"], 30.0)
        self.assertEqual(wp["total_duration_s"], 35.0)
        self.assertTrue(wp["truncated"])
        self.assertEqual(len(wp["ecg"]), 3000)
        self.assertEqual(len(wp["ppg"]), 1500)
        self.assertGreaterEqual(max(wp["ecg"]), 2.5)

    # 3. Dossier canonical EHR + PTT_ms + ASCVD fix + accepted_recommendations + 1-page PDF + export hygiene
    def test_dossier_canonical_schema_pdf_and_timeline_csv(self):
        user, headers = self._register("cardio")
        hid = user["user"]["memberships"][0]["hospital_id"]
        pat = self._create_patient(
            hid, headers, full_name="Chidi Nwosu \u2014 Ward B",
            date_of_birth="1968-06-15", sex="male",
            assigned_doctor_id=user["user"]["id"],
        )
        pid = pat["patient_id"]

        # Store canonical EHR record via /ehr/records (clinical_records table)
        rec_res = self.client.post("/ehr/records", headers=headers, json={
            "patient_id": pid,
            "structured_static": {
                "sbp": 154.0, "dbp": 94.0, "heart_rate": 76.0,
                "age": 58.0, "sex": "male", "creatinine": 1.4,
                "total_chol": 225.0, "hdl": 40.0,
                "smoker": True, "diabetes": False,
                "height_cm": 175.0, "weight_kg": 86.0,
            },
            "source": "manual_cuff",
        })
        self.assertEqual(rec_res.status_code, 201, rec_res.text)

        # Store 6 observations with canonical PTT_ms & 30 s preview to also test 5-strip cap
        t_ecg = np.linspace(0.0, 30.0, 3000, endpoint=False)
        t_ppg = np.linspace(0.0, 30.0, 1500, endpoint=False)
        sample_ecg = [round(float(np.sin(2 * np.pi * 1.2 * x) ** 9), 4) for x in t_ecg]
        sample_ppg = [round(float(np.sin(2 * np.pi * 1.2 * x)), 4) for x in t_ppg]
        now = time.time()
        for i in range(6):
            store.put_observation(pid, {
                "observation_id": f"obs-{i}",
                "timestamp": now - (6 - i) * 600,
                "source": "sensor",
                "quality": 0.9,
                "duration_seconds": 30.0,
                "theta_mean": [1.42, 0.68, 76.0, 74.0],
                "features": {"PTT_ms": 148.0, "HR_bpm": 76.0},
                "waveform_preview": {
                    "fs_hz": 100.0, "ecg_fs_hz": 100.0, "ppg_fs_hz": 50.0,
                    "native_fs_hz": 250.0, "duration_s": 30.0,
                    "total_duration_s": 30.0,
                    "ecg": sample_ecg, "ppg": sample_ppg,
                },
            })
        self._seed_twin(pid, theta=(1.42, 0.68, 76.0, 74.0))

        # Verify oldest observation stripped waveform_preview while retaining flag
        stored_obs = store.list_observations(pid, limit=10)  # newest first
        self.assertEqual(len(stored_obs), 6)
        self.assertIn("waveform_preview", stored_obs[0])
        self.assertNotIn("waveform_preview", stored_obs[-1])
        self.assertTrue(stored_obs[-1]["has_waveform_preview"])

        # Promote what-if scenario with accepted_recommendations
        wi = self.client.post(f"/patients/{pid}/what-if", headers=headers, json={
            "changes": [
                {"parameter": "sbp", "mode": "set", "value": 128},
                {"parameter": "dbp", "mode": "set", "value": 80},
            ],
        })
        self.assertEqual(wi.status_code, 200, wi.text)
        sid = wi.json()["scenario_id"]
        pr = self.client.post(
            f"/patients/{pid}/what-if/{sid}/promote", headers=headers,
            json={
                "share_with_cardiologist": True,
                "clinician_notes": "Review for dual therapy initiation \u2014 persistent elevation.",
                "accepted_recommendations": [
                    "Order 24h ABPM",
                    "Repeat serum creatinine & potassium in 4 weeks",
                    "order 24h abpm",  # duplicate trimmed
                ],
            },
        )
        self.assertEqual(pr.status_code, 200, pr.text)
        self.assertEqual(len(pr.json()["accepted_recommendations"]), 2)

        # Fetch dossier JSON
        with patch("app.services.assistant._ollama_client", return_value=None):
            d_res = self.client.get(f"/patients/{pid}/cardiologist-dossier", headers=headers)
        self.assertEqual(d_res.status_code, 200, d_res.text)
        d = d_res.json()
        self.assertTrue(d["ptt_dynamics"]["available"])
        self.assertAlmostEqual(d["ptt_dynamics"]["mean_ptt_ms"], 148.0, places=1)
        self.assertEqual(d["ehr_correlates"]["renal_markers"]["creatinine_mg_dl"], 1.4)
        self.assertIsNotNone(d["ehr_correlates"]["renal_markers"]["egfr_ckd_epi_2021"])
        self.assertIsNone(d["ehr_correlates"]["lipid_panel"]["ascvd_10yr_risk_percent"])
        self.assertIsNone(d["ehr_correlates"]["renal_markers"]["ckd_stage"])
        self.assertEqual(d["waveform_preview"]["duration_s"], 30.0)
        self.assertEqual(len(d["waveform_preview"]["ecg"]), 3000)
        self.assertEqual(len(d["accepted_recommendations"]), 2)
        self.assertEqual(d["disclaimer"], REPORT_DISCLAIMER)
        self.assertNotIn("disclaimer", d["clinical_decision_support"])
        self.assertNotIn("WINDNESSEL", d["specialist_consult_narrative"]["text"])

        # Fetch 1-page clinical PDF with waveform strip
        with patch("app.services.assistant._ollama_client", return_value=None):
            pdf_res = self.client.get(f"/patients/{pid}/cardiologist-dossier/pdf", headers=headers)
        self.assertEqual(pdf_res.status_code, 200, pdf_res.text)
        self.assertEqual(pdf_res.headers["content-type"], "application/pdf")
        self.assertTrue(pdf_res.headers["content-disposition"].startswith("inline;"))
        self.assertTrue(pdf_res.content.startswith(b"%PDF-"))
        self.assertIn(b"/Count 1", pdf_res.content)
        self.assertGreater(len(pdf_res.content), 4000)
        import hashlib
        digest = hashlib.sha256(pdf_res.content).hexdigest()
        self.assertEqual(pdf_res.headers["X-Content-SHA256"], digest)
        self.assertIn("no-store", pdf_res.headers["Cache-Control"])
        route = f"/patients/{pid}/cardiologist-dossier/pdf"
        download = self.client.get(route + "?download=true", headers=headers)
        self.assertTrue(download.headers["content-disposition"].startswith("attachment;"))
        self.assertTrue(download.content.startswith(b"%PDF-"))
        self.assertIn("no-store", download.headers["cache-control"])
        self.assertEqual(hashlib.sha256(download.content).hexdigest(), download.headers["X-Content-SHA256"])
        receipt = self.client.post(f"{route}/{digest}/acknowledge", headers=headers)
        self.assertEqual(receipt.status_code, 200, receipt.text)
        self.assertEqual(receipt.json()["status"], "acknowledged")
        self.assertEqual(receipt.json(), self.client.post(f"{route}/{digest}/acknowledge",
                                                          headers=headers).json())
        self.assertEqual(self.client.post(f"{route}/{'0'*64}/acknowledge", headers=headers).status_code, 404)

        # Export must strip waveform_preview / raw ecg & ppg keys
        exp_res = self.client.get(f"/patients/{pid}/export", headers=headers)
        self.assertEqual(exp_res.status_code, 200, exp_res.text)
        exp_lower = exp_res.text.lower()
        for forbidden in ('"ecg"', '"ppg"', '"waveform_preview"'):
            self.assertNotIn(forbidden, exp_lower)

        # Unified timeline JSON & CSV
        tl_res = self.client.get(f"/patients/{pid}/timeline", headers=headers)
        self.assertEqual(tl_res.status_code, 200, tl_res.text)
        sources = {row["source"] for row in tl_res.json()["entries"]}
        self.assertIn("sensor", sources)
        self.assertTrue(any(s.startswith("ehr:") for s in sources))
        self.assertTrue(all(
            row["ecg_ppg_available"] for row in tl_res.json()["entries"]
            if row["source"] == "sensor"
        ))

        csv_res = self.client.get(f"/patients/{pid}/timeline/csv", headers=headers)
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("text/csv", csv_res.headers["content-type"])
        parsed = list(csv.reader(io.StringIO(csv_res.text)))
        self.assertEqual(parsed[0][0], "timestamp_iso")
        self.assertEqual(len(parsed[0]), 12)
        self.assertGreaterEqual(len(parsed), 8)

    # 4. Graceful sensor-only fallback for demographic-only EHR records
    def test_predict_falls_back_to_sensor_only_on_rejected_demographics_record(self):
        user, headers = self._register("nocuff")
        hid = user["user"]["memberships"][0]["hospital_id"]
        pid = self._create_patient(hid, headers)["patient_id"]

        rec_res = self.client.post("/ehr/records", headers=headers, json={
            "patient_id": pid,
            "structured_static": {"age": 47.0, "sex": "female", "smoker": True},
        })
        self.assertEqual(rec_res.status_code, 201, rec_res.text)
        rec = rec_res.json()
        self.assertEqual(rec["status"], "rejected")

        # Strict /ehr/priors stays 422 prior_blocked
        prior_res = self.client.post("/ehr/priors", headers=headers,
                                     json={"record_id": rec["record_id"]})
        self.assertEqual(prior_res.status_code, 422)
        self.assertEqual(prior_res.json()["error"]["code"], "prior_blocked")

        # /predict gracefully runs sensor_only without returning 422
        pred_res = self.client.post(f"/patients/{pid}/predict", headers=headers, json={
            "record_id": rec["record_id"],
            "sensor": {
                "theta_mean": [1.05, 1.30, 72.0, 75.0],
                "theta_cov": [[0.04, 0, 0, 0], [0, 0.04, 0, 0],
                              [0, 0, 4.0, 0], [0, 0, 0, 25.0]],
                "quality": 0.85,
            },
        })
        self.assertEqual(pred_res.status_code, 200, pred_res.text)
        body = pred_res.json()
        self.assertEqual(body["fusion"]["provenance"]["mode"], "sensor_only")
        self.assertEqual(body["fusion"]["provenance"]["ehr_prior_skipped"],
                         "insufficient_vitals")
        self.assertIsNotNone(body["report"])
        self.assertEqual(body["report"]["disclaimer"], REPORT_DISCLAIMER)

    # 5. PDF works cleanly without waveform_preview
    def test_dossier_pdf_without_waveform(self):
        user, headers = self._register("nowave")
        hid = user["user"]["memberships"][0]["hospital_id"]
        pid = self._create_patient(hid, headers)["patient_id"]
        self._seed_twin(pid, theta=(0.95, 1.45, 68.0, 72.0))
        with patch("app.services.assistant._ollama_client", return_value=None):
            d = self.client.get(f"/patients/{pid}/cardiologist-dossier", headers=headers).json()
            self.assertIn("No antihypertensive escalation",
                          d["clinical_decision_support"]["pharmacological_considerations"][0])
            pdf_res = self.client.get(f"/patients/{pid}/cardiologist-dossier/pdf", headers=headers)
        self.assertEqual(pdf_res.status_code, 200)
        self.assertTrue(pdf_res.content.startswith(b"%PDF-"))
        self.assertIn(b"/Count 1", pdf_res.content)

    # 6. Appointments & dual-channel SMS/Push notifications
    def test_dossier_follows_scheduled_and_cancelled_visits(self):
        user, headers = self._register("visit")
        hid = user["user"]["memberships"][0]["hospital_id"]
        pid = self._create_patient(hid, headers)["patient_id"]
        self._seed_twin(pid)
        route = f"/patients/{pid}/cardiologist-dossier"
        self.assertIsNone(self.client.get(route, headers=headers).json()["next_appointment_at"])
        for days in (14, 7):
            response = self.client.post(f"/patients/{pid}/appointments", headers=headers, json={
                "follow_up_in_days": days, "auto_queue_reminder": False})
            self.assertEqual(response.status_code, 201, response.text)
            appointment = response.json()
            dossier = self.client.get(route, headers=headers).json()
            self.assertAlmostEqual(dossier["next_appointment_at"], appointment["scheduled_at"], delta=0.0001)
            self.assertIsNone(dossier["care_plan"]["follow_up"]["date"])
            if days == 14:
                later = appointment["scheduled_at"]
        cancel = self.client.patch("/appointments/" + appointment["appointment_id"],
                                   headers=headers, json={"status": "cancelled"})
        self.assertEqual(cancel.status_code, 200, cancel.text)
        self.assertAlmostEqual(self.client.get(route, headers=headers).json()["next_appointment_at"],
                               later, delta=0.0001)

    def test_appointments_and_sms_push_notifications(self):
        user, headers = self._register("notif")
        hid = user["user"]["memberships"][0]["hospital_id"]
        pat = self._create_patient(
            hid, headers,
            phone_number="+2348012345678",
            preferred_channel="push",  # No push_token -> auto-fallback to SMS
        )
        pid = pat["patient_id"]
        self.assertEqual(pat["phone_number"], "+2348012345678")
        self.assertFalse(pat["has_push_token"])
        self._seed_twin(pid, theta=(1.2, 1.1, 74.0, 75.0))

        # Schedule follow-up 2 days ahead with 48h reminder (immediately due)
        appt_res = self.client.post(f"/patients/{pid}/appointments", headers=headers, json={
            "follow_up_in_days": 2,
            "remind_before_hours": 48,
            "reason": "Repeat BP check",
        })
        self.assertEqual(appt_res.status_code, 201, appt_res.text)
        appt = appt_res.json()
        self.assertEqual(len(appt["queued_reminders"]), 1)
        self.assertEqual(appt["queued_reminders"][0]["channel"], "sms")
        self.assertEqual(appt["queued_reminders"][0]["status"], "queued")

        # Dispatch due via X-Cron-Secret in sandbox mode
        with patch.dict(os.environ, {"CARDIOTWIN_CRON_SECRET": "cron-top-secret",
                                     "SMS_PROVIDER": "sandbox"}):
            disp = self.client.post("/notifications/dispatch-due",
                                    headers={"X-Cron-Secret": "cron-top-secret"})
        self.assertEqual(disp.status_code, 200, disp.text)
        self.assertGreaterEqual(disp.json()["sandbox_logged"], 1)

        # Staff Bearer auth dispatch-due also succeeds without X-Cron-Secret
        staff_disp = self.client.post("/notifications/dispatch-due", headers=headers)
        self.assertEqual(staff_disp.status_code, 200, staff_disp.text)

        # Auto-composed plain-language status SMS via mocked Termii
        sent_urls = []

        def _fake_urlopen(req, timeout=10):
            sent_urls.append(req.full_url)
            if "termii" in req.full_url:
                return _FakeHttpResponse({"message_id": "tm-123"})
            return _FakeHttpResponse({"data": {"id": "expo-456"}})

        with patch.dict(os.environ, {"SMS_PROVIDER": "termii", "SMS_API_KEY": "k-test"}), \
             patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            s_res = self.client.post(f"/patients/{pid}/notifications/send",
                                     headers=headers, json={"kind": "status_update"})
        self.assertEqual(s_res.status_code, 201, s_res.text)
        delivery = s_res.json()["deliveries"][0]
        self.assertEqual(delivery["provider"], "termii")
        self.assertEqual(delivery["status"], "sent")
        self.assertIn("mmHg", delivery["message"])
        self.assertLessEqual(len(delivery["message"]), 300)

        # Register smartphone Expo push token -> routes to Expo & hides raw token on GET
        upd = self.client.patch(f"/patients/{pid}", headers=headers, json={
            "push_token": "ExponentPushToken[secret-device-xyz]",
        })
        self.assertEqual(upd.status_code, 200, upd.text)
        self.assertTrue(upd.json()["has_push_token"])
        self.assertNotIn("secret-device-xyz", upd.text)

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            p_res = self.client.post(f"/patients/{pid}/notifications/send",
                                     headers=headers,
                                     json={"message": "Your report is ready."})
        self.assertEqual(p_res.status_code, 201, p_res.text)
        self.assertEqual(p_res.json()["deliveries"][0]["provider"], "expo")
        self.assertEqual(p_res.json()["deliveries"][0]["status"], "sent")

        # Cancel a future appointment -> cancels its queued reminder
        appt2 = self.client.post(f"/patients/{pid}/appointments", headers=headers, json={
            "follow_up_in_days": 14, "remind_before_hours": 24,
        }).json()
        cancel = self.client.patch(f"/appointments/{appt2['appointment_id']}",
                                   headers=headers, json={"status": "cancelled"})
        self.assertEqual(cancel.status_code, 200)
        self.assertEqual(cancel.json()["status"], "cancelled")
        hist = self.client.get(f"/patients/{pid}/notifications", headers=headers).json()
        cancelled_rows = [
            n for n in hist["notifications"]
            if n["appointment_id"] == appt2["appointment_id"]
        ]
        self.assertTrue(cancelled_rows and cancelled_rows[0]["status"] == "cancelled")

    # 7. DatabasePatientStore audit compaction & 5-strip preview pruning
    def test_db_store_compacts_audit_and_prunes_old_waveform_previews(self):
        from app.audit import AuditLog
        from app.db import get_engine
        from app.store_db import DatabasePatientStore

        user, headers = self._register("dbstore")
        hid = user["user"]["memberships"][0]["hospital_id"]
        pid = self._create_patient(hid, headers)["patient_id"]
        db_store = DatabasePatientStore.__new__(DatabasePatientStore)
        db_store.max_patients = 500
        db_store.audit = AuditLog(None)
        db_store.engine = get_engine()
        db_store.put_record({
            "record_id": f"rec-1-{pid[:8]}",
            "patient_id": pid,
            "status": "validated",
            "source": "manual_cuff",
            "static": {"sbp": 140.0, "dbp": 88.0},
        })
        db_store.put_record({
            "record_id": f"rec-2-{pid[:8]}",
            "patient_id": pid,
            "status": "validated",
            "source": "manual_cuff",
            "static": {"sbp": 132.0, "dbp": 84.0},
        })
        recs = db_store.list_records(pid, limit=10)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["static"]["sbp"], 132.0)

        for i in range(6):
            db_store.put_observation(pid, {
                "observation_id": f"db-obs-{i}",
                "timestamp": time.time() + i,
                "source": "sensor",
                "quality": 0.92,
                "duration_seconds": 30.0,
                "waveform_preview": {"ecg": [0.1] * 20, "ppg": [0.2] * 10},
            })
        db_store.put_report(pid, {
            "model_version": "cardiosynx.ckpt",
            "generated_from_timestamp": time.time(),
            "pressure": {"SBP": {"value": 124.0}, "DBP": {"value": 78.0}},
            "summary": "should-not-duplicate-in-audit",
        })
        with session_scope() as session:
            row = session.get(PatientRow, pid)
            self.assertEqual(len(row.observations), 6)
            self.assertNotIn("waveform_preview", row.observations[0])
            self.assertTrue(row.observations[0]["has_waveform_preview"])
            self.assertIn("waveform_preview", row.observations[-1])
            obs_audit = session.query(AuditEntryRow).filter(
                AuditEntryRow.patient_id == pid,
                AuditEntryRow.kind == "sensor_observation",
            ).order_by(AuditEntryRow.id.desc()).first()
            rep_audit = session.query(AuditEntryRow).filter(
                AuditEntryRow.patient_id == pid,
                AuditEntryRow.kind == "analysis_report",
            ).order_by(AuditEntryRow.id.desc()).first()
            self.assertNotIn("waveform_preview", json.dumps(obs_audit.payload))
            self.assertNotIn("should-not-duplicate-in-audit", json.dumps(rep_audit.payload))
            self.assertEqual(rep_audit.payload["sbp"], 124.0)


if __name__ == "__main__":
    unittest.main()
