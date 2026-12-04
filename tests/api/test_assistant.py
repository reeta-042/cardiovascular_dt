"""Assistant, what-if isolation, scenario lifecycle, and chart tests."""

from __future__ import annotations

import io
import json
import os
import unittest
import urllib.error
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.security.rate_limit import reset_rate_limits
from app.store import store

STATIC = {"sbp": 148.0, "dbp": 94.0, "heart_rate": 78.0, "age": 61.0,
          "sex": "M", "creatinine": 1.1, "weight_kg": 84.0,
          "height_cm": 176.0}


class _FakeSlmClient:
    def __init__(self, intent=None, prose="PATIENT SUMMARY:\nNo numbers.\n"
                 "CLINICIAN NOTE:\nNo numbers.\n"):
        self.intent = intent or {
            "action": "what_if",
            "changes": [
                {"parameter": "sbp", "mode": "set", "value": 132},
                {"parameter": "dbp", "mode": "set", "value": 86},
            ],
        }
        self.prose = prose
        self.json_calls = 0
        self.generate_calls = 0

    def complete_json(self, system, messages, schema):
        self.json_calls += 1
        return json.dumps(self.intent)

    def generate(self, prompt, system="", temperature=0.2):
        self.generate_calls += 1
        return self.prose


class AssistantApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        reset_rate_limits()

    def _setup(self):
        suffix = uuid.uuid4().hex[:12]
        reg = self.client.post("/auth/register", json={
            "email": f"assist-{suffix}@example.com",
            "password": "StrongPass1",
            "hospital_name": f"Assistant Hospital {suffix}",
        })
        self.assertEqual(reg.status_code, 201, reg.text)
        body = reg.json()
        headers = {"Authorization": f"Bearer {body['access_token']}"}
        hospital_id = body["user"]["memberships"][0]["hospital_id"]
        patient = self.client.post(
            f"/hospitals/{hospital_id}/patients", headers=headers,
            json={"full_name": "Assistant Patient",
                  "consent_status": "granted"})
        patient_id = patient.json()["patient_id"]
        record = self.client.post("/ehr/records", headers=headers, json={
            "patient_id": patient_id, "structured_static": dict(STATIC)})
        self.assertEqual(record.status_code, 201, record.text)
        return headers, patient_id

    def test_what_if_is_isolated_and_lifecycle_works(self):
        headers, patient_id = self._setup()
        before = len(store.get_twin_events(patient_id))
        created = self.client.post(
            f"/patients/{patient_id}/what-if", headers=headers,
            json={"changes": [
                {"parameter": "sbp", "mode": "set", "value": 130},
                {"parameter": "dbp", "mode": "set", "value": 85},
            ]})
        self.assertEqual(created.status_code, 200, created.text)
        body = created.json()
        self.assertTrue(body["hypothetical"])
        self.assertAlmostEqual(body["scenario"]["pressures"]["SBP"], 130,
                               delta=1.0)
        self.assertAlmostEqual(body["scenario"]["pressures"]["DBP"], 85,
                               delta=1.0)
        self.assertEqual(len(store.get_twin_events(patient_id)), before)
        scenario_id = body["scenario_id"]

        audit = self.client.get(f"/patients/{patient_id}/audit",
                                headers=headers)
        self.assertEqual(audit.status_code, 200, audit.text)
        scenario_entries = [entry for entry in audit.json()["entries"]
                            if entry["kind"] == "assistant_scenario_create"]
        self.assertTrue(scenario_entries)
        self.assertEqual(scenario_entries[0]["payload"]["scenario_id"],
                         scenario_id)

        fetched = self.client.get(
            f"/patients/{patient_id}/what-if/{scenario_id}", headers=headers)
        self.assertEqual(fetched.status_code, 200, fetched.text)
        self.assertEqual(fetched.json()["scenario_id"], scenario_id)

        chart = self.client.get(
            f"/patients/{patient_id}/charts/{scenario_id}", headers=headers)
        self.assertEqual(chart.status_code, 200, chart.text)
        self.assertEqual(len(chart.json()["series"]), 2)
        self.assertTrue(chart.json()["hypothetical"])

        baseline = self.client.get(
            f"/patients/{patient_id}/charts/baseline", headers=headers)
        self.assertEqual(baseline.status_code, 200, baseline.text)
        self.assertFalse(baseline.json()["hypothetical"])

        deleted = self.client.delete(
            f"/patients/{patient_id}/what-if/{scenario_id}", headers=headers)
        self.assertEqual(deleted.status_code, 200, deleted.text)
        missing = self.client.get(
            f"/patients/{patient_id}/what-if/{scenario_id}", headers=headers)
        self.assertEqual(missing.status_code, 404)

    def test_assistant_messages_guard_and_deterministic_actions(self):
        headers, patient_id = self._setup()
        current = self.client.post("/assistant/messages", headers=headers,
                                   json={"patient_id": patient_id,
                                         "text": "how am I doing?"})
        self.assertEqual(current.status_code, 200, current.text)
        self.assertEqual(current.json()["type"], "show_current")

        blocked = self.client.post(
            "/assistant/messages", headers=headers,
            json={"patient_id": patient_id,
                  "text": "what if I take lisinopril?"})
        self.assertEqual(blocked.status_code, 200, blocked.text)
        self.assertEqual(blocked.json()["type"], "unsupported")
        self.assertIn("not a treatment recommendation",
                      blocked.json()["text"])

        simulated = self.client.post(
            "/assistant/messages", headers=headers,
            json={"patient_id": patient_id,
                  "text": "what if my blood pressure were 132/86?"})
        self.assertEqual(simulated.status_code, 200, simulated.text)
        self.assertEqual(simulated.json()["type"], "what_if")
        self.assertIsNotNone(simulated.json()["scenario_id"])

        reset = self.client.post(
            "/assistant/messages", headers=headers,
            json={"patient_id": patient_id, "text": "start over"})
        self.assertEqual(reset.status_code, 200, reset.text)
        self.assertEqual(reset.json()["type"], "reset")

    def test_action_validation_rejects_unsupported_and_duplicates(self):
        headers, patient_id = self._setup()
        valid = self.client.post(
            "/assistant/actions/validate", headers=headers,
            json={"patient_id": patient_id, "action": {
                "action": "what_if",
                "changes": [{"parameter": "heart_rate", "mode": "set",
                             "value": 70}]}})
        self.assertEqual(valid.status_code, 200, valid.text)
        self.assertTrue(valid.json()["valid"])

        invalid = self.client.post(
            "/assistant/actions/validate", headers=headers,
            json={"patient_id": patient_id, "action": {
                "action": "what_if",
                "changes": [{"parameter": "weight_kg", "mode": "set",
                             "value": 80}]}})
        self.assertEqual(invalid.status_code, 200, invalid.text)
        self.assertFalse(invalid.json()["valid"])
        self.assertEqual(invalid.json()["errors"][0]["code"],
                         "unsupported_parameter")

    def test_assistant_uses_agent_one_when_available_and_verified(self):
        headers, patient_id = self._setup()
        fake = _FakeSlmClient()
        with patch("app.services.assistant._ollama_client",
                   return_value=fake):
            response = self.client.post(
                "/assistant/messages", headers=headers,
                json={"patient_id": patient_id,
                      "text": "what if my blood pressure were 132/86?"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["type"], "what_if")
        self.assertEqual(fake.json_calls, 1)
        self.assertEqual(fake.generate_calls, 1)
        self.assertEqual(body["validation_status"]["explanation_source"],
                         "ollama")
        self.assertEqual(body["validation_status"]["claim_verification"],
                         "passed")

    def test_assistant_falls_back_when_claims_cannot_be_verified(self):
        headers, patient_id = self._setup()
        fake = _FakeSlmClient(prose="The pressure is 999 mmHg.")
        with patch("app.services.assistant._ollama_client",
                   return_value=fake):
            response = self.client.post(
                "/assistant/messages", headers=headers,
                json={"patient_id": patient_id,
                      "text": "what if my blood pressure were 132/86?"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["validation_status"]["explanation_source"],
                         "deterministic_fallback")
        self.assertEqual(body["validation_status"]["claim_verification"],
                         "claim_verification_failed")

    def test_assistant_rejects_slm_unsupported_parameter_without_422(self):
        headers, patient_id = self._setup()
        fake = _FakeSlmClient(intent={
            "action": "what_if",
            "changes": [{"parameter": "weight_kg", "mode": "set",
                         "value": 80}],
        })
        with patch("app.services.assistant._ollama_client",
                   return_value=fake):
            response = self.client.post(
                "/assistant/messages", headers=headers,
                json={"patient_id": patient_id, "text": "what if I weighed 80"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["type"], "unsupported")
        self.assertIn("not an approved", response.json()["text"])

    def test_scenario_promotion_workflow(self):
        headers, patient_id = self._setup()
        # 1. Create a what-if scenario
        created = self.client.post(
            f"/patients/{patient_id}/what-if", headers=headers,
            json={"changes": [
                {"parameter": "sbp", "mode": "set", "value": 128},
                {"parameter": "dbp", "mode": "set", "value": 82},
            ]})
        self.assertEqual(created.status_code, 200, created.text)
        scenario_id = created.json()["scenario_id"]

        # 2. Clinician promotes scenario
        promote_res = self.client.post(
            f"/patients/{patient_id}/what-if/{scenario_id}/promote",
            headers=headers,
            json={
                "share_with_patient": True,
                "share_with_cardiologist": True,
                "clinician_notes": "Target achievable through sodium restriction and DASH diet.",
            })
        self.assertEqual(promote_res.status_code, 200, promote_res.text)
        promoted_data = promote_res.json()
        self.assertEqual(promoted_data["status"], "promoted")
        self.assertTrue(promoted_data["promoted_to_patient"])
        self.assertTrue(promoted_data["promoted_to_cardiologist"])
        self.assertEqual(promoted_data["clinician_notes"], "Target achievable through sodium restriction and DASH diet.")

        # 3. Retrieve promoted scenarios
        list_res = self.client.get(
            f"/patients/{patient_id}/what-if/promoted?for_patient=true",
            headers=headers)
        self.assertEqual(list_res.status_code, 200, list_res.text)
        promoted_list = list_res.json()
        self.assertEqual(len(promoted_list), 1)
        self.assertEqual(promoted_list[0]["scenario_id"], scenario_id)
        self.assertTrue(promoted_list[0]["promoted_to_patient"])
        self.assertEqual(promoted_list[0]["clinician_notes"], "Target achievable through sodium restriction and DASH diet.")

        # 4. Check reports bundle includes promoted scenarios
        rep_res = self.client.get(f"/patients/{patient_id}/reports", headers=headers)
        self.assertEqual(rep_res.status_code, 200, rep_res.text)
        self.assertIn("promoted_scenarios", rep_res.json())
        self.assertEqual(len(rep_res.json()["promoted_scenarios"]), 1)

        # 5. Check audit entry was created
        audit_res = self.client.get(f"/patients/{patient_id}/audit", headers=headers)
        self.assertEqual(audit_res.status_code, 200)
        promote_entries = [e for e in audit_res.json()["entries"] if e["kind"] == "assistant_scenario_promote"]
        self.assertTrue(promote_entries)
        self.assertEqual(promote_entries[0]["payload"]["scenario_id"], scenario_id)

    def test_hosted_api_fallback_used_when_ollama_disabled_and_recovers_on_error(self):
        headers, patient_id = self._setup()

        class _FakeHttpResponse:
            def __init__(self, body: dict):
                self._raw = json.dumps(body).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # 1. Success path: OLLAMA_ENABLED=false + LLM_API_KEY configured ->
        #    AgentTwo routes intent via OpenAICompatibleClient (with 400
        #    json_schema fallback) and AgentOne explains with claim verification.
        seen_endpoints = []
        replies = [
            urllib.error.HTTPError(
                "https://api.example/v1/chat/completions", 400,
                "json_schema unsupported", {}, io.BytesIO(b"")),
            _FakeHttpResponse({
                "choices": [{"message": {"content": "<think>reasoning step 999</think>\n" + json.dumps({
                    "action": "what_if",
                    "changes": [
                        {"parameter": "sbp", "mode": "set", "value": 132},
                        {"parameter": "dbp", "mode": "set", "value": 86},
                    ],
                })}}],
            }),
            _FakeHttpResponse({
                "choices": [{"message": {"content": (
                    "<think>internal check 999</think>\n"
                    "PATIENT SUMMARY:\nScenario summary.\n"
                    "CLINICIAN NOTE:\nHypothetical check passed."
                )}}],
            }),
        ]

        def _fake_urlopen(req, timeout=15):
            seen_endpoints.append((
                req.full_url,
                req.get_header("Authorization"),
                req.get_header("User-agent"),
            ))
            nxt = replies.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with patch.dict(os.environ, {
            "OLLAMA_ENABLED": "false",
            "LLM_API_ENABLED": "true",
            "GROQ_API_KEY": "test-qwen-key",
            "LLM_API_URL": "https://api.groq.com/openai/v1",
            "LLM_API_MODEL": "qwen/qwen3.8-27b",
        }):
            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                resp = self.client.post(
                    "/assistant/messages", headers=headers,
                    json={"patient_id": patient_id,
                          "text": "what if my blood pressure were 132/86?"})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["type"], "what_if")
        self.assertEqual(body["validation_status"]["explanation_source"], "llm_api")
        self.assertEqual(body["validation_status"]["claim_verification"], "passed")
        self.assertNotIn("<think>", body["text"])
        self.assertEqual(len(seen_endpoints), 3)
        self.assertTrue(all(
            url == "https://api.groq.com/openai/v1/chat/completions"
            and auth == "Bearer test-qwen-key"
            and ua == "CardioTwin/1.0"
            for url, auth, ua in seen_endpoints
        ))

        # 2. Failure path: API key configured, upstream API returns error ->
        #    falls back cleanly to deterministic response with HTTP 200.
        with patch.dict(os.environ, {
            "OLLAMA_ENABLED": "false",
            "LLM_API_ENABLED": "true",
            "LLM_API_KEY": "test-qwen-key",
        }):
            with patch("urllib.request.urlopen",
                       side_effect=urllib.error.URLError("upstream timeout")):
                fallback_resp = self.client.post(
                    "/assistant/messages", headers=headers,
                    json={"patient_id": patient_id,
                          "text": "what if my blood pressure were 130/84?"})
        self.assertEqual(fallback_resp.status_code, 200, fallback_resp.text)
        fbody = fallback_resp.json()
        self.assertEqual(fbody["type"], "what_if")
        self.assertEqual(
            fbody["validation_status"]["explanation_source"],
            "deterministic_fallback")
        self.assertEqual(fbody["validation_status"]["claim_verification"], "error")


if __name__ == "__main__":
    unittest.main()

