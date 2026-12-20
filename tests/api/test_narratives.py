"""Exercise the hosted writer through real routes with offline provider transports."""

import json
import os
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from agents.agent_two import GeminiInteractionsClient, OpenAICompatibleClient
from agents.narrative import _write
from app.main import app
from app.security.rate_limit import reset_rate_limits
from app.store import store
from deployment.health import _llm_api_status
from deployment.hosted import _clients, hosted_models

PRIMARY, QWEN, BACKUP = "gemini-4-hydrogen", "qwen/qwen3.8-27b", "gemini-4-neon"
ENV = {
    "LLM_API_ENABLED": "true", "LLM_PROVIDER": "auto", "LLM_API_KEY": "",
    "GEMINI_API_KEY": "fake-google", "GROQ_API_KEY": "fake-groq",
    "GEMINI_MODEL": PRIMARY, "LLM_API_MODEL": QWEN, "GEMINI_FALLBACK_MODEL": BACKUP,
    "LLM_API_URL": "https://api.groq.com/openai/v1", "CARDIOSYNX_AI_NARRATIVES": "true",
}


class NarrativeTests(unittest.TestCase):
    def setUp(self):
        reset_rate_limits()
        self.enterContext(patch.dict(os.environ, ENV))
        self.client = TestClient(app)
        self.calls = []
        self.responses = {}
        _clients.cache_clear()
        self.addCleanup(_clients.cache_clear)
        self.addCleanup(_write.cache_clear)

        def respond(model, content):
            self.calls.append((model, content))
            sections = json.loads(content)
            paragraphs = {
                key: ". ".join(group[-1][0].upper() + group[-1][1:]
                               for group in reversed(groups)) + "."
                for key, groups in sections.items()
            }
            override = self.responses.get(model)
            if isinstance(override, Exception):
                raise override
            if override:
                return override(paragraphs)
            return json.dumps(paragraphs)

        def gemini(*, model, input, **kwargs):
            return SimpleNamespace(output_text=respond(model, input))

        def groq(client, payload):
            content = respond(payload["model"], payload["messages"][-1]["content"])
            return {"choices": [{"message": {"content": content}}]}

        sdk = SimpleNamespace(interactions=SimpleNamespace(create=gemini))
        self.enterContext(patch.object(GeminiInteractionsClient, "_sdk_client", return_value=sdk))
        self.enterContext(patch.object(OpenAICompatibleClient, "_post", groq))
        suffix = uuid.uuid4().hex[:12]
        reg = self.client.post("/auth/register", json={
            "email": f"narrative-{suffix}@example.com", "password": "StrongPass1",
            "hospital_name": f"Private Hospital {suffix}",
        })
        self.assertEqual(reg.status_code, 201, reg.text)
        self.headers = {"Authorization": "Bearer " + reg.json()["access_token"]}
        hid = reg.json()["user"]["memberships"][0]["hospital_id"]
        patient = self.client.post(f"/hospitals/{hid}/patients", headers=self.headers, json={
            "full_name": "Private Patient", "consent_status": "granted",
        })
        self.pid = patient.json()["patient_id"]
        self.path = f"/patients/{self.pid}/"
        record = self.client.post("/ehr/records", headers=self.headers, json={
            "patient_id": self.pid,
            "structured_static": {"sbp": 120, "dbp": 80, "heart_rate": 72, "age": 54, "sex": "F"},
        })
        self.assertEqual(record.status_code, 201, record.text)
        self.assertEqual(self.calls, [])

    def get(self, path="analysis"):
        response = self.client.get(self.path + path, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text[:300])
        return response.json()

    def test_verified_summaries_and_dossier(self):
        original = store.get_report(self.pid)
        local = self.get("analysis?ai=false")["report"]
        self.assertEqual(self.calls, [])
        report = self.get()["report"]
        self.assertEqual(report["pressure"], local["pressure"])
        self.assertEqual(report["theta"], local["theta"])
        for name in ("patient_summary", "clinician_summary"):
            self.assertEqual(report[name]["source"], "gemini")
            self.assertEqual(report[name]["model"], PRIMARY)
            self.assertIn("120/80 mmHg", report[name]["text"])
            self.assertNotIn("{", report[name]["text"])
        self.assertIn(original["patient_summary"]["status_text"], report["patient_summary"]["text"])
        self.assertEqual(local["patient_summary"]["guidance"], report["patient_summary"]["guidance"])
        self.assertEqual(self.get("reports")["report"]["clinician_summary"], report["clinician_summary"])
        current = self.client.post("/assistant/messages", headers=self.headers, json={
            "patient_id": self.pid, "text": "how am I doing?",
        }).json()
        self.assertEqual(current["validation_status"]["explanation_source"], "gemini")
        self.assertIn(report["patient_summary"]["text"], current["text"])
        dossier = self.get("cardiologist-dossier")
        note = dossier["specialist_consult_narrative"]
        self.assertEqual(note["source"], "gemini")
        self.assertEqual(note["verification"], "clinical_review_required")
        direct = self.get("cardiologist-dossier?ai=false")["specialist_consult_narrative"]
        self.assertEqual(note["text"].split("IMPRESSION:")[1], direct["text"].split("IMPRESSION:")[1])
        pdf = self.client.get(self.path + "cardiologist-dossier/pdf", headers=self.headers)
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertEqual(store.get_report(self.pid), original)
        self.assertEqual([name for name, _ in self.calls], [PRIMARY, PRIMARY])
        for _, prompt in self.calls:
            self.assertNotIn(self.pid, prompt)
            self.assertNotIn("Private", prompt)
            self.assertNotRegex(prompt, r"\d")

    def test_unavailable_gemini_then_groq(self):
        self.responses[PRIMARY] = RuntimeError("503 high demand")
        output = self.get()["report"]["clinician_summary"]
        self.assertEqual([name for name, _ in self.calls], [PRIMARY, QWEN])
        self.assertEqual((output["source"], output["model"]), ("groq", QWEN))

    def test_live_check_probes_every_model_independently(self):
        from deployment.check_narratives import main

        with patch("builtins.print") as output:
            self.assertEqual(main(), 0)
        self.assertEqual([model for model, _ in self.calls], [PRIMARY, QWEN, BACKUP])
        self.assertNotIn("fake-", str(output.call_args_list))

    def test_invalid_or_missing_facts_retry_last_gemini(self):
        def added_fact(paragraphs):
            paragraphs["patient"] += " Change your medicine."
            return json.dumps(paragraphs)

        self.responses.update({PRIMARY: added_fact, QWEN: lambda p: json.dumps({"patient": p["patient"]})})
        output = self.get()["report"]["patient_summary"]
        self.assertEqual([name for name, _ in self.calls], [PRIMARY, QWEN, BACKUP])
        self.assertEqual((output["source"], output["model"]), ("gemini", BACKUP))
        self.assertNotIn("medicine.", output["text"])

    def test_all_failed_keep_local_report(self):
        self.responses = {name: lambda p: "not JSON" for name in (PRIMARY, QWEN, BACKUP)}
        self.assertEqual(self.get()["report"], self.get("analysis?ai=false")["report"])
        self.assertEqual([name for name, _ in self.calls], [PRIMARY, QWEN, BACKUP])

    def test_consent_and_switches(self):
        for key in ("CARDIOSYNX_AI_NARRATIVES", "LLM_API_ENABLED"):
            with patch.dict(os.environ, {key: "false"}):
                self.assertFalse(_llm_api_status()["narratives_enabled"])
                self.assertEqual(self.get()["report"]["patient_summary"]["source"], "deterministic_rules")
        response = self.client.post(self.path + "consent", headers=self.headers, json={
            "consent_status": "granted", "expires_at": 1.0,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.get()["report"]["patient_summary"]["source"], "deterministic_rules")
        self.assertEqual(self.calls, [])

    def test_urgent_review_does_not_wait_for_writer(self):
        response = self.client.post("/ehr/records", headers=self.headers, json={
            "patient_id": self.pid, "care_context": {"symptoms": ["chest_pain"]},
        })
        self.assertEqual(response.status_code, 201, response.text)
        view = self.get()
        summary = view["report"]["patient_summary"]
        self.assertTrue(summary["has_emergency_alert"])
        self.assertEqual(summary["status_text"], view["care_plan"]["next_action"])
        self.assertEqual(self.get("cardiologist-dossier")["specialist_consult_narrative"]["source"],
                         "deterministic_rules")
        self.assertEqual(self.calls, [])

    def test_what_if_truth_and_claim_direction(self):
        original = store.get_report(self.pid)

        def contradict(paragraphs):
            return json.dumps(paragraphs).replace("rose", "wrong").replace("fell", "rose").replace("wrong", "fell")

        self.responses[PRIMARY] = contradict
        for key, value in (("sbp", 132), ("heart_rate", 83)):
            data = {"changes": [{"parameter": key, "mode": "set", "value": value}]}
            plain, written = [
                self.client.post(self.path + "what-if" + flag, headers=self.headers, json=data).json()
                for flag in ("?ai=false", "")
            ]
            self.assertIn("validation_status", written, written)
            self.assertEqual(written["validation_status"]["explanation_source"], "groq")
            for field in ("pressure_delta_mmhg", "warnings", "simulation_mode"):
                self.assertEqual(written[field], plain[field])
            self.assertEqual(written["scenario"]["pressures"], plain["scenario"]["pressures"])
            explanation = written["explanation"].splitlines()
            self.assertEqual(explanation[:1] + explanation[2:], plain["explanation"].splitlines())
            for param in ("SBP", "DBP"):
                delta = round(plain["pressure_delta_mmhg"][param], 1)
                if delta:
                    verb = "rose" if delta > 0 else "fell"
                    self.assertIn(f"{verb} by {abs(delta):.1f} mmHg", explanation[1])
        self.assertEqual(store.get_report(self.pid), original)


def test_provider_config_and_key_isolation():
    with patch.dict(os.environ, ENV):
        status = _llm_api_status()
        assert [step["model"] for step in status["route"]] == [PRIMARY, QWEN, BACKUP]
        assert "fake-" not in json.dumps(status) + repr(hosted_models())
        with patch.dict(os.environ, {"GEMINI_FALLBACK_MODEL": PRIMARY}):
            assert len(hosted_models()) == 2
        with patch.dict(os.environ, {"LLM_API_URL": "https://example.com"}):
            assert all(item.key != "fake-groq" for item in hosted_models())
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "LLM_PROVIDER": "gemini"}):
            assert all(item.key != "fake-groq" for item in hosted_models())


def test_gemini_without_current_sdk_uses_stateless_rest():
    client = GeminiInteractionsClient(api_key="fake-google")
    data = {"steps": [{"type": "model_output", "content": [{"type": "text", "text": "{}"}]}]}
    with patch.object(client, "_sdk_client", return_value=None), patch("http.client.HTTPSConnection") as https:
        connection = https.return_value
        connection.getresponse.return_value.status = 200
        connection.getresponse.return_value.read.return_value = json.dumps(data).encode()
        assert client.complete_json("test", [{"role": "user", "content": "sample"}], {"type": "object"}) == "{}"
        assert https.call_args.args[0] == "generativelanguage.googleapis.com"
        method, path, payload = connection.request.call_args.args
        assert (method, path) == ("POST", "/v1beta/interactions")
        assert json.loads(payload)["store"] is False
        assert json.loads(payload)["response_format"]["schema"] == {"type": "object"}
        assert b"fake-google" not in payload
        connection.close.assert_called_once()
