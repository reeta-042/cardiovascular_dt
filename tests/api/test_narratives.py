"""Exercise grounded hosted narrative synthesis, SubQ Savant 1.4 failover, and safety gates."""

import json
import os
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from agents.agent_two import GeminiInteractionsClient, OpenAICompatibleClient, SubQClient
from agents.narrative import _write
from app.main import app
from app.security.rate_limit import reset_rate_limits
from app.store import store
from deployment.health import _llm_api_status
from deployment.hosted import _clients, hosted_models, request_timeout

PRIMARY = "gemini-4-hydrogen"
SUBQ = "subq-savant-1.4"
QWEN = "qwen/qwen3.8-27b"

ENV = {
    "LLM_API_ENABLED": "true",
    "LLM_PROVIDER": "auto",
    "LLM_API_KEY": "",
    "GEMINI_API_KEY": "fake-google",
    "GEMINI_MODEL": PRIMARY,
    "GEMINI_FALLBACK_MODEL": "",
    "SUBQ_API_KEY": "fake-subq",
    "SUBQ_API_URL": "https://api.subq.ai/v1",
    "SUBQ_MODEL": SUBQ,
    "SUBQ_REASONING_EFFORT": "low",
    "GROQ_API_KEY": "fake-groq",
    "LLM_API_MODEL": QWEN,
    "LLM_API_URL": "https://api.groq.com/openai/v1",
    "CARDIOSYNX_AI_NARRATIVES": "true",
    "LLM_API_TIMEOUT_S": "15",
}


def _grounded_reply(facts: dict) -> dict:
    """Build realistic grounded prose strictly from the anonymized fact sheet."""
    if "simulation_mode" in facts:
        base = facts["baseline"]
        scen = facts["scenario"]
        delta = facts["pressure_delta_mmhg"]
        direction = facts["direction"]
        mode = (
            "inverse target fit"
            if facts["simulation_mode"] == "inverse_target"
            else "forward sensitivity simulation"
        )
        sbp_dir = direction["SBP"]
        dbp_dir = direction["DBP"]
        text = (
            f"In this {mode}, simulated blood pressure moved from "
            f"{base['SBP']:.1f}/{base['DBP']:.1f} mmHg to {scen['SBP']:.1f}/{scen['DBP']:.1f} mmHg "
            f"(MAP {scen['MAP']:.1f} mmHg, PP {scen['PP']:.1f} mmHg, CO {scen['CO_L_per_min']:.2f} L/min). "
            f"Systolic pressure {sbp_dir} by {abs(delta['SBP']):.1f} mmHg and diastolic pressure "
            f"{dbp_dir} by {abs(delta['DBP']):.1f} mmHg under the 2-element Windkessel model "
            f"(R {scen['R']:.2f}, C {scen['C']:.2f}, HR {scen['HR']:.1f} bpm). "
            "This hypothetical exploration cannot predict medication or treatment response; confirm with a validated cuff."
        )
        return {"scenario": text}
    if "filtered_pressures_mmhg" in facts:
        p = facts["filtered_pressures_mmhg"]
        h = facts["filtered_hemodynamics"]
        return {
            "specialist": (
                f"The longitudinal filter estimates BP at {p['SBP']:.1f}/{p['DBP']:.1f} mmHg "
                f"(MAP {p['MAP']:.1f} mmHg, PP {p['PP']:.1f} mmHg) with HR {h['heart_rate_bpm']:.1f} bpm, "
                f"SV {h['stroke_volume_ml']:.1f} mL, and CO {h['cardiac_output_l_per_min']:.2f} L/min. "
                f"Modelled resistance R ({h['resistance_R_mmhg_s_per_ml']:.2f}) and compliance C "
                f"({h['compliance_C_ml_per_mmhg']:.2f}) are unvalidated Windkessel intermediates; confirm clinically with a cuff."
            )
        }
    p = facts["estimated_pressures_mmhg"]
    h = facts["estimated_hemodynamics"]
    rec = facts.get("recorded_cuff")
    rec_clause = f" Your latest recorded entry was {rec}." if rec else ""
    return {
        "patient": (
            f"Your estimated blood pressure is {p['SBP']:.0f}/{p['DBP']:.0f} mmHg with an estimated "
            f"heart rate of {h['heart_rate_bpm']:.0f} bpm and pulse pressure of {p['PP']:.0f} mmHg."
            f"{rec_clause} "
            "Please confirm this reading with a validated clinic cuff and discuss it with your health worker."
        ),
        "clinician": (
            f"Estimated BP is {p['SBP']:.1f}/{p['DBP']:.1f} mmHg (MAP {p['MAP']:.1f} mmHg, "
            f"PP {p['PP']:.1f} mmHg), HR {h['heart_rate_bpm']:.1f} bpm, CO {h['cardiac_output_l_per_min']:.2f} L/min."
            f"{rec_clause} "
            "R, C, and SV remain unvalidated Windkessel model intermediates; confirm pressure with a validated cuff."
        ),
    }


class NarrativeTests(unittest.TestCase):
    def setUp(self):
        reset_rate_limits()
        self.enterContext(patch.dict(os.environ, ENV))
        self.client = TestClient(app)
        self.calls = []
        self.payloads = []
        self.responses = {}
        _clients.cache_clear()
        self.addCleanup(_clients.cache_clear)
        self.addCleanup(_write.cache_clear)

        def respond(model, content):
            self.calls.append((model, content))
            facts = json.loads(content)
            paragraphs = _grounded_reply(facts)
            override = self.responses.get(model)
            if isinstance(override, Exception):
                raise override
            if override:
                return override(paragraphs)
            return json.dumps(paragraphs)

        def gemini(*, model, input, **kwargs):
            return SimpleNamespace(output_text=respond(model, input))

        def openai_compat(client_obj, payload):
            self.payloads.append((client_obj.endpoint, dict(payload)))
            content = respond(payload["model"], payload["messages"][-1]["content"])
            return {"choices": [{"message": {"content": content}}]}

        sdk = SimpleNamespace(interactions=SimpleNamespace(create=gemini))
        self.enterContext(patch.object(GeminiInteractionsClient, "_sdk_client", return_value=sdk))
        self.enterContext(patch.object(OpenAICompatibleClient, "_post", openai_compat))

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

    def test_verified_summaries_and_dossier_without_pii(self):
        original = store.get_report(self.pid)
        local = self.get("analysis?ai=false")["report"]
        self.assertEqual(self.calls, [])

        analysis = self.get()
        report = analysis["report"]
        self.assertEqual(analysis["validation_status"]["explanation_source"], "gemini")
        self.assertEqual(analysis["validation_status"]["explanation_model"], PRIMARY)
        self.assertEqual(report["pressure"], local["pressure"])
        self.assertEqual(report["theta"], local["theta"])
        for name in ("patient_summary", "clinician_summary"):
            self.assertEqual(report[name]["source"], "gemini")
            self.assertEqual(report[name]["model"], PRIMARY)
            self.assertEqual(report[name]["mode"], "grounded_synthesis")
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
        self.assertEqual(note["model"], PRIMARY)
        self.assertEqual(note["verification"], "clinical_review_required")
        direct = self.get("cardiologist-dossier?ai=false")["specialist_consult_narrative"]
        self.assertEqual(note["text"].split("IMPRESSION:")[1], direct["text"].split("IMPRESSION:")[1])

        pdf = self.client.get(self.path + "cardiologist-dossier/pdf", headers=self.headers)
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertEqual(store.get_report(self.pid), original)
        self.assertEqual([name for name, _ in self.calls], [PRIMARY, PRIMARY])
        # Zero-PII check: patient ID, full name, and hospital name never leave the server.
        for _, prompt in self.calls:
            self.assertNotIn(self.pid, prompt)
            self.assertNotIn("Private", prompt)

    def test_unavailable_gemini_fails_over_to_subq_savant_1_4(self):
        self.responses[PRIMARY] = RuntimeError("503 high demand")
        output = self.get()["report"]["clinician_summary"]
        self.assertEqual([name for name, _ in self.calls], [PRIMARY, SUBQ])
        self.assertEqual((output["source"], output["model"]), ("subq", SUBQ))
        # Verify SubQ Savant 1.4 strict API requirements:
        # endpoint=api.subq.ai, reasoning_effort="low", NO temperature, NO max_tokens.
        endpoint, payload = self.payloads[-1]
        self.assertEqual(endpoint, "https://api.subq.ai/v1/chat/completions")
        self.assertEqual(payload["model"], SUBQ)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertNotIn("temperature", payload)
        self.assertNotIn("max_tokens", payload)

    def test_live_check_probes_every_model_independently(self):
        from deployment.check_narratives import main

        with patch("builtins.print") as output:
            self.assertEqual(main(), 0)
        self.assertEqual([model for model, _ in self.calls], [PRIMARY, SUBQ, QWEN])
        self.assertNotIn("fake-", str(output.call_args_list))

    def test_hallucinated_number_or_unsafe_advice_fails_over_to_subq_and_groq(self):
        def hallucinated_num(paragraphs):
            paragraphs["patient"] += " Your cholesterol is 295 mg/dL."
            return json.dumps(paragraphs)

        def unsafe_med(paragraphs):
            paragraphs["patient"] += " You should change your medicine immediately."
            return json.dumps(paragraphs)

        self.responses.update({PRIMARY: hallucinated_num, SUBQ: unsafe_med})
        output = self.get()["report"]["patient_summary"]
        self.assertEqual([name for name, _ in self.calls], [PRIMARY, SUBQ, QWEN])
        self.assertEqual((output["source"], output["model"]), ("groq", QWEN))
        self.assertNotIn("295", output["text"])
        self.assertNotIn("change your medicine", output["text"])

    def test_all_failed_keep_local_report(self):
        self.responses = {name: lambda p: "not JSON" for name in (PRIMARY, SUBQ, QWEN)}
        failed = self.get()
        local = self.get("analysis?ai=false")
        self.assertEqual(failed["report"], local["report"])
        self.assertTrue(failed["validation_status"]["explanation_skip_reason"].startswith("provider_error:"))
        self.assertEqual(local["validation_status"]["explanation_skip_reason"], "ai_disabled_for_request")
        self.assertEqual([name for name, _ in self.calls], [PRIMARY, SUBQ, QWEN])

    def test_missing_provider_and_disabled_request_explained_on_each_view(self):
        with patch("app.services.narratives.api_client", return_value=None):
            for view in ("analysis", "reports", "cardiologist-dossier"):
                status = self.get(view)["validation_status"]
                self.assertEqual(status["explanation_skip_reason"], "no_llm_provider_configured")
                self.assertEqual(status["explanation_source"], "deterministic_rules")
                off = self.get(view + "?ai=false")["validation_status"]
                self.assertEqual(off["explanation_skip_reason"], "ai_disabled_for_request")
        self.assertEqual(self.calls, [])

    def test_consent_and_switches(self):
        for key in ("CARDIOSYNX_AI_NARRATIVES", "LLM_API_ENABLED"):
            with patch.dict(os.environ, {key: "false"}):
                self.assertFalse(_llm_api_status()["narratives_enabled"])
                view = self.get()
                self.assertEqual(view["report"]["patient_summary"]["source"], "deterministic_rules")
                self.assertEqual(view["validation_status"]["explanation_skip_reason"],
                                 "llm_api_disabled" if key == "LLM_API_ENABLED" else "narratives_disabled")
        response = self.client.post(self.path + "consent", headers=self.headers, json={
            "consent_status": "granted", "expires_at": 1.0,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.get()["validation_status"]["explanation_skip_reason"], "consent_required")
        self.assertEqual(self.calls, [])

    def test_urgent_review_does_not_wait_for_writer(self):
        response = self.client.post("/ehr/records", headers=self.headers, json={
            "patient_id": self.pid, "care_context": {"symptoms": ["chest_pain"]},
        })
        self.assertEqual(response.status_code, 201, response.text)
        view = self.get()
        summary = view["report"]["patient_summary"]
        self.assertTrue(summary["has_emergency_alert"])
        self.assertEqual(view["validation_status"]["explanation_skip_reason"], "urgent_review")
        self.assertEqual(summary["status_text"], view["care_plan"]["next_action"])
        self.assertEqual(self.get("cardiologist-dossier")["specialist_consult_narrative"]["source"],
                         "deterministic_rules")
        self.assertEqual(self.calls, [])

    def test_what_if_expanded_explanation_and_direction_guard_with_subq_fallback(self):
        original = store.get_report(self.pid)

        def contradict(paragraphs):
            return json.dumps({
                "scenario": paragraphs["scenario"]
                .replace("rose", "TMP_UP")
                .replace("fell", "rose")
                .replace("TMP_UP", "fell")
            })

        self.responses[PRIMARY] = contradict
        for key, value in (("sbp", 132), ("heart_rate", 83)):
            data = {"changes": [{"parameter": key, "mode": "set", "value": value}]}
            plain, written = [
                self.client.post(self.path + "what-if" + flag, headers=self.headers, json=data).json()
                for flag in ("?ai=false", "")
            ]
            self.assertIn("validation_status", written, written)
            self.assertEqual(written["validation_status"]["explanation_source"], "subq")
            self.assertEqual(written["validation_status"]["explanation_model"], SUBQ)
            for field in ("pressure_delta_mmhg", "warnings", "simulation_mode"):
                self.assertEqual(written[field], plain[field])
            self.assertEqual(written["scenario"]["pressures"], plain["scenario"]["pressures"])
            explanation = written["explanation"].splitlines()
            self.assertEqual(explanation[:1] + explanation[2:], plain["explanation"].splitlines())
            self.assertIn("Windkessel", explanation[1])
            for param in ("SBP", "DBP"):
                delta = round(plain["pressure_delta_mmhg"][param], 1)
                if abs(delta) > 0.5:
                    verb = "rose" if delta > 0 else "fell"
                    self.assertIn(f"{verb} by {abs(delta):.1f} mmHg", explanation[1])
        self.assertEqual(store.get_report(self.pid), original)


def test_provider_config_subq_routing_and_timeout():
    with patch.dict(os.environ, ENV):
        status = _llm_api_status()
        # No unrequested gemini-4-neon; exact order is Hydrogen -> SubQ Savant 1.4 -> Groq.
        assert [step["model"] for step in status["route"]] == [PRIMARY, SUBQ, QWEN]
        assert status["provider"] == "gemini"
        assert status["fallback_provider"] == "subq"
        assert status["fallback_model"] == SUBQ
        assert "fake-" not in json.dumps(status) + repr(hosted_models())
        # Timeout headroom stays usable for reasoning models (never starved at 4s).
        assert request_timeout(2) >= 12.0
        assert request_timeout(3) >= 8.0
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            assert [m.model for m in hosted_models()] == [PRIMARY, SUBQ]
        with patch.dict(os.environ, {"LLM_API_URL": "https://example.com"}):
            assert all(item.key != "fake-groq" for item in hosted_models())
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "LLM_PROVIDER": "gemini"}):
            assert all(item.key != "fake-groq" for item in hosted_models())
        with patch.dict(os.environ, {"LLM_PROVIDER": "subq"}):
            only_subq = hosted_models()
            assert len(only_subq) == 1
            assert only_subq[0].provider == "subq"
            assert only_subq[0].model == SUBQ


def test_subq_client_request_constraints():
    client = SubQClient(api_key="fake-subq")
    captured = {}

    def fake_post(payload):
        captured.update(payload)
        return {"choices": [{"message": {"content": "```json\n{\"scenario\": \"ok\"}\n```"}}]}

    with patch.object(client, "_post", side_effect=fake_post):
        out = client.complete_json("system", [{"role": "user", "content": "{}"}], {"type": "object"})
        assert out == '{"scenario": "ok"}'
        assert client.endpoint == "https://api.subq.ai/v1/chat/completions"
        assert captured["model"] == "subq-savant-1.4"
        assert captured["reasoning_effort"] == "low"
        assert "temperature" not in captured
        assert "max_tokens" not in captured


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
