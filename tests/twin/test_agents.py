"""Integration checks for the local agent package."""

import unittest


class AgentPackageTests(unittest.TestCase):
    def test_agent_modules_import_as_package(self):
        import agents.agent_one
        import agents.agent_two

    def test_agent_two_rejects_treatment_requests_before_llm(self):
        from agents.agent_two import TREATMENT_PATTERN, TREATMENT_MESSAGE

        self.assertIsNotNone(TREATMENT_PATTERN.search("what if I take lisinopril"))
        self.assertIn("medications or treatments", TREATMENT_MESSAGE)

    def test_agent_two_request_has_valid_json_retry_parser(self):
        from agents.agent_two import parse_llm_output

        intent, problem = parse_llm_output(
            '{"action":"what_if","changes":[{"parameter":"sbp","mode":"set","value":130}]}'
        )
        self.assertIsNone(problem)
        self.assertEqual(intent["action"], "what_if")

        intent, problem = parse_llm_output("not json")
        self.assertIsNone(intent)
        self.assertIn("not valid JSON", problem)

    def test_agent_prompts_document_downstream_contracts(self):
        from agents.agent_one import AgentOne
        from agents.agent_two import build_system_prompt

        agent_one_prompt = AgentOne.SYSTEM_PROMPT
        self.assertIn("field blocks", agent_one_prompt)
        self.assertIn("R, C, and SV", agent_one_prompt)
        self.assertIn("what-if payload", agent_one_prompt)
        self.assertIn("PATIENT SUMMARY", agent_one_prompt)
        self.assertIn("CLINICIAN NOTE", agent_one_prompt)
        self.assertIn("validated=true/false", agent_one_prompt)

        agent_two_prompt = build_system_prompt()
        self.assertIn("EHR document/record", agent_two_prompt)
        self.assertIn("quality-aware fusion", agent_two_prompt)
        self.assertIn("exact numerical Windkessel", agent_two_prompt)
        self.assertIn("Cuff readings", agent_two_prompt)
        self.assertIn("Reply with exactly one JSON object", agent_two_prompt)


if __name__ == "__main__":
    unittest.main()
