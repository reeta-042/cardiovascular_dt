"""Tests for the twin-history prognosis adapter."""

import unittest
from unittest.mock import patch

from twin.prognosis import assess
from twin.state_schema import EHRUpdateEvent


class PrognosisTests(unittest.TestCase):
    def test_missing_bp_cannot_be_replaced_by_a_twin_estimate(self):
        events = [
            EHRUpdateEvent(patient_id="a", timestamp=1_700_000_000 + i * 86400,
                           static={"heart_rate": 76, "sbp": 120, **({"dbp": 75} if i else {})})
            for i in range(3)
        ]
        with patch("twin.prognosis.os.path.exists", return_value=True):
            result = assess(events)
        self.assertEqual(result["status"], "not_ready")
        self.assertEqual(result["visits_used"], 2)

    def test_empty_history_is_not_ready(self):
        result = assess([])
        self.assertEqual(result["status"], "not_ready")
        self.assertEqual(result["confidence"], "low")
        self.assertEqual(result["validation_status"], "research_only")

    def test_short_history_keeps_low_confidence(self):
        events = [
            EHRUpdateEvent(
                patient_id="p1", timestamp=1_700_000_000 + i,
                session_id=f"v{i}", source="test",
                static={"sbp": 140 + i, "dbp": 90, "heart_rate": 75,
                         "age": 55, "sex": "M"},
                rule_derived={},
            )
            for i in range(2)
        ]
        result = assess(events, model_path="missing-model.joblib")
        self.assertEqual(result["status"], "not_ready")
        self.assertEqual(result["confidence"], "low")
        self.assertEqual(result["visits_used"], 2)
        self.assertIn("history_caveat", result)


if __name__ == "__main__":
    unittest.main()
