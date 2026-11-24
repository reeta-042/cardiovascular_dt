"""Numeric claim verification tests."""

from __future__ import annotations

import unittest

from app.services.claim_verifier import verify_numeric_claims


class ClaimVerifierTests(unittest.TestCase):
    def test_accepts_numbers_present_in_fact_sheet(self):
        facts = {"baseline": {"SBP": 132.0, "DBP": 86.0},
                 "changes": [{"value": 70.0}]}
        ok, violations = verify_numeric_claims(
            "Baseline 132.0/86.0 and heart rate 70.", facts)
        self.assertTrue(ok, violations)
        self.assertEqual(violations, [])

    def test_rejects_invented_number_and_fails_closed(self):
        facts = {"SBP": 132.0}
        ok, violations = verify_numeric_claims("The value is 999 mmHg.", facts)
        self.assertFalse(ok)
        self.assertEqual(violations, ["999"])

    def test_allows_reading_level_ordinal_not_clinical_claim(self):
        ok, violations = verify_numeric_claims(
            "Use an 8th grade reading level.", {"SBP": 132.0})
        self.assertTrue(ok, violations)

    def test_empty_explanation_is_rejected(self):
        ok, violations = verify_numeric_claims("", {})
        self.assertFalse(ok)
        self.assertEqual(violations, ["empty explanation"])


if __name__ == "__main__":
    unittest.main()
