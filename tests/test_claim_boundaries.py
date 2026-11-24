"""Gate I: the repository's own status vocabulary and claim boundaries."""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]


class TestClaimBoundaries(unittest.TestCase):

    def test_validation_status_keeps_the_disclaimer_and_vocabulary(self):
        text = (ROOT / "docs" / "validation_status.md").read_text(
            encoding="utf-8")
        self.assertIn("Nothing in this repository is clinically validated",
                      text)
        for term in ("deterministic", "research_only", "synthetic_only",
                     "real_data_validated", "clinically_validated"):
            self.assertIn(f"`{term}`", text)

    def test_no_document_claims_formal_device_validation(self):
        prohibited = ("esh/aami validated", "aami validated", "iso validated",
                      "iso 81060 validated")
        for path in DOCS:
            lowered = path.read_text(encoding="utf-8").lower()
            for phrase in prohibited:
                self.assertNotIn(phrase, lowered,
                                 f"{path.name} contains {phrase!r}")

    def test_api_contract_exposes_concise_validation_status(self):
        source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
        self.assertIn('"validation_status": {"deterministic": "True"}', source)
        self.assertNotIn('"clinical_retraining"', source)

    def test_synthetic_training_is_labelled_synthetic_only(self):
        source = (ROOT / "training" / "train_prior_aware_cohort.py").read_text(
            encoding="utf-8")
        self.assertIn("synthetic_only", source)


if __name__ == "__main__":
    unittest.main()
