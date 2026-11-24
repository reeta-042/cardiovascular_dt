"""Gate 4: EHR prior construction (means, bounds, quality, blocking)."""

import unittest

import numpy as np

from ehr.pipeline import compile_ehr_record
from ehr.prior_builder import PriorBuildError, build_ehr_prior
from ehr.schemas import EhrRecord
from twin.uncertainty import THETA_BOUNDS

GOOD = "Age: 58\nSex: Male\nBP: 148/94 mmHg\nHeart Rate: 82 bpm\n" \
       "Creatinine: 1.2\nWeight: 88 kg\nHeight: 172 cm"


def _record(**kwargs):
    params = dict(tesseract_text=GOOD, tesseract_conf=0.9,
                  easyocr_text=GOOD, easyocr_conf=0.9)
    params.update(kwargs)
    return compile_ehr_record(patient_id="t", **params)


class TestPriorBuilder(unittest.TestCase):
    def setUp(self):
        self.rec = _record()
        self.prior = build_ehr_prior(self.rec)

    def test_shape_and_bounds(self):
        self.assertEqual(self.prior.mean.shape, (4,))
        self.assertEqual(np.asarray(self.prior.covariance).shape, (4, 4))
        for i, (lo, hi) in enumerate(THETA_BOUNDS):
            self.assertGreaterEqual(self.prior.mean[i], lo)
            self.assertLessEqual(self.prior.mean[i], hi)

    def test_mean_tracks_severity(self):
        # Stage 2 hypertension: R above the 0.69 population centre, C below 0.99
        self.assertGreater(self.prior.mean[0], 0.69)
        self.assertLess(self.prior.mean[1], 0.99)
        self.assertAlmostEqual(self.prior.mean[2], 82.0)  # measured HR

    def test_metadata_and_status(self):
        d = self.prior.to_dict()
        self.assertEqual(d["source"], "ehr")
        self.assertEqual(d["validation_status"], "research_only")
        self.assertIn("sbp", d["inputs_used"])
        self.assertTrue(any("stroke volume" in a for a in d["assumptions"]))

    def test_rejected_record_is_blocked(self):
        rec = compile_ehr_record(patient_id="t",
                                 tesseract_text="Age: 40", tesseract_conf=0.9,
                                 easyocr_text="Age: 40", easyocr_conf=0.9)
        with self.assertRaises(PriorBuildError):
            build_ehr_prior(rec)

    def test_critical_conflict_is_blocked(self):
        rec = compile_ehr_record(
            patient_id="t",
            tesseract_text="Age: 58\nBP: 148/94 mmHg\nHeart Rate: 82 bpm",
            tesseract_conf=0.9,
            easyocr_text="Age: 58\nBP: 160/100 mmHg\nHeart Rate: 82 bpm",
            easyocr_conf=0.9)
        with self.assertRaises(PriorBuildError):
            build_ehr_prior(rec)

    def test_low_quality_reduces_prior_quality(self):
        good = build_ehr_prior(_record())
        low = build_ehr_prior(_record(tesseract_conf=0.4, easyocr_conf=0.4))
        self.assertLess(low.quality, good.quality)

    def test_stale_record_widens_covariance(self):
        fresh = build_ehr_prior(_record(measurement_timestamp=1_800_000_000.0),
                                as_of=1_800_000_000.0)
        old = build_ehr_prior(_record(measurement_timestamp=1_800_000_000.0),
                              as_of=1_800_000_000.0 + 3 * 31_557_600.0)
        self.assertTrue(np.all(np.diag(np.asarray(old.covariance)) >=
                               np.diag(np.asarray(fresh.covariance))))

    def test_measured_stroke_volume_narrows_sv(self):
        rec = _record()
        rec.static["stroke_volume_ml"] = 95.0
        prior = build_ehr_prior(rec)
        self.assertAlmostEqual(prior.mean[3], 95.0)
        wide = build_ehr_prior(_record())
        self.assertLess(np.sqrt(prior.covariance[3, 3]),
                        np.sqrt(wide.covariance[3, 3]))

    def test_minimal_record_still_yields_a_prior(self):
        rec = EhrRecord(
            patient_id="t", record_id="r", measurement_timestamp=0.0,
            source="test", static={"sbp": 130.0, "dbp": 85.0},
            status="needs_review",
            quality=None,
        )
        prior = build_ehr_prior(rec)
        self.assertEqual(prior.mean.shape, (4,))
        self.assertGreaterEqual(prior.quality, 0.0)


class TestValidatedRecordIntake(unittest.TestCase):
    """A client-supplied record must pass the schema contract and must not be
    able to claim a status it cannot justify."""

    def _compiled(self):
        return _record().to_dict()

    def test_round_trip_preserves_identity_and_status(self):
        original = _record()
        parsed = EhrRecord.from_dict(original.to_dict())
        self.assertEqual(parsed.patient_id, original.patient_id)
        self.assertEqual(parsed.record_id, original.record_id)
        self.assertEqual(parsed.status, original.status)

    def test_claimed_status_is_recomputed_from_evidence(self):
        data = self._compiled()
        data["status"] = "validated"
        data["quality"]["missing_fields"] = ["sbp"]
        parsed = EhrRecord.from_dict(data)
        self.assertEqual(parsed.status, "needs_review")
        self.assertEqual(
            parsed.provenance["status_recomputed_on_intake"],
            {"claimed": "validated", "recomputed": "needs_review"})

    def test_forged_validation_without_bp_is_rejected(self):
        data = self._compiled()
        data["status"] = "validated"
        data["static"] = {}
        data["quality"]["missing_fields"] = []
        parsed = EhrRecord.from_dict(data)
        self.assertEqual(parsed.status, "rejected")

    def test_wrong_schema_version_is_rejected(self):
        data = self._compiled()
        data["schema_version"] = "ehr-record-v999"
        with self.assertRaises(ValueError):
            EhrRecord.from_dict(data)

    def test_missing_identity_fields_are_rejected(self):
        data = self._compiled()
        del data["record_id"]
        with self.assertRaises(ValueError):
            EhrRecord.from_dict(data)

    def test_invalid_status_value_is_rejected(self):
        data = self._compiled()
        data["status"] = "trust-me"
        with self.assertRaises(ValueError):
            EhrRecord.from_dict(data)


if __name__ == "__main__":
    unittest.main()
