"""Gate 2/3: EHR extraction, reconciliation, and the record contract."""

import unittest

from ehr.extraction import extract_candidates
from ehr.ocr.reconciliation import (
    reconcile_candidates,
    single_engine_result,
)
from ehr.pipeline import compile_ehr_record
from ehr.schemas import STATUS_NEEDS_REVIEW, STATUS_REJECTED, STATUS_VALIDATED
from ehr.validation import engines_agree, validate_value


def _tess(text, conf=0.9):
    return extract_candidates(text, "tesseract", conf)


def _easy(text, conf=0.9):
    return extract_candidates(text, "easyocr", conf)


GOOD = "Age: 58\nSex: Male\nBP: 148/94 mmHg\nHeart Rate: 82 bpm\n" \
       "Creatinine: 1.2\nWeight: 88 kg\nHeight: 172 cm"


class TestValidation(unittest.TestCase):
    def test_out_of_range_is_invalid_with_reason(self):
        ok, reason = validate_value("sbp", 400.0)
        self.assertFalse(ok)
        self.assertIn("outside plausible range", reason)

    def test_nan_rejected(self):
        ok, reason = validate_value("sbp", float("nan"))
        self.assertFalse(ok)
        self.assertIn("non-numeric", reason)

    def test_tolerances(self):
        self.assertTrue(engines_agree("sbp", 148.0, 149.5))   # within 2 mmHg
        self.assertFalse(engines_agree("sbp", 148.0, 151.0))  # beyond 2 mmHg
        self.assertTrue(engines_agree("age", 58.0, 58.0))     # age: exact only
        self.assertFalse(engines_agree("age", 58.0, 59.0))
        self.assertTrue(engines_agree("weight_kg", 88.0, 88.8))   # 1%
        self.assertFalse(engines_agree("weight_kg", 88.0, 89.0))


class TestReconciliation(unittest.TestCase):
    def test_two_engine_agreement_selects_reconciled(self):
        res = reconcile_candidates(_tess("BP: 148/94 mmHg"),
                                   _easy("BP: 148/95 mmHg"))
        self.assertIn("sbp", res.static)
        self.assertEqual(res.static["sbp"].source_engine, "reconciled")
        self.assertEqual(res.conflicts, [])

    def test_conflict_preserves_both_values_and_drops_field(self):
        res = reconcile_candidates(_tess("BP: 148/94 mmHg"),
                                   _easy("BP: 160/100 mmHg"))
        self.assertNotIn("sbp", res.static)   # never silently averaged
        self.assertNotIn("dbp", res.static)
        fields = {c["field"] for c in res.conflicts}
        self.assertEqual(fields, {"sbp", "dbp"})
        self.assertTrue(res.has_critical_conflict)
        sbp_conf = next(c for c in res.conflicts if c["field"] == "sbp")
        self.assertEqual(sbp_conf["tesseract"]["value"], 148.0)
        self.assertEqual(sbp_conf["easyocr"]["value"], 160.0)
        self.assertEqual(sbp_conf["resolution"], "unresolved_keep_both")

    def test_single_engine_makes_no_agreement_claim(self):
        res = single_engine_result(_tess("BP: 148/94 mmHg"), "tesseract",
                                   note="only one engine")
        self.assertEqual(res.ocr_mode, "single_engine")
        self.assertIn("sbp", res.static)
        self.assertEqual(res.static["sbp"].source_engine, "tesseract")

    def test_invalid_values_are_dropped_not_used(self):
        res = reconcile_candidates(_tess("BP: 999/94 mmHg"),
                                   _easy("BP: 999/95 mmHg"))
        self.assertNotIn("sbp", res.static)
        self.assertTrue(any(b["field"] == "sbp" for b in res.invalid))


class TestPipeline(unittest.TestCase):
    def test_dual_engine_agreement_is_validated(self):
        rec = compile_ehr_record(
            patient_id="p1",
            tesseract_text=GOOD, tesseract_conf=0.9,
            easyocr_text=GOOD.replace("148/94", "148/95"), easyocr_conf=0.91)
        self.assertEqual(rec.status, STATUS_VALIDATED)
        self.assertEqual(rec.schema_version, "ehr-record-v1")
        self.assertEqual(rec.quality.ocr_mode, "dual_engine")
        self.assertIn("bp_category", rec.ehr_derived)
        self.assertIn("map", rec.ehr_derived)
        self.assertIn("bmi", rec.ehr_derived)
        self.assertNotIn("cha2ds2_vasc_score", rec.ehr_derived)

    def test_single_engine_is_needs_review(self):
        rec = compile_ehr_record(
            patient_id="p2", tesseract_text=GOOD, tesseract_conf=0.9)
        self.assertEqual(rec.status, STATUS_NEEDS_REVIEW)
        self.assertEqual(rec.quality.ocr_mode, "single_engine")
        self.assertTrue(rec.quality.assumptions)

    def test_low_confidence_flagged(self):
        rec = compile_ehr_record(
            patient_id="p3", tesseract_text=GOOD, tesseract_conf=0.4,
            easyocr_text=GOOD, easyocr_conf=0.45)
        self.assertEqual(rec.status, STATUS_NEEDS_REVIEW)
        self.assertTrue(rec.quality.low_confidence_fields)

    def test_missing_required_field_is_needs_review(self):
        text = "Age: 58\nBP: 148/94 mmHg"   # no heart_rate
        rec = compile_ehr_record(
            patient_id="p4", tesseract_text=text, tesseract_conf=0.9,
            easyocr_text=text, easyocr_conf=0.9)
        self.assertEqual(rec.status, STATUS_NEEDS_REVIEW)
        self.assertIn("heart_rate", rec.quality.missing_fields)

    def test_out_of_range_value_is_flagged_not_accepted(self):
        bad = "Age: 580\nBP: 148/94 mmHg\nHeart Rate: 82 bpm"
        rec = compile_ehr_record(
            patient_id="p5", tesseract_text=bad, tesseract_conf=0.9,
            easyocr_text=bad, easyocr_conf=0.9)
        self.assertEqual(rec.status, STATUS_NEEDS_REVIEW)
        self.assertIn("age_FLAGGED", rec.fields)
        self.assertFalse(rec.fields["age_FLAGGED"].valid)
        self.assertNotIn("age", rec.static)

    def test_no_blood_pressure_is_rejected(self):
        rec = compile_ehr_record(
            patient_id="p6", tesseract_text="Age: 40\nHeart Rate: 70 bpm",
            tesseract_conf=0.9, easyocr_text="Age: 40\nHeart Rate: 70 bpm",
            easyocr_conf=0.9)
        self.assertEqual(rec.status, STATUS_REJECTED)

    def test_critical_conflict_is_needs_review_not_rejected(self):
        rec = compile_ehr_record(
            patient_id="p7",
            tesseract_text="Age: 58\nBP: 148/94 mmHg\nHeart Rate: 82 bpm",
            tesseract_conf=0.9,
            easyocr_text="Age: 58\nBP: 160/100 mmHg\nHeart Rate: 82 bpm",
            easyocr_conf=0.9)
        self.assertEqual(rec.status, STATUS_NEEDS_REVIEW)
        self.assertTrue(rec.quality.field_conflicts)

    def test_structured_upload(self):
        rec = compile_ehr_record(
            patient_id="p8",
            structured_static={"sbp": 125, "dbp": 78, "heart_rate": 66,
                               "age": 39, "sex": "F"})
        self.assertEqual(rec.status, STATUS_VALIDATED)
        self.assertEqual(rec.quality.ocr_mode, "structured")
        self.assertEqual(rec.static["sex"], "F")

    def test_exactly_one_input_mode(self):
        with self.assertRaises(ValueError):
            compile_ehr_record(patient_id="p9")
        with self.assertRaises(ValueError):
            compile_ehr_record(patient_id="p9", tesseract_text="BP: 120/80",
                               structured_static={"sbp": 120, "dbp": 80})

    def test_no_prediction_fields_on_ehr_record(self):
        rec = compile_ehr_record(patient_id="p10", tesseract_text=GOOD,
                                 tesseract_conf=0.9, easyocr_text=GOOD,
                                 easyocr_conf=0.9)
        blob = str(rec.to_dict())
        for banned in ("posterior", "fused", "prediction", "theta_mean"):
            self.assertNotIn(banned, blob)


if __name__ == "__main__":
    unittest.main()
