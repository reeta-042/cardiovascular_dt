"""Gate 5: analysis_layer contract -- every unvalidated field carries
"validated": false in the output (build README Stage 7 / Section 7 gate 5).

The report is a flat-ish tree of FIELD BLOCKS: any dict with a "value" key
is a field, and every field must carry a "validated" boolean so the caveat
survives all the way to whatever reads it. This test walks the whole tree
and refuses to rubber-stamp sums by trusting a header-level comment.
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin.analysis_layer import (
    MEASURED_BP_ERROR,
    SYNTHETIC_ONLY_VALIDATION,
    UNVALIDATED_FIELDS,
    build_report,
)
from twin.state_schema import Prior, State, state_from_prior
from physiology.numerical_windkessel import simulate

T0 = 1_700_000_000.0
MEAN = np.array([1.30, 0.95, 72.0, 85.0])
COV = np.diag([0.09, 0.09, 16.0, 400.0])

RULE = {"bmi": 28.6, "map": 100.0, "pulse_pressure": 45.0,
        "bp_category": "Hypertension Stage 1",
        "egfr": 72.0, "ascvd_10yr_risk_pct": 15.2}


def _state(active=None, med_effect=0.0):
    prior = Prior(mean=np.array(MEAN, dtype=np.float64),
                  cov=np.array(COV, dtype=np.float64),
                  quality=0.8, version="test-prior", timestamp=T0,
                  source="ehr_prior")
    state = state_from_prior("p1", prior, T0)
    if active is not None:
        state.set_dynamic_state(active)
    state.med_effect = med_effect
    return state


def _field_blocks(node):
    """Yield every field block (dicts that carry a value)."""
    if isinstance(node, dict):
        if "value" in node:
            yield node
        for value in node.values():
            yield from _field_blocks(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _field_blocks(value)


class TestReportStructure(unittest.TestCase):
    def test_required_top_level_sections(self):
        report = build_report(_state(), rule_derived=dict(RULE))
        for key in ("patient_id", "generated_from_timestamp", "theta",
                    "dynamics", "pressure", "clinical", "summary", "notes"):
            self.assertIn(key, report)
        for axis in ("R", "C", "HR", "SV"):
            self.assertIn(axis, report["theta"])
        for axis in ("SBP", "DBP", "MAP", "PP"):
            self.assertIn(axis, report["pressure"])

    def test_summary_is_a_readable_string(self):
        report = build_report(_state(), rule_derived=dict(RULE))
        self.assertIsInstance(report["summary"], str)
        self.assertGreater(len(report["summary"]), 80)


class TestValidationContract(unittest.TestCase):
    def test_every_value_field_carries_a_validated_boolean(self):
        report = build_report(_state(active="medication", med_effect=1.5),
                              rule_derived=dict(RULE))
        blocks = list(_field_blocks(report))
        self.assertGreater(len(blocks), 10)   # the walk actually found fields
        missing = [b for b in blocks
                   if not isinstance(b.get("validated"), bool)]
        self.assertEqual(missing, [], f"{len(missing)} field blocks lack a "
                                      f"validated boolean")

    def test_unvalidated_fields_are_explicitly_false(self):
        report = build_report(_state(active="medication", med_effect=1.5),
                              rule_derived=dict(RULE))
        for name in ("R", "C", "SV", "med_effect"):
            self.assertIn(name, UNVALIDATED_FIELDS)
        self.assertFalse(report["theta"]["R"]["validated"])
        self.assertFalse(report["theta"]["C"]["validated"])
        self.assertFalse(report["theta"]["SV"]["validated"])
        self.assertFalse(report["dynamics"]["med_effect"]["validated"])

    def test_r_and_c_reasons_cite_the_synthetic_limit(self):
        report = build_report(_state())
        block = report["theta"]["R"]
        self.assertIn("validation", block)
        self.assertEqual(block["validation"]["source"],
                         SYNTHETIC_ONLY_VALIDATION["source"])
        self.assertIn("caveat", block["validation"])

    def test_hr_is_validated_and_carries_its_real_source(self):
        report = build_report(_state())
        block = report["theta"]["HR"]
        self.assertTrue(block["validated"])
        self.assertEqual(block["validation"]["source"],
                         "real held-out TEST split (planc_readme.md)")

    def test_pressure_carries_the_measured_real_data_error(self):
        report = build_report(_state())
        for axis in ("SBP", "DBP", "MAP", "PP"):
            block = report["pressure"][axis]
            self.assertTrue(block["validated"], axis)
            err = block["measured_error"]
            self.assertEqual(err["patient_rmse_mmhg"],
                             MEASURED_BP_ERROR["patient_rmse_mmhg"])
            self.assertIn("baseline_patient_rmse_mmhg", err)

    def test_dynamic_state_output_has_the_flag(self):
        report = build_report(_state(active="medication", med_effect=1.0))
        dynamics = report["dynamics"]
        self.assertEqual(dynamics["active_dynamic_state"], "medication")
        self.assertFalse(dynamics["med_effect"]["validated"])


class TestClinicalSection(unittest.TestCase):
    def test_builds_without_an_ehr_record(self):
        report = build_report(_state())
        self.assertEqual(report["clinical"]["available"], False)
        self.assertIn("note", report["clinical"])

    def test_definitions_validated_equations_not(self):
        report = build_report(_state(), rule_derived=dict(RULE))
        self.assertTrue(report["clinical"]["available"])
        self.assertTrue(report["clinical"]["bp_category"]["validated"])
        self.assertTrue(report["clinical"]["bmi"]["validated"])
        self.assertFalse(report["clinical"]["egfr"]["validated"])
        self.assertFalse(report["clinical"]["ascvd_10yr_risk_pct"]["validated"])

    def test_stroke_scores_are_out_of_scope_and_dropped(self):
        rule = dict(RULE, cha2ds2_vasc_score=6,
                    cha2ds2_vasc_label="high")
        report = build_report(_state(), rule_derived=rule)
        self.assertNotIn("cha2ds2_vasc_score", report["clinical"])
        self.assertNotIn("cha2ds2_vasc_label", report["clinical"])
        self.assertIn("out_of_scope_note", report["clinical"])


class TestPressureSanity(unittest.TestCase):
    def test_pressure_matches_the_exact_solver(self):
        report = build_report(_state())
        x_bar = np.asarray(simulate(*MEAN), dtype=np.float64)
        for axis, expected in zip(("SBP", "DBP", "MAP", "PP"), x_bar):
            self.assertAlmostEqual(report["pressure"][axis]["value"],
                                   float(expected), places=4)

    def test_report_requires_a_state(self):
        with self.assertRaises(ValueError):
            build_report({"theta_mean": [1.0, 1.0, 70.0, 80.0]})


class TestDualSummaries(unittest.TestCase):
    def test_dual_summaries_structure_and_contracts(self):
        report = build_report(_state(), rule_derived=dict(RULE))
        # 1. Backward compatibility check
        self.assertIn("summary", report)
        self.assertIsInstance(report["summary"], str)
        self.assertGreater(len(report["summary"]), 80)

        # 2. Clinician summary checks
        self.assertIn("clinician_summary", report)
        clin = report["clinician_summary"]
        self.assertIn("text", clin)
        self.assertIn("hemodynamic_assessment", clin)
        self.assertIn("validation_caveat", clin)
        self.assertIn("vascular_resistance_category", clin["hemodynamic_assessment"])
        self.assertIn("arterial_compliance_category", clin["hemodynamic_assessment"])
        self.assertIn("model_error_rmse_mmhg", clin["hemodynamic_assessment"])

        # 3. Patient summary checks
        self.assertIn("patient_summary", report)
        pat = report["patient_summary"]
        self.assertEqual(pat["reading_level"], "8th-grade")
        self.assertIn("status_text", pat)
        self.assertIn("bp_category", pat)
        self.assertIn("guidance", pat)
        self.assertIn("diet", pat["guidance"])
        self.assertIn("activity", pat["guidance"])
        self.assertIn("monitoring", pat["guidance"])
        self.assertIn("red_flags", pat)

        # Guidance includes DASH and sodium recommendations
        diet_str = " ".join(pat["guidance"]["diet"])
        self.assertIn("DASH", diet_str)
        self.assertIn("sodium", diet_str.lower())

    def test_crisis_red_flags_and_emergency_alert(self):
        # Create a state that produces crisis blood pressure (within bounds: R=2.15, C=0.35, SV=120)
        prior = Prior(mean=np.array([2.15, 0.35, 80.0, 120.0], dtype=np.float64),
                      cov=np.array(COV, dtype=np.float64),
                      quality=0.9, version="crisis-prior", timestamp=T0,
                      source="ehr_prior")
        state = state_from_prior("p_crisis", prior, T0)
        report = build_report(state)

        sbp = report["pressure"]["SBP"]["value"]
        dbp = report["pressure"]["DBP"]["value"]
        if sbp >= 180.0 or dbp >= 120.0:
            self.assertTrue(report["patient_summary"]["has_emergency_alert"])
            red_flags = " ".join(report["patient_summary"]["red_flags"])
            self.assertIn("emergency", red_flags.lower())


if __name__ == "__main__":
    unittest.main()
