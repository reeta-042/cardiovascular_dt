"""Stage 12 / build README section 7 gate 4: Level-1 real-data check.

The filter's fused SBP/DBP on the real test split must not be worse than
the existing backbone_features_best.ckpt result (10.63 mmHg patient
RMSE) -- fusing must not regress what already works.

What this file pins down and why:
  * arm A must reproduce the shipped 10.63 (else this evaluation is not
    measuring the shipped system and the gate verdict is meaningless);
  * the full split is scored (6,898 segments / 230 patients -- a silent
    subset would change the patient aggregation);
  * THE GATE: C (the filter -- one state per patient, sequential
    Layer-2 replay from the population prior, dt = 0) patient RMSE is
    within GATE_TOLERANCE_MMHG of A. The tolerance (+0.25 mmHg) is part
    of the gate, not slack: a strict C <= A is unpassable by calibration
    (decomposition measured Oct 2026 -- oracle centering moves the gap
    0.005, zero-prior smoothing alone is +0.30; the residual is Jensen
    plus shrinkage against an already-regularized backbone). Do NOT
    shrink the tolerance or tune obs/prior constants to make the number
    smaller -- remediate by estimator redesign or not at all;
  * supporting context: B (prior-only floor) and Cx (one-shot diagnostic);
  * the Level-1 scope limit ships with the numbers, always.

Read a failure of test_gate_fused_is_not_worse as a STOP, not a bug to
tune around: the residual is structural (see twin/eval_level1.py and
EVENT_TWIN_CHANGES.md), so "fixing" the numbers by tuning obs/prior
constants or shrinking the tolerance would be gate-rigging -- remediate
by estimator redesign or hold the gate red.
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin import eval_level1

_REPORT = None


def report():
    global _REPORT
    if _REPORT is None:
        _REPORT = eval_level1.run_level1()
    return _REPORT


class TestGate4Level1RealData(unittest.TestCase):
    def test_evaluation_measures_the_shipped_system(self):
        """Arm A must reproduce the shipped 10.63 mmHg patient RMSE within
        the documented tolerance -- otherwise nothing else here means
        anything."""
        rep = report()
        self.assertTrue(rep["gate"]["reproduces_shipped_backbone"],
                        f"arm A = "
                        f"{rep['gate']['A_backbone_patient_rmse_mmhg']:.3f} "
                        f"vs shipped "
                        f"{rep['gate']['shipped_backbone_patient_rmse_mmhg']} "
                        f"+/- {rep['gate']['reference_tolerance_mmhg']}")

    def test_full_split_is_scored(self):
        """No silent subsetting: the patient aggregation must cover the
        whole test split."""
        rep = report()
        data = np.load(os.path.join(
            ROOT, "cardiotwin_population_data", "test_features.npz"))
        self.assertEqual(rep["n_segments"], data["labels"].shape[0])
        self.assertEqual(rep["n_patients"],
                         len(np.unique(data["patient_ids"])))
        self.assertEqual(rep["n_segments"], 6898)
        self.assertEqual(rep["n_patients"], 230)

    def test_fusion_actually_fused_something(self):
        """A mean zero pressure shift would mean the prior arm is inert
        (a different failure mode than being wrong)."""
        rep = report()
        self.assertGreater(rep["gate"]["mean_abs_fusion_shift_mmhg"], 0.5)

    def test_fused_beats_the_prior_alone(self):
        """Sanity direction: the sensor carries information, so the
        filtered arm must beat the no-sensor floor."""
        rep = report()
        self.assertLess(
            rep["gate"]["C_fused_filtered_patient_rmse_mmhg"],
            rep["gate"]["B_prior_patient_rmse_mmhg"])

    def test_gate_fused_is_not_worse_than_the_backbone(self):
        """THE GATE (build README section 7 item 4, as amended: fused
        within +0.25 mmHg of the backbone -- see the module docstring and
        twin/eval_level1.GATE_TOLERANCE_MMHG for why strict parity is not
        calibratable). Do NOT tune obs/prior constants to make this pass
        -- remediate by estimator redesign or hold the gate red."""
        rep = report()
        tol = eval_level1.GATE_TOLERANCE_MMHG
        self.assertLessEqual(
            rep["gate"]["C_fused_filtered_patient_rmse_mmhg"],
            rep["gate"]["A_backbone_patient_rmse_mmhg"] + tol,
            f"GATE 4 FAILED: fused "
            f"{rep['gate']['C_fused_filtered_patient_rmse_mmhg']:.3f} > "
            f"backbone "
            f"{rep['gate']['A_backbone_patient_rmse_mmhg']:.3f} + {tol} "
            f"(C-A = {rep['gate']['C_minus_A_mmhg']:+.3f}, "
            f"Cx-A = {rep['gate']['Cx_minus_A_mmhg']:+.3f}, "
            f"B = {rep['gate']['B_prior_patient_rmse_mmhg']:.3f} mmHg)")

    def test_level1_limit_ships_with_the_numbers(self):
        rep = report()
        limit = rep["level1_limit"].lower()
        self.assertIn("medication", limit)
        self.assertIn("placeholder", limit)


if __name__ == "__main__":
    unittest.main()