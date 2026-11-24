"""phi_M agreement gate (build README Stage 6 / Level-1 prerequisite).

The filter's observation function h(theta) = phi_M is a frozen neural
surrogate of the exact Windkessel solver. Before any filtering result
means anything, phi_M has to reproduce the solver it replaces, inside the
region where the solver itself is a meaningful reference (a solver run
into SBP = 300 mmHg is not a reference for anything).

The gate is the same number the surrogate training script enforces --
MAE_GATE_MMHG, read from training/train_surrogate.py so the two
cannot drift apart.

LEVEL 0: uniform thetas across the filter's operating box, no patient
data involved.
"""

import os
import re
import unittest

from twin import state_filter as sf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
SURROGATE_TRAINER = os.path.join(ROOT, "training", "train_surrogate.py")

N_SAMPLES = 500
SEED = 0
MIN_PLAUSIBLE_FRACTION = 0.25    # measured ~0.44; below this the MAE is
                                 # computed on too thin a slice to mean much
MAX_ABS_BIAS_MMHG = 0.20         # measured |bias| <= 0.04


def surrogate_mae_gate() -> float:
    """MAE_GATE_MMHG as defined by the training script (parse, do not
    import: importing that module pulls in mindspore and sets its global
    execution context)."""
    with open(SURROGATE_TRAINER, "r", encoding="utf-8") as fh:
        source = fh.read()
    m = re.search(r"^MAE_GATE_MMHG\s*=\s*([0-9.]+)", source, re.M)
    if not m:
        raise AssertionError(
            f"MAE_GATE_MMHG not found in {SURROGATE_TRAINER}; the phi_M "
            "gate has lost its single source of truth")
    return float(m.group(1))


class TestPhiMAgreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = surrogate_mae_gate()
        cls.report = sf.phi_m_vs_exact(n_samples=N_SAMPLES, seed=SEED)

    def test_reference_region_is_not_vacuous(self):
        self.assertGreaterEqual(
            self.report["plausible_fraction"], MIN_PLAUSIBLE_FRACTION,
            "too few sampled thetas produce a plausible exact pressure -- "
            "the MAE below would be measured on a sliver")

    def test_sbp_dbp_mae_is_within_the_gate(self):
        self.assertLessEqual(
            self.report["sbp_dbp_mae_mmhg"], self.gate,
            f"phi_M deviates from the exact solver by "
            f"{self.report['sbp_dbp_mae_mmhg']:.3f} mmHg MAE, gate is "
            f"{self.gate} mmHg")

    def test_each_axis_is_within_the_gate(self):
        for axis, mae in self.report["mae_mmhg"].items():
            self.assertLessEqual(
                mae, self.gate, f"{axis} MAE {mae:.3f} mmHg exceeds "
                                f"{self.gate} mmHg")

    def test_no_systematic_bias(self):
        for axis, bias in self.report["bias_mmhg"].items():
            self.assertLessEqual(
                abs(bias), MAX_ABS_BIAS_MMHG,
                f"{axis} is biased by {bias:+.3f} mmHg -- a biased "
                "observation function would push the filter off the truth "
                "even with perfect noise")


if __name__ == "__main__":
    unittest.main()
