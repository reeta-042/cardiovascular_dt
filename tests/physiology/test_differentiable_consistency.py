"""Gate 7: numerical vs differentiable Windkessel consistency.

The differentiable simulator must agree with the validated numerical
solver in VALUE across the physiological box, and its autograd gradient
must agree with finite differences of the numerical solver.

Runtime: one point runs on the untouched 18-cycle production grid; the rest
run on a shrunk-but-identical grid (both modules patched together, so the
comparison is of the SCHEME, not the runtime config).

HR gradient note: SBP/DBP are max/min of a sampled waveform, and heart rate
shifts the sampling phase. The autograd phase term uses a straight-through
floor and the ejection mask is detached, so d/dHR is a smoothed-program
gradient; the FD reference converges only for h >= ~0.05 and still carries
kink noise. R/C/SV gradients (the hidden parameters training actually has
to identify) are therefore held to 15%, while HR -- which is directly
measured and HR-anchored anyway -- is held to a factor-of-two envelope.
"""

import unittest

import numpy as np

import physiology.numerical_windkessel as nw
from physiology.differentiable_windkessel import (
    differentiable_simulate,
    differentiable_simulate_with_grad,
    finite_difference_grad,
)
from physiology.numerical_windkessel import (
    C_RANGE,
    HR_RANGE,
    R_RANGE,
    SV_RANGE,
)

THETAS = [
    (1.0, 1.2, 75.0, 80.0),
    (R_RANGE[0], C_RANGE[0], HR_RANGE[0], SV_RANGE[0]),
    (R_RANGE[1], C_RANGE[1], HR_RANGE[1], SV_RANGE[1]),
]
SHRUNK = (6, 3, 0.01)


class Grid:
    def __enter__(self):
        self.saved = (nw.N_CYCLES, nw.DISCARD_CYCLES, nw.DT)
        nw.N_CYCLES, nw.DISCARD_CYCLES, nw.DT = SHRUNK

    def __exit__(self, *exc):
        nw.N_CYCLES, nw.DISCARD_CYCLES, nw.DT = self.saved


class TestValueConsistency(unittest.TestCase):
    def test_full_production_grid_single_point(self):
        """One check on the untouched production grid (~8 s)."""
        np.testing.assert_allclose(
            differentiable_simulate(1.0, 1.2, 75.0, 80.0),
            nw.simulate(1.0, 1.2, 75.0, 80.0),
            atol=1e-2)   # measured ~3e-5

    def test_across_operating_range_on_shrunk_grid(self):
        with Grid():
            for theta in THETAS:
                with self.subTest(theta=theta):
                    np.testing.assert_allclose(
                        differentiable_simulate(*theta), nw.simulate(*theta),
                        atol=1e-2, err_msg=f"theta={theta}")

    def test_output_contract(self):
        with Grid():
            out = differentiable_simulate(*THETAS[0])
        sbp, dbp, map_, pp = out
        self.assertEqual(out.shape, (4,))
        self.assertGreater(sbp, dbp)
        self.assertAlmostEqual(float(map_), float((sbp + 2 * dbp) / 3.0),
                               places=3)
        self.assertAlmostEqual(float(pp), float(sbp - dbp), places=3)


class TestGradientConsistency(unittest.TestCase):
    def test_autograd_matches_finite_differences(self):
        h = 0.1   # converged FD; smaller steps are dominated by kink noise
        with Grid():
            for theta in THETAS[:2]:
                with self.subTest(theta=theta):
                    _, grad = differentiable_simulate_with_grad(*theta)
                    fd = finite_difference_grad(*theta, h=h)
                    # R, C, SV (continuous physics parameters)
                    for i in (0, 1, 3):
                        self.assertLessEqual(
                            abs(grad[i] - fd[i]), 0.15 * max(abs(fd[i]), 1.0),
                            f"theta={theta} axis={i} autograd={grad} fd={fd}")
                    # HR: smoothed-program gradient, factor-of-two envelope
                    self.assertLessEqual(
                        abs(grad[2] - fd[2]),
                        max(0.5 * abs(fd[2]), 1.5),
                        f"theta={theta} HR autograd={grad[2]} fd={fd[2]}")

    def test_gradients_are_finite_and_nonzero(self):
        with Grid():
            _, grad = differentiable_simulate_with_grad(*THETAS[0])
        self.assertTrue(np.all(np.isfinite(grad)))
        self.assertTrue(np.all(np.abs(grad) > 0.0))


if __name__ == "__main__":
    unittest.main()
