"""Gate 5: Bayesian fusion behavior."""

import unittest

import numpy as np

from fusion.bayesian_fusion import fuse
from twin.uncertainty import THETA_BOUNDS, ensure_psd

RHO_RC = -0.5


def _cov(sigmas, rho_rc=RHO_RC):
    cov = np.diag(np.square(sigmas))
    cov[0, 1] = cov[1, 0] = rho_rc * sigmas[0] * sigmas[1]
    return ensure_psd(cov)


WIDE_P = _cov([0.30, 0.30, 12.0, 30.0])
WIDE_S = _cov([0.25, 0.25, 10.0, 25.0])
MU_P = np.array([0.90, 0.80, 80.0, 80.0])
MU_S = np.array([1.10, 0.60, 100.0, 90.0])


class TestFusion(unittest.TestCase):
    def test_posterior_between_inputs(self):
        res = fuse(MU_P, WIDE_P, 0.9, MU_S, WIDE_S, 0.9)
        for i in range(4):
            lo, hi = sorted((MU_P[i], MU_S[i]))
            self.assertGreaterEqual(res.mean[i], lo - 1e-9)
            self.assertLessEqual(res.mean[i], hi + 1e-9)

    def test_prior_uncertainty_controls_influence(self):
        strong = fuse(MU_P, WIDE_P, 0.95, MU_S, WIDE_S, 0.5)
        weak = fuse(MU_P, WIDE_P, 0.05, MU_S, WIDE_S, 0.9)
        d_strong = np.linalg.norm(strong.mean - MU_P)
        d_weak = np.linalg.norm(weak.mean - MU_P)
        self.assertLess(d_strong, d_weak)
        # the weaker source caps the fused estimate's quality
        self.assertGreater(strong.provenance["prior_quality"], 0.5)
        self.assertLess(weak.provenance["prior_quality"], 0.5)

    def test_strong_sensor_can_move_the_posterior(self):
        tight_sensor = _cov([0.02, 0.02, 2.0, 5.0])
        res = fuse(MU_P, WIDE_P, 0.9, MU_S, tight_sensor, 0.95)
        self.assertLess(np.linalg.norm(res.mean - MU_S),
                        np.linalg.norm(res.mean - MU_P))

    def test_weak_sensor_does_not_overwhelm_a_good_prior(self):
        weak_sensor = _cov([0.60, 0.60, 40.0, 60.0])
        res = fuse(MU_P, WIDE_P, 0.95, MU_S, weak_sensor, 0.3)
        self.assertLess(np.linalg.norm(res.mean - MU_P),
                        np.linalg.norm(res.mean - MU_S))

    def test_posterior_stays_inside_the_physiological_box(self):
        res = fuse(MU_P, WIDE_P, 0.9, MU_S, WIDE_S, 0.9)
        for i in range(4):
            self.assertGreaterEqual(res.mean[i], THETA_BOUNDS[i, 0])
            self.assertLessEqual(res.mean[i], THETA_BOUNDS[i, 1])

    def test_uncertainty_contracts(self):
        res = fuse(MU_P, WIDE_P, 0.9, MU_S, WIDE_S, 0.9)
        for i in range(4):
            self.assertLess(res.covariance[i, i], min(WIDE_P[i, i],
                                                      WIDE_S[i, i]))

    def test_rc_correlation_is_preserved(self):
        res = fuse(MU_P, WIDE_P, 0.9, MU_S, WIDE_S, 0.9)
        rho = res.covariance[0, 1] / np.sqrt(res.covariance[0, 0] *
                                             res.covariance[1, 1])
        self.assertLess(rho, 0.0)   # stiffening pattern survives

    def test_equal_inputs_converge_on_that_input(self):
        res = fuse(MU_P, WIDE_P, 0.8, MU_P, WIDE_P, 0.8)
        np.testing.assert_allclose(res.mean, MU_P, atol=1e-9)

    def test_zero_quality_prior_falls_back_to_sensor(self):
        res = fuse(MU_P, WIDE_P, 0.0, MU_S, WIDE_S, 0.9)
        np.testing.assert_allclose(res.mean, MU_S)
        self.assertTrue(res.notes)

    def test_both_zero_quality_raises(self):
        with self.assertRaises(ValueError):
            fuse(MU_P, WIDE_P, 0.0, MU_S, WIDE_S, 0.0)

    def test_bad_shapes_raise(self):
        with self.assertRaises(ValueError):
            fuse(np.zeros(3), WIDE_P, 0.9, MU_S, WIDE_S, 0.9)
        with self.assertRaises(ValueError):
            fuse(MU_P, np.zeros((3, 3)), 0.9, MU_S, WIDE_S, 0.9)
        with self.assertRaises(ValueError):
            fuse(np.full(4, np.nan), WIDE_P, 0.9, MU_S, WIDE_S, 0.9)


if __name__ == "__main__":
    unittest.main()
