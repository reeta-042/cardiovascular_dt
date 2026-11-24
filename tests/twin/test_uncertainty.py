"""Unit tests for twin/uncertainty.py -- the shared covariance helpers.

These are pure-math checks: if the PSD/box/interval helpers are wrong, every
covariance downstream (observation, filter, report) is wrong too, so this is
the cheapest place to catch it.
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin import uncertainty as U


class TestCovarianceConditioning(unittest.TestCase):
    def test_ensure_psd_fixes_indefinite_matrix(self):
        bad = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues 3 and -1
        bad4 = np.eye(4)
        bad4[:2, :2] = bad
        fixed = U.ensure_psd(bad4)
        self.assertTrue(U.is_psd(fixed))
        self.assertGreaterEqual(np.min(np.linalg.eigvalsh(fixed)), U.PSD_FLOOR - 1e-15)

    def test_ensure_psd_does_not_mutate_input(self):
        cov = np.eye(4) * 0.5
        before = cov.copy()
        U.ensure_psd(cov)
        np.testing.assert_array_equal(cov, before)

    def test_symmetrize_removes_asymmetry(self):
        m = np.eye(4) * 2.0
        m[0, 1] = 0.3
        m[1, 0] = 0.1
        s = U.symmetrize(m)
        self.assertTrue(np.allclose(s, s.T))

    def test_diag_from_sigmas(self):
        cov = U.diag_from_sigmas([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(cov.shape, (4, 4))
        np.testing.assert_allclose(np.sqrt(np.diag(cov)), [0.1, 0.2, 0.3, 0.4],
                                   rtol=1e-6, atol=1e-6)
        self.assertTrue(U.is_psd(cov))

    def test_diag_from_sigmas_rejects_negative(self):
        with self.assertRaises(ValueError):
            U.diag_from_sigmas([1.0, -1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            U.diag_from_sigmas([1.0, np.nan, 1.0, 1.0])

    def test_widen_scales_and_stays_psd(self):
        cov = np.diag([0.1, 0.2, 0.3, 0.4])
        wide = U.widen(cov, 4.0)
        np.testing.assert_allclose(np.diag(wide), np.diag(cov) * 4.0, rtol=1e-6)
        self.assertTrue(U.is_psd(wide))
        with self.assertRaises(ValueError):
            U.widen(cov, -1.0)


class TestWeakSignalScaling(unittest.TestCase):
    def test_strong_signal_not_widened(self):
        self.assertAlmostEqual(U.weak_signal_scale(1.0), 1.0)

    def test_no_signal_widened_by_k(self):
        self.assertAlmostEqual(U.weak_signal_scale(0.0), 1.0 + U.WEAK_SIGNAL_K)

    def test_monotonic_in_strength(self):
        strengths = np.linspace(0.0, 1.0, 11)
        scales = [U.weak_signal_scale(s) for s in strengths]
        self.assertTrue(all(a >= b for a, b in zip(scales, scales[1:])))


class TestBoxProjection(unittest.TestCase):
    def test_clip_to_box(self):
        out = U.clip_to_box([0.0, 99.0, 1000.0, -5.0])
        np.testing.assert_allclose(out, [0.4, 2.0, 140.0, 30.0])

    def test_project_moves_mean_inside_and_caps_variance(self):
        mean = np.array([0.0, 3.0, 75.0, 80.0])          # outside on R and C
        cov = np.diag([4.0, 4.0, 4.0, 4.0])               # huge variances
        m, c = U.project_to_box(mean, cov)
        self.assertTrue(np.all(m >= U.THETA_BOUNDS[:, 0]))
        self.assertTrue(np.all(m <= U.THETA_BOUNDS[:, 1]))
        # variance on an axis whose mean sits on a wall must be capped
        self.assertLessEqual(c[0, 0], (2.2 - 0.4) ** 2 + 1e-9)
        self.assertTrue(U.is_psd(c))

    def test_project_is_pure(self):
        mean = np.array([1.0, 1.0, 75.0, 80.0])
        cov = np.eye(4)
        mean_before, cov_before = mean.copy(), cov.copy()
        U.project_to_box(mean, cov)
        np.testing.assert_array_equal(mean, mean_before)
        np.testing.assert_array_equal(cov, cov_before)


class TestReadingUncertainty(unittest.TestCase):
    def test_interval_bounds_symmetric_and_ordered(self):
        mean = np.array([1.0, 1.0, 75.0, 80.0])
        cov = np.diag([0.04, 0.09, 4.0, 25.0])
        lo, hi = U.interval_bounds(mean, cov)
        np.testing.assert_allclose(hi - mean, U.Z_90 * np.sqrt(np.diag(cov)))
        np.testing.assert_allclose(mean - lo, hi - mean)
        self.assertTrue(np.all(lo < hi))

    def test_empirical_coverage(self):
        truth = [1.0, 2.0, 3.0, 4.0]
        lo = [0.0, 2.5, 2.0, 1.0]
        hi = [2.0, 3.5, 4.0, 2.0]
        # 1.0 in [0,2] y, 2.0 in [2.5,3.5] n, 3.0 in [2,4] y, 4.0 in [1,2] n
        self.assertAlmostEqual(U.empirical_coverage(truth, lo, hi), 0.5)
        with self.assertRaises(ValueError):
            U.empirical_coverage([], [], [])

    def test_mahalanobis(self):
        self.assertAlmostEqual(U.mahalanobis_sq(np.zeros(4), np.eye(4)), 0.0)
        self.assertAlmostEqual(U.mahalanobis_sq([1.0, 0, 0, 0], np.eye(4) * 4.0), 0.25)

    def test_min_variance_reports_smallest_axis(self):
        cov = np.diag([4.0, 0.25, 1.0, 9.0])
        self.assertAlmostEqual(U.min_variance(cov), 0.25, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
