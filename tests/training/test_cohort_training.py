"""Pure-function checks for the cohort prior-aware evaluation."""

import unittest

import numpy as np

from training.train_prior_aware_cohort import (
    _bootstrap_ci,
    _bp_metrics,
    _sensor_covariance,
)


class TestCohortTrainingMath(unittest.TestCase):

    def test_bp_metrics_are_zero_for_a_perfect_prediction(self):
        theta = np.array([[1.0, 1.0, 70.0, 80.0]])
        from physiology.numerical_windkessel import simulate
        x_bar = np.asarray(simulate(*theta[0]), dtype=np.float64).reshape(1, 4)
        metrics = _bp_metrics(theta, x_bar)
        for key in ("sbp_rmse", "dbp_rmse", "map_rmse", "pp_rmse",
                    "mean_rmse"):
            self.assertAlmostEqual(metrics[key], 0.0, places=6)

    def test_bootstrap_ci_brackets_the_point_estimate(self):
        values = np.linspace(-5.0, 5.0, 100)
        lo, hi = _bootstrap_ci(values, n_boot=200, seed=0)
        point = float(np.sqrt(np.mean(values ** 2)))
        self.assertLessEqual(lo, point)
        self.assertGreaterEqual(hi, point)

    def test_sensor_covariance_has_a_span_floor(self):
        theta = np.array([[1.0, 1.0, 70.0, 80.0],
                          [1.2, 1.2, 80.0, 90.0]])
        cov = _sensor_covariance(theta.copy(), theta)
        self.assertEqual(cov.shape, (4, 4))
        self.assertTrue(np.all(np.diag(cov) > 0.0))
        self.assertTrue(np.allclose(cov, np.diag(np.diag(cov))))


if __name__ == "__main__":
    unittest.main()
