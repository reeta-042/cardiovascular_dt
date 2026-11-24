"""Split-conformal calibration helpers."""

import unittest

import numpy as np

from training.calibration import (
    calibration_report,
    conformal_quantile,
    interval_coverage,
)


class TestConformalCalibration(unittest.TestCase):

    def test_quantile_matches_finite_sample_definition(self):
        residuals = np.arange(1, 11, dtype=float)   # 10 residuals
        # level .8 -> ceil(11*.8)=9 -> 9th smallest = 9
        self.assertEqual(conformal_quantile(residuals, 0.80), 9.0)
        self.assertEqual(conformal_quantile(-residuals, 0.80), 9.0)

    def test_quantile_rejects_bad_levels_and_empty_input(self):
        with self.assertRaises(ValueError):
            conformal_quantile([], 0.9)
        with self.assertRaises(ValueError):
            conformal_quantile([1.0], 0.0)
        with self.assertRaises(ValueError):
            conformal_quantile([1.0], 1.0)

    def test_coverage_is_the_fraction_inside_the_band(self):
        y_true = np.array([0.0, 5.0, 20.0])
        y_pred = np.zeros(3)
        self.assertAlmostEqual(interval_coverage(y_true, y_pred, 5.0), 2 / 3)

    def test_calibration_report_is_ordered_and_bounded(self):
        cal_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        cal_pred = np.zeros(5)
        test_true = np.array([1.0, 2.0, 3.0])
        test_pred = np.zeros(3)
        report = calibration_report(test_true, test_pred, cal_true, cal_pred)
        levels = list(report)
        widths = [report[level]["half_width_mmhg"] for level in levels]
        self.assertEqual(widths, sorted(widths))
        for level in levels:
            self.assertGreaterEqual(report[level]["coverage"], 0.0)
            self.assertLessEqual(report[level]["coverage"], 1.0)
            self.assertEqual(report[level]["target_coverage"],
                             float(level))


if __name__ == "__main__":
    unittest.main()
