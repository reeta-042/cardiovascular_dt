"""Tests for feature extraction (extract_features.py) on synthetic signals."""

import unittest

import numpy as np

from sensor.feature_extraction import (
    PTT_SNR_HALF_SATURATION,
    bounded_ptt_quality,
    detect_r_peaks,
    estimate_ptt,
    extract_features_one,
    extract_features_with_quality,
)
from sensor.synthetic import build_synthetic_ecg_ppg


class TestFeatureExtraction(unittest.TestCase):

    def test_determinism(self):
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.0, 1.2, 72.0, 80.0, seed=5)
        a = extract_features_one(ecg, ppg)
        b = extract_features_one(ecg, ppg)
        np.testing.assert_array_equal(a, b)

    def test_hr_feature_matches_true_hr(self):
        rng = np.random.RandomState(0)
        for HR in (60.0, 78.0, 105.0):
            ecg, ppg, _ = build_synthetic_ecg_ppg(1.2, 1.1, HR, 75.0, seed=int(HR))
            feat = extract_features_one(ecg, ppg)
            self.assertAlmostEqual(feat[0], 60.0 / (60.0 / HR), delta=2.5,
                                   msg=f"ECG-derived HR mismatch for true HR {HR}")

    def test_feature_vector_length(self):
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.1, 1.0, 72.0, 80.0, seed=3)
        feat = extract_features_one(ecg, ppg)
        self.assertEqual(feat.shape, (12,))

    def test_r_peak_detection_counts(self):
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.3, 0.9, 100.0, 70.0, seed=11)
        peaks = detect_r_peaks(ecg)
        # 30s at 100 bpm -> ~50 beats expected
        self.assertGreater(len(peaks), 40)

    def test_ptt_direction_matches_physiology(self):
        """PTT must increase with C (stiff/low C -> short PTT, compliant/high C -> long)."""
        ptts = []
        for C in (0.4, 1.0, 1.8):
            ecg, ppg, _ = build_synthetic_ecg_ppg(1.2, C, 78.0, 80.0, seed=int(C * 10))
            feat = extract_features_one(ecg, ppg)
            self.assertGreater(feat[2], 0.0)
            ptts.append(feat[2] / 1000.0)
        self.assertTrue(ptts[0] < ptts[1] < ptts[2],
                        msg=f"PTT should increase with C, got {ptts}")

    def test_ppt_strength_positive(self):
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.2, 1.0, 72.0, 80.0, seed=2)
        feat = extract_features_one(ecg, ppg)
        self.assertGreater(feat[3], 0.0)


class TestWindowQuality(unittest.TestCase):
    """The serving quality must be bounded and must not silently trust a
    window that fell back to a default."""

    def test_bounded_quality_is_monotone_and_in_range(self):
        strengths = [0.0, 0.5, 1.0, 5.0, 50.0, 1e4]
        qs = [bounded_ptt_quality(s) for s in strengths]
        self.assertEqual(qs[0], 0.0)
        for q in qs:
            self.assertGreaterEqual(q, 0.0)
            self.assertLessEqual(q, 1.0)
        self.assertEqual(qs, sorted(qs))
        self.assertAlmostEqual(
            bounded_ptt_quality(PTT_SNR_HALF_SATURATION), 0.5, places=6)

    def test_coverage_scales_quality(self):
        full = bounded_ptt_quality(10.0, 1.0)
        half = bounded_ptt_quality(10.0, 0.5)
        self.assertAlmostEqual(half, 0.5 * full, places=6)

    def test_features_are_unchanged_and_quality_is_bounded(self):
        ecg, ppg, _ = build_synthetic_ecg_ppg(1.2, 1.0, 72.0, 80.0, seed=7)
        feats, info = extract_features_with_quality(ecg, ppg)
        np.testing.assert_array_equal(feats, extract_features_one(ecg, ppg))
        self.assertEqual(feats.shape, (12,))
        for key in ("hr_fallback", "ptt_fallback", "rhythm_irregular"):
            self.assertIsInstance(info[key], bool)
        self.assertGreaterEqual(info["quality"], 0.0)
        self.assertLessEqual(info["quality"], 1.0)
        self.assertFalse(info["hr_fallback"])
        self.assertFalse(info["ptt_fallback"])

    def test_flat_window_falls_back_and_reports_zero_quality(self):
        zeros = np.zeros(30 * 125, dtype=np.float64)
        feats, info = extract_features_with_quality(zeros, zeros)
        self.assertTrue(info["hr_fallback"])
        self.assertTrue(info["ptt_fallback"])
        self.assertEqual(info["quality"], 0.0)
        self.assertEqual(feats.shape, (12,))


if __name__ == "__main__":
    unittest.main(verbosity=2)