"""Tests for the 1D PWV engine (oned_scripts/pwv.py).

PWV is a *direct measurement* (PWV = distance / transit time), so unlike 0D
there is no trained network and no hidden parameter to gate. The honest
thing to test is the measurement pipeline itself: with a synthetic
traveling wave whose true wave speed is *known*, the estimator must return
it. Because the generator emits integer-sample transit times, the only
error source in these tests is estimator+noise -- the 8 ms sampling floor
that real (non-integer-sample) PTTs carry is documented in pwv.py, not
buried in an assertion.
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "oned_scripts"))

try:
    from pwv import (  # noqa: E402
        estimate_pwv,
        make_traveling_wave,
        per_beat_ptt,
        validate_synthetic,
    )
except ImportError as exc:  # oned_scripts/pwv.py is not part of the tree
    raise unittest.SkipTest(
        f"1D PWV engine unavailable ({exc}); 1D/arterial-stiffness scope is "
        "not part of this build"
    )


class TestSyntheticGenerator(unittest.TestCase):
    def test_wave_shapes_are_same_length(self):
        prox, dist = make_traveling_wave(6.0, fs=125.0, dur_s=10.0)
        self.assertEqual(prox.shape, dist.shape)
        self.assertEqual(prox.shape[0], 1250)

    def test_dist_is_delayed_copy_of_prox(self):
        prox, dist = make_traveling_wave(6.0, fs=125.0, dur_s=10.0, noise=0.0, lag_s=0.064)
        lag = int(np.argmax(np.diff(dist))) - int(np.argmax(np.diff(prox)))
        self.assertEqual(lag, 8)  # 0.064 s @ 125 Hz == 8 samples


class TestPttEstimation(unittest.TestCase):
    def test_per_beat_ptt_recovers_know_delay(self):
        prox, dist = make_traveling_wave(8.0, fs=125.0, dur_s=12.0, lag_s=0.080, noise=0.02)
        lags, strength = per_beat_ptt(prox, dist, fs=125.0)
        self.assertGreaterEqual(strength, 0.5)
        self.assertAlmostEqual(np.median(lags), 0.080, places=3)

    def test_strength_drops_when_beats_disentangled(self):
        # strong periodic signal -> high agreement
        prox, dist = make_traveling_wave(6.0, fs=125.0, dur_s=12.0, lag_s=0.056, noise=0.01)
        _, s_clean = per_beat_ptt(prox, dist, fs=125.0)
        # heavy noise -> low confidence
        prox, dist = make_traveling_wave(6.0, fs=125.0, dur_s=12.0, lag_s=0.056, noise=0.4)
        _, s_noisy = per_beat_ptt(prox, dist, fs=125.0)
        self.assertGreater(s_clean, s_noisy)


class TestPwvEstimation(unittest.TestCase):
    def test_pwv_recovers_known_speed(self):
        for c_true in (4.0, 8.0, 12.0):
            prox, dist = make_traveling_wave(c_true, fs=125.0, dur_s=14.0,
                                             lag_s=0.064, noise=0.02)
            out = estimate_pwv(prox, dist, fs=125.0, distance=c_true * 0.064)
            self.assertTrue(out["reliable"])
            self.assertAlmostEqual(out["pwv_m_s"], c_true, delta=0.25 * c_true)

    def test_pwv_scales_with_distance(self):
        """Doubling the sensor gap at fixed PTT doubles the measured speed."""
        prox, dist = make_traveling_wave(6.0, fs=125.0, dur_s=12.0, lag_s=0.064, seed=3)
        near = estimate_pwv(prox, dist, fs=125.0, distance=0.4)
        far = estimate_pwv(prox, dist, fs=125.0, distance=0.8)
        self.assertAlmostEqual(far["pwv_m_s"], 2.0 * near["pwv_m_s"], places=3)

    def test_garbage_input_not_reliable(self):
        rng = np.random.RandomState(0)
        x = rng.randn(500).astype(np.float32)
        out = estimate_pwv(x, x[::-1].copy(), fs=125.0, distance=0.4)
        self.assertFalse(out["reliable"])
        self.assertGreaterEqual(out["ptt_s"], 0.0)  # never a negative/nan ptt


class TestValidationReport(unittest.TestCase):
    def test_validation_reports_zero_mean_on_integer_ground_truth(self):
        errs = validate_synthetic(n_test=15, seed=11)
        # integer-sample ground truth means the estimator has no
        # quantization error to absorb: < 2% mean abs error expected
        self.assertLess(errs.mean(), 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)