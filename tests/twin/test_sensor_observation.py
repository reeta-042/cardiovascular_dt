"""Gate 1 coverage for twin/sensor_observation.py (Layer 2).

The calibration itself (build README Stage 4) is checked here as well: the
variances must be finite, above the safety floor, in a plausible part of the
physiological box, and stable across calls. What these tests cannot do is
say the R/C/SV variances are clinically right -- those three are measured
against synthetic ground truth, the only theta truth in the repo. HR is
measured against real, measured heart rates.
"""

import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin.sensor_observation import (
    AXES,
    DEFAULT_FS,
    MIN_SIGMA_FRAC,
    N_FEATURES,
    ObservationError,
    _CACHE,
    calibrate,
    calibrated_variances,
    features_and_prior_to_theta,
    features_to_theta,
    observe,
    observation_covariance,
)
from twin.uncertainty import THETA_BOUNDS, is_psd, weak_signal_scale

TEST_NPZ = os.path.join(ROOT, "cardiotwin_population_data", "test.npz")
_SPANS = THETA_BOUNDS[:, 1] - THETA_BOUNDS[:, 0]


def _load_first_window():
    data = np.load(TEST_NPZ, mmap_mode="r")
    ecg = np.asarray(data["ecg"][0], dtype=np.float64)
    ppg = np.asarray(data["ppg"][0], dtype=np.float64)
    return ecg, ppg


class TestCalibration(unittest.TestCase):
    """Stage 4: fixed diagonal covariance from residual variance."""

    @classmethod
    def setUpClass(cls):
        cls.var = calibrate()

    def test_variances_are_finite_positive_and_above_floor(self):
        for axis, var in self.var.items():
            self.assertIn(axis, AXES)
            self.assertTrue(np.isfinite(var), axis)
            self.assertGreater(var, 0.0, axis)
            floor = (MIN_SIGMA_FRAC * _SPANS[AXES.index(axis)]) ** 2
            self.assertGreaterEqual(var, floor, axis)

    def test_variances_sit_in_a_plausible_part_of_the_box(self):
        """Not so small the filter would think the backbone is exact, not
        so large the observation carries no information at all."""
        sigmas = {a: np.sqrt(self.var[a]) for a in AXES}
        self.assertLess(sigmas["R"], 0.60 * _SPANS[0])
        self.assertGreater(sigmas["R"], 0.05 * _SPANS[0])
        self.assertLess(sigmas["C"], 0.60 * _SPANS[1])
        self.assertGreater(sigmas["C"], 0.05 * _SPANS[1])
        # HR is calibrated against MEASURED heart rates on the real split:
        # a few bpm of error, not tens.
        self.assertLess(sigmas["HR"], 15.0)
        self.assertGreater(sigmas["HR"], 1.0)

    def test_calibration_is_cached_and_stable(self):
        again = calibrate()
        for axis in AXES:
            self.assertEqual(again[axis], self.var[axis])
        from twin.sensor_observation import BACKBONE_WEIGHTS_PATH, _use_numpy_backend
        if _use_numpy_backend(BACKBONE_WEIGHTS_PATH):
            # The frozen reference comes from MindSpore. NumPy evaluates
            # float32 tanh and matrix products using different kernels.
            for axis in AXES:
                np.testing.assert_allclose(calibrated_variances()[axis], self.var[axis],
                                           rtol=2e-5, atol=0, err_msg=axis)
        else:
            self.assertEqual(calibrated_variances(), self.var)

    def test_runtime_variances_do_not_load_calibration_datasets(self):
        from twin.sensor_observation import _DEPLOYED_VARIANCES
        with patch("twin.sensor_observation.np.load",
                   side_effect=AssertionError("runtime attempted to load data")):
            runtime = calibrated_variances()
            self.assertEqual(runtime, _DEPLOYED_VARIANCES)
            runtime["HR"] = 0
            self.assertEqual(calibrated_variances(), _DEPLOYED_VARIANCES)
            self.assertGreater(calibrated_variances()["HR"], 0)

    def test_hr_variance_comes_from_the_real_split(self):
        """Documented split of sources: HR = real validation residuals,
        R/C/SV = synthetic residuals. Recompute HR independently."""
        data = np.load(os.path.join(ROOT, "cardiotwin_population_data",
                                    "val_features.npz"))
        theta = features_to_theta(np.asarray(data["features"],
                                             dtype=np.float64))
        hr_res = theta[:, 2] - np.asarray(data["hr"], dtype=np.float64)
        self.assertAlmostEqual(self.var["HR"], float(np.mean(hr_res ** 2)),
                               places=6)


class TestObservationCovariance(unittest.TestCase):
    """Pure covariance math -- no waveforms, no MindSpore forward."""

    @classmethod
    def setUpClass(cls):
        cls.var = calibrated_variances()

    def test_is_diagonal_psd_and_scales_with_quality(self):
        strong = observation_covariance(1.0, self.var)
        self.assertTrue(is_psd(strong))
        np.testing.assert_allclose(np.diag(strong),
                                   [self.var[a] for a in AXES])
        # weak signal widens SIGMA by 1 + K*(1-strength)
        weak = observation_covariance(0.0, self.var)
        for i, axis in enumerate(AXES):
            ratio = np.sqrt(weak[i, i] / strong[i, i])
            self.assertAlmostEqual(ratio, weak_signal_scale(0.0), places=9)
            self.assertGreater(weak[i, i], strong[i, i])
        self.assertTrue(is_psd(weak))
        # off-diagonals stay zero: the calibrated covariance is diagonal
        self.assertTrue(np.allclose(np.diag(np.diag(strong)), strong))

    def test_monotone_in_strength(self):
        prev = None
        for strength in (0.0, 0.2, 0.5, 0.8, 1.0):
            cov = observation_covariance(strength, self.var)
            diag = np.diag(cov)
            if prev is not None:
                self.assertTrue(np.all(diag <= prev + 1e-12))
            prev = diag

    def test_out_of_range_strength_is_clipped_not_crashed(self):
        for bad in (-3.0, 7.0):
            cov = observation_covariance(bad, self.var)
            self.assertTrue(is_psd(cov))
        np.testing.assert_allclose(observation_covariance(-3.0, self.var),
                                   observation_covariance(0.0, self.var))
        np.testing.assert_allclose(observation_covariance(7.0, self.var),
                                   observation_covariance(1.0, self.var))


class TestFeaturesToTheta(unittest.TestCase):
    def test_batch_matches_single_row(self):
        data = np.load(os.path.join(ROOT, "cardiotwin_population_data",
                                    "val_features.npz"))
        feats = np.asarray(data["features"][:8], dtype=np.float64)
        batch = features_to_theta(feats)
        self.assertEqual(batch.shape, (8, 4))
        for i in range(8):
            np.testing.assert_allclose(batch[i], features_to_theta(feats[i]),
                                       rtol=1e-6, atol=1e-6)

    def test_output_inside_the_physiological_box(self):
        data = np.load(os.path.join(ROOT, "cardiotwin_population_data",
                                    "val_features.npz"))
        feats = np.asarray(data["features"][:64], dtype=np.float64)
        theta = features_to_theta(feats)
        self.assertTrue(np.all(theta >= THETA_BOUNDS[:, 0]))
        self.assertTrue(np.all(theta <= THETA_BOUNDS[:, 1]))

    def test_rejects_bad_input(self):
        with self.assertRaises(ObservationError):
            features_to_theta(np.zeros(N_FEATURES - 1))
        with self.assertRaises(ObservationError):
            features_to_theta(np.zeros((3, N_FEATURES + 1)))
        bad = np.zeros(N_FEATURES)
        bad[4] = np.nan
        with self.assertRaises(ObservationError):
            features_to_theta(bad)


class TestObserve(unittest.TestCase):
    """End-to-end on a real stored window (Layer 2 as the cloud/edge will
    call it)."""

    @classmethod
    def setUpClass(cls):
        cls.ecg, cls.ppg = _load_first_window()
        cls.theta, cls.cov, cls.quality = observe(cls.ecg, cls.ppg,
                                                  DEFAULT_FS,
                                                  return_quality=True)

    def test_shapes_and_bounds(self):
        self.assertEqual(self.theta.shape, (4,))
        self.assertEqual(self.cov.shape, (4, 4))
        self.assertTrue(np.all(self.theta >= THETA_BOUNDS[:, 0]))
        self.assertTrue(np.all(self.theta <= THETA_BOUNDS[:, 1]))
        self.assertTrue(is_psd(self.cov))
        self.assertTrue(np.all(np.diag(self.cov) > 0))
        self.assertGreaterEqual(self.quality, 0.0)
        self.assertLessEqual(self.quality, 1.0)

    def test_covariance_is_calibration_scaled_by_window_quality(self):
        var = calibrated_variances()
        expected = observation_covariance(self.quality, var)
        np.testing.assert_allclose(self.cov, expected, rtol=1e-9)

    def test_default_return_is_a_two_tuple(self):
        out = observe(self.ecg, self.ppg, DEFAULT_FS)
        self.assertEqual(len(out), 2)
        np.testing.assert_allclose(out[0], self.theta)
        np.testing.assert_allclose(out[1], self.cov)

    def test_deterministic(self):
        theta2, cov2 = observe(self.ecg, self.ppg, DEFAULT_FS)
        np.testing.assert_allclose(theta2, self.theta)
        np.testing.assert_allclose(cov2, self.cov)

    def test_is_the_shared_layer2_layer5_path(self):
        """observe() must equal features_to_theta(extract(...)) -- the
        edge's snapshot path and the cloud's filter path cannot diverge."""
        from sensor.feature_extraction import extract_features_one
        feats = extract_features_one(self.ecg, self.ppg, DEFAULT_FS)
        np.testing.assert_allclose(features_to_theta(feats), self.theta,
                                   rtol=1e-6, atol=1e-6)

    def test_rejects_bad_windows(self):
        with self.assertRaises(ObservationError):
            observe(self.ecg[:-1], self.ppg)              # length mismatch
        with self.assertRaises(ObservationError):
            observe(self.ecg[:10], self.ppg[:10])         # too short
        with self.assertRaises(ObservationError):
            observe(self.ecg, self.ppg, 0.0)              # bad fs
        noisy = self.ecg.copy()
        noisy[3] = np.nan
        with self.assertRaises(ObservationError):
            observe(noisy, self.ppg)


class TestNumpyBackendAndParity(unittest.TestCase):
    """Slim pure-NumPy inference vs MindSpore MLP parity."""

    def tearDown(self):
        _CACHE.clear()

    def test_numpy_backend_runs_without_importing_mindspore(self):
        data = np.load(os.path.join(ROOT, "cardiotwin_population_data",
                                    "val_features.npz"))
        feats = np.asarray(data["features"][:16], dtype=np.float64)
        prior_mean = np.array([1.2, 1.5, 72.0, 68.0], dtype=np.float64)
        prior_cov = np.diag([0.2, 0.2, 10.0, 12.0])

        _CACHE.clear()
        with patch.dict(os.environ, {"CARDIOTWIN_INFERENCE_BACKEND": "numpy"}):
            with patch.dict(sys.modules, {"mindspore": None}):
                theta_np = features_to_theta(feats)
                theta_cs_np = features_and_prior_to_theta(
                    feats[0], prior_mean, prior_cov, 0.85)
        self.assertEqual(theta_np.shape, (16, 4))
        self.assertEqual(theta_cs_np.shape, (4,))
        self.assertTrue(np.all(theta_np >= THETA_BOUNDS[:, 0]))
        self.assertTrue(np.all(theta_np <= THETA_BOUNDS[:, 1]))
        self.assertTrue(np.all(theta_cs_np >= THETA_BOUNDS[:, 0]))
        self.assertTrue(np.all(theta_cs_np <= THETA_BOUNDS[:, 1]))

    def test_numpy_matches_mindspore_within_float32_tanh_tolerance(self):
        import importlib.util
        if importlib.util.find_spec("mindspore") is None:
            self.skipTest("mindspore not installed in this environment")

        data = np.load(os.path.join(ROOT, "cardiotwin_population_data",
                                    "val_features.npz"))
        feats = np.asarray(data["features"][:32], dtype=np.float64)
        prior_mean = np.array([1.2, 1.5, 72.0, 68.0], dtype=np.float64)
        prior_cov = np.diag([0.2, 0.2, 10.0, 12.0])

        with patch.dict(os.environ, {"CARDIOTWIN_INFERENCE_BACKEND": "mindspore"}):
            theta_ms = features_to_theta(feats)
            theta_cs_ms = features_and_prior_to_theta(
                feats[0], prior_mean, prior_cov, 0.85)

        with patch.dict(os.environ, {"CARDIOTWIN_INFERENCE_BACKEND": "numpy"}):
            theta_np = features_to_theta(feats)
            theta_cs_np = features_and_prior_to_theta(
                feats[0], prior_mean, prior_cov, 0.85)

        rel_diff = float(np.max(np.abs(theta_ms - theta_np) / _SPANS))
        rel_diff_cs = float(np.max(np.abs(theta_cs_ms - theta_cs_np) / _SPANS))
        self.assertLess(rel_diff, 1e-4)
        self.assertLess(rel_diff_cs, 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
