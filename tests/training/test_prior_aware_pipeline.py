"""Gate 6 tests: leakage-safe splits and prior-aware input contract."""

from __future__ import annotations

import unittest

import numpy as np

from training.datasets import (
    THETA_SPAN,
    make_synthetic_prior,
    prior_input_vector,
    theta_to_unit,
    unit_to_theta,
)
from training.models import PRIOR_IN_DIM, PriorAwareFeatureBackbone
from training.splits import grouped_split, index_split


class SplitTests(unittest.TestCase):
    def test_grouped_split_never_shares_patients(self):
        ids = np.repeat([f"p{i}" for i in range(40)], 5)
        tr, va, te = grouped_split(ids, seed=3)
        sets = [set(ids[tr]), set(ids[va]), set(ids[te])]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(len(sets[0] | sets[1] | sets[2]), 40)
        self.assertGreater(len(sets[0]), len(sets[1]))

    def test_grouped_split_is_deterministic(self):
        ids = np.repeat(np.arange(20), 4)
        a = grouped_split(ids, seed=7)
        b = grouped_split(ids, seed=7)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_index_split_partitions_and_is_deterministic(self):
        a = index_split(200, seed=1)
        b = index_split(200, seed=1)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        all_idx = np.concatenate(a)
        np.testing.assert_array_equal(np.sort(all_idx), np.arange(200))


class DatasetTests(unittest.TestCase):
    def test_theta_unit_round_trip(self):
        theta = np.array([[1.2, 1.0, 75.0, 80.0]])
        np.testing.assert_allclose(unit_to_theta(theta_to_unit(theta)), theta)

    def test_synthetic_prior_is_quality_scaled_and_in_box(self):
        rng = np.random.RandomState(0)
        theta = np.array([[1.2, 1.0, 80.0, 90.0]] * 50)
        mean, sigma, quality = make_synthetic_prior(theta, rng)
        self.assertTrue(np.all(quality >= 0.0) and np.all(quality <= 0.95))
        self.assertTrue(np.all(sigma >= 0.0))
        self.assertTrue(np.all(np.isfinite(mean)))
        unit = theta_to_unit(mean)
        self.assertTrue(np.all(unit >= -1e-6) and np.all(unit <= 1 + 1e-6))

    def test_prior_input_matches_model_dimension(self):
        rng = np.random.RandomState(2)
        n = 8
        feats = rng.normal(size=(n, 12)).astype(np.float32)
        theta = np.tile(np.array([[1.2, 1.0, 75.0, 80.0]], dtype=np.float32),
                        (n, 1))
        mean, sigma, quality = make_synthetic_prior(theta, rng)
        x = prior_input_vector(feats, mean, sigma, quality)
        self.assertEqual(x.shape, (n, PRIOR_IN_DIM))
        self.assertEqual(PRIOR_IN_DIM, 21)
        net = PriorAwareFeatureBackbone()
        out = net(__import__("mindspore").Tensor(x))
        self.assertEqual(tuple(out.shape), (n, 4))

    def test_normalized_sigma_uses_theta_span(self):
        rng = np.random.RandomState(3)
        theta = np.array([[1.2, 1.0, 75.0, 80.0]])
        mean, sigma, quality = make_synthetic_prior(
            np.repeat(theta, 4, axis=0), rng, sigma_frac=0.1)
        feats = np.zeros((4, 12), dtype=np.float32)
        x = prior_input_vector(feats, mean, sigma, quality)
        np.testing.assert_allclose(x[:, 16:20], (sigma / THETA_SPAN).astype(
            np.float32), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
