"""Dataset helpers for prior-aware training.

Only SYNTHETIC artifacts exist in this repository (synthetic_wave_features.npz
plus the real-MIMIC-BP features for the sensor-only model). There is no
paired EHR + ECG/PPG cohort, so clinical prior-aware retraining is blocked
by missing data; these helpers make the synthetic experiment reproducible
without pretending it is clinical validation.
"""

from __future__ import annotations

import numpy as np

from physiology.numerical_windkessel import (
    C_RANGE,
    HR_RANGE,
    R_RANGE,
    SV_RANGE,
    simulate,
)

THETA_LO = np.array([R_RANGE[0], C_RANGE[0], HR_RANGE[0], SV_RANGE[0]])
THETA_HI = np.array([R_RANGE[1], C_RANGE[1], HR_RANGE[1], SV_RANGE[1]])
THETA_SPAN = THETA_HI - THETA_LO


def theta_to_unit(theta: np.ndarray) -> np.ndarray:
    return (np.asarray(theta, dtype=np.float64) - THETA_LO) / THETA_SPAN


def unit_to_theta(unit: np.ndarray) -> np.ndarray:
    return np.asarray(unit, dtype=np.float64) * THETA_SPAN + THETA_LO


def load_synthetic_theta(path: str = "./synthetic_wave_features.npz"):
    data = np.load(path)
    features = np.asarray(data["features"], dtype=np.float32)
    theta_true = np.asarray(data["theta_true"], dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 12:
        raise ValueError(f"expected (n, 12) features, got {features.shape}")
    if theta_true.shape != (features.shape[0], 4):
        raise ValueError(f"expected (n, 4) theta, got {theta_true.shape}")
    return features, theta_true


def truth_bridge_variables(theta_true: np.ndarray) -> np.ndarray:
    return np.stack([simulate(*row) for row in theta_true]).astype(np.float32)


def make_synthetic_prior(theta_true: np.ndarray, rng: np.random.RandomState,
                         quality_lo: float = 0.25,
                         quality_hi: float = 0.95,
                         sigma_frac: float = 0.20):
    """Oracle-plus-noise prior used ONLY for the synthetic experiment.

    An EHR prior in this repo has no real paired data to come from, so this
    simulates one: quality is drawn uniformly, the mean is the true theta
    perturbed by sigma = span * sigma_frac * (1.2 - quality), and the prior
    std shrinks as quality rises. This is a controlled test of the
    architecture, not a model of any real EHR.
    """
    n = theta_true.shape[0]
    quality = rng.uniform(quality_lo, quality_hi, n)
    width = sigma_frac * (1.2 - quality)
    sigma = THETA_SPAN[None, :] * width[:, None]
    mean = theta_true + rng.normal(size=theta_true.shape) * sigma
    mean = np.clip(mean, THETA_LO, THETA_HI)
    return mean.astype(np.float32), sigma.astype(np.float32), quality.astype(np.float32)


def prior_input_vector(features_norm: np.ndarray, prior_mean: np.ndarray,
                       prior_sigma: np.ndarray,
                       quality: np.ndarray) -> np.ndarray:
    """Assemble the 21-dim prior-aware input (see training.models)."""
    mean_unit = theta_to_unit(prior_mean).astype(np.float32)
    sigma_unit = (prior_sigma / THETA_SPAN[None, :]).astype(np.float32)
    q = np.asarray(quality, dtype=np.float32).reshape(-1, 1)
    return np.concatenate([features_norm, mean_unit, sigma_unit, q], axis=1)
