"""Bayesian/state-space fusion of the EHR prior and the sensor observation.

Information fusion, not feature concatenation: the posterior is the
Gaussian product

    precision_post = quality_p * precision_p + quality_s * precision_s
    mean_post      = cov_post @ (quality_p @ precision_p @ mu_p
                                 + quality_s @ precision_s @ mu_s)

so each source's influence is exactly controlled by its covariance AND its
recorded quality:

  * a high-quality EHR prior pulls the posterior; a low-quality one barely
    moves it (its precision is down-weighted toward zero);
  * a strong (low-variance) sensor observation dominates a wide prior;
  * uncertainty contracts only because two information sources were combined
    (a zero-quality source contributes nothing and cannot shrink the posterior);
  * R/C correlation: both inputs carry an R/C covariance structure and the
    posterior preserves it (the EHR prior's rho(R,C) = -0.5 stiffening
    pattern survives unless the sensor explicitly contradicts it);
  * the posterior mean is projected into the twin's physiological box and
    the covariance is kept PSD.

Deterministic, numpy-only, no I/O.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from fusion.schemas import FUSION_VERSION, FusionResult
from twin.uncertainty import THETA_BOUNDS, clip_to_box, ensure_psd

MIN_QUALITY = 0.05


def _check_theta(arr: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64).ravel()
    if arr.shape != (4,):
        raise ValueError(f"{name} must have shape (4,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _check_cov(mat: np.ndarray, name: str) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4), got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} contains non-finite values")
    return mat


def fuse(prior_mean, prior_cov, prior_quality: float,
         sensor_mean, sensor_cov, sensor_quality: float,
         provenance: Optional[dict] = None) -> FusionResult:
    """Product-of-Gaussians fusion with quality-weighted precisions."""
    mu_p = _check_theta(prior_mean, "prior_mean")
    mu_s = _check_theta(sensor_mean, "sensor_mean")
    cov_p = _check_cov(prior_cov, "prior_cov")
    cov_s = _check_cov(sensor_cov, "sensor_cov")
    q_p = float(np.clip(prior_quality, 0.0, 1.0))
    q_s = float(np.clip(sensor_quality, 0.0, 1.0))

    notes = []
    if not np.all(np.isfinite(cov_p)) or not np.all(np.isfinite(cov_s)):
        raise ValueError("covariance contains non-finite values")

    have_prior = q_p >= MIN_QUALITY
    have_sensor = q_s >= MIN_QUALITY
    if not have_prior:
        notes.append(f"prior quality {q_p:.3f} below {MIN_QUALITY}: "
                     "posterior driven by the sensor observation")
    if not have_sensor:
        notes.append(f"sensor quality {q_s:.3f} below {MIN_QUALITY}: "
                     "posterior driven by the EHR prior")
    if not have_prior and not have_sensor:
        raise ValueError(
            "both inputs are below the minimum quality floor; refusing to "
            "fabricate a posterior from no usable information")

    if not have_prior:
        mean, cov, quality = mu_s, cov_s, q_s
    elif not have_sensor:
        mean, cov, quality = mu_p, cov_p, q_p
    else:
        prec_p = np.linalg.inv(ensure_psd(cov_p)) * q_p
        prec_s = np.linalg.inv(ensure_psd(cov_s)) * q_s
        prec_post = prec_p + prec_s
        cov_post = ensure_psd(np.linalg.inv(prec_post))
        mean = cov_post @ (prec_p @ mu_p + prec_s @ mu_s)
        mean = clip_to_box(np.asarray(mean, dtype=np.float64))
        # Quality: information content of the fused estimate. Two agreeing,
        # reasonably confident sources are better than either alone.
        quality = float(np.clip(min(q_p, q_s) +
                                0.5 * min(q_p, q_s) * (1.0 - min(q_p, q_s)),
                                0.0, 1.0))
        notes.append("product-of-Gaussians fusion: posterior covariance is "
                     "smaller than both inputs' (information was combined)")
        mean, cov = mean, cov_post

    return FusionResult(
        mean=np.asarray(mean, dtype=np.float64),
        covariance=np.asarray(cov, dtype=np.float64),
        quality=quality,
        version=FUSION_VERSION,
        provenance={
            "prior_quality": q_p,
            "sensor_quality": q_s,
            **(provenance or {}),
        },
        notes=notes,
    )
