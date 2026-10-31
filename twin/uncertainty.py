"""
twin/uncertainty.py -- shared covariance & uncertainty helpers.

SINGLE source of truth for the covariance math used by BOTH
twin/sensor_observation.py and twin/state_filter.py (build README, Stage 4:
"shared covariance helpers ... do not duplicate math"). Anything that needs
to build, widen, project, or measure a covariance comes here.

Numpy-only, deterministic, side-effect free. No MindSpore, no I/O.
"""

from __future__ import annotations

import numpy as np

# Physiological box for theta = [R, C, HR, SV], taken from the single source
# of truth in zerod_scripts/zerod_model.py (never re-typed here).
from physiology.numerical_windkessel import HR_RANGE, R_RANGE, SV_RANGE, C_RANGE

THETA_BOUNDS = np.array(
    [R_RANGE, C_RANGE, HR_RANGE, SV_RANGE], dtype=np.float64
)  # shape (4, 2): row i = (lo_i, hi_i)

# Numerical floor on covariance eigenvalues / variances. Far below any
# physiologically meaningful variance -- this only exists so a float64
# round-off cannot make a covariance non-positive-definite and blow up the
# UKF's Cholesky factorization.
PSD_FLOOR = 1e-9
VAR_FLOOR = 1e-12

# 90% two-sided normal quantile (z = Phi^-1(0.95)). Used for the uncertainty
# intervals reported by analysis_layer.py and asserted by gate 3b.
Z_90 = 1.6448536269514722

# PLACEHOLDER: how strongly a weak sensor signal widens its observation
# covariance. Not clinically derived -- needs validation against real
# outcome data. Kept here (not in sensor_observation.py) so the cloud and
# the edge widen identically.
WEAK_SIGNAL_K = 2.0


# ---------------------------------------------------------------------------
# construction / conditioning
# ---------------------------------------------------------------------------
def symmetrize(cov):
    """Return the symmetric part of a covariance (kills float64 round-off)."""
    c = np.asarray(cov, dtype=np.float64)
    return 0.5 * (c + c.T)


def is_psd(cov, tol=1e-9):
    """True if `cov` is symmetric-positive-semidefinite within tolerance."""
    c = symmetrize(cov)
    if not np.allclose(c, np.asarray(cov, dtype=np.float64), atol=1e-9):
        return False
    return bool(np.min(np.linalg.eigvalsh(c)) >= -tol)


def ensure_psd(cov, floor=PSD_FLOOR):
    """Symmetrize and clip eigenvalues so the result is PSD with a floor.

    Guarantees a Cholesky factorization will succeed for any `floor > 0`.
    """
    c = symmetrize(cov)
    eigvals, eigvecs = np.linalg.eigh(c)
    eigvals = np.clip(eigvals, floor, None)
    return (eigvecs * eigvals) @ eigvecs.T


def diag_from_sigmas(sigmas, floor=VAR_FLOOR):
    """Diagonal covariance from per-parameter standard deviations.

    Diagonal is the cheapest valid choice for an observation covariance and
    is what gate 3 / Stage 4 ask for. Variances are floored so no axis is
    ever exactly zero (a zero variance would make the filter trust that axis
    absolutely and can produce a singular joint covariance).
    """
    s = np.asarray(sigmas, dtype=np.float64).ravel()
    if np.any(s < 0) or not np.all(np.isfinite(s)):
        raise ValueError(f"sigmas must be finite and non-negative, got {s}")
    return np.diag(np.maximum(s, 0.0) ** 2 + floor)


def widen(cov, factor):
    """Scale a covariance by `factor` (factor > 1 = less confident)."""
    if factor < 0 or not np.isfinite(factor):
        raise ValueError(f"factor must be finite and non-negative, got {factor}")
    return ensure_psd(np.asarray(cov, dtype=np.float64) * float(factor))


def weak_signal_scale(strength, k=WEAK_SIGNAL_K):
    """Observation-sigma scale for a PTT/signal strength in [0, 1].

    strength = 1.0 (strong, clean upstroke) -> 1.0 (no widening)
    strength = 0.0 (nothing found)          -> 1 + k (max widening)

    PLACEHOLDER: k is not clinically derived; it only encodes "a signal we
    could not measure should not be trusted as much".
    """
    s = float(np.clip(strength, 0.0, 1.0))
    return 1.0 + float(k) * (1.0 - s)


# ---------------------------------------------------------------------------
# the physiological box
# ---------------------------------------------------------------------------
def clip_to_box(mean, bounds=THETA_BOUNDS):
    """Clip a theta mean into the physiological box."""
    m = np.asarray(mean, dtype=np.float64).ravel()
    lo, hi = bounds[:, 0], bounds[:, 1]
    return np.clip(m, lo, hi)


def project_to_box(mean, cov, bounds=THETA_BOUNDS, floor=PSD_FLOOR):
    """Project (mean, cov) back into the physiological box after an update.

    Two things happen:
      1. the mean is clipped into [lo, hi] per axis;
      2. each variance is capped by the squared distance to the FARTHEST
         bound of the (clipped) mean, so a mean pinned to a wall cannot keep
         a huge variance that would put most of its mass outside the box.

    Returns a new (mean, cov); inputs are never mutated.
    """
    m = clip_to_box(mean, bounds)
    c = ensure_psd(cov, floor=floor)
    lo, hi = bounds[:, 0], bounds[:, 1]
    dist = np.maximum(m - lo, hi - m)
    cap = np.maximum(dist, np.sqrt(floor)) ** 2
    d = np.diag(c).copy()
    if np.all(np.isfinite(cap)):
        d = np.minimum(d, cap)
    return m, np.diag(d) + (c - np.diag(np.diag(c)))


# ---------------------------------------------------------------------------
# reading a covariance
# ---------------------------------------------------------------------------
def interval_bounds(mean, cov, z=Z_90):
    """Two-sided interval (lo, hi) for each axis of `mean` at level `z`.

    z = Z_90 gives a ~90% interval for a Gaussian marginal.
    """
    m = np.asarray(mean, dtype=np.float64).ravel()
    sd = np.sqrt(np.maximum(np.diag(ensure_psd(cov)), 0.0))
    return m - z * sd, m + z * sd


def empirical_coverage(truth, lo, hi):
    """Fraction of `truth` entries lying inside [lo, hi] (gate 3b)."""
    t = np.asarray(truth, dtype=np.float64).ravel()
    l = np.asarray(lo, dtype=np.float64).ravel()
    h = np.asarray(hi, dtype=np.float64).ravel()
    if t.shape != l.shape or t.shape != h.shape:
        raise ValueError("truth/lo/hi must have the same shape")
    if t.size == 0:
        raise ValueError("empty input")
    return float(np.mean((t >= l) & (t <= h)))


def mahalanobis_sq(resid, cov):
    """Squared Mahalanobis distance of `resid` under `cov` (pinv fallback)."""
    r = np.asarray(resid, dtype=np.float64).ravel()
    c = ensure_psd(cov)
    try:
        sol = np.linalg.solve(c, r)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(c) @ r
    return float(r @ sol)


def diag_variances(cov):
    """Diagonal variances of a covariance, PSD-conditioned first."""
    return np.diag(ensure_psd(cov)).copy()


def min_variance(cov):
    """Smallest axis variance -- gate 3c asserts this stays above a floor."""
    return float(np.min(diag_variances(cov)))
