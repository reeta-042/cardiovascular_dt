"""Split-conformal calibration helpers for BP predictions.

The twin reports uncertainty, so the uncertainty itself must be checked. These
helpers fit an interval half-width on a calibration split (validation) and
measure its empirical coverage on a held-out test split. They make no
distributional assumption and are deterministic.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np


def conformal_quantile(residuals: Iterable[float], level: float = 0.9) -> float:
    """Split-conformal half-width for the requested coverage level.

    Uses the finite-sample correction q = ceil((n+1)*level)/n. With too few
    calibration points the maximum residual is returned.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    arr = np.abs(np.asarray(list(residuals), dtype=np.float64)).ravel()
    if arr.size == 0:
        raise ValueError("at least one calibration residual is required")
    n = arr.size
    k = int(np.ceil((n + 1) * level))
    k = min(max(k, 1), n)
    return float(np.sort(arr)[k - 1])


def interval_coverage(y_true: Iterable[float], y_pred: Iterable[float],
                      half_width: float) -> float:
    """Fraction of test points inside y_pred +/- half_width."""
    true = np.asarray(list(y_true), dtype=np.float64).ravel()
    pred = np.asarray(list(y_pred), dtype=np.float64).ravel()
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size == 0:
        raise ValueError("at least one test point is required")
    return float(np.mean(np.abs(true - pred) <= float(half_width)))


def calibration_report(y_true: Iterable[float], y_pred: Iterable[float],
                       cal_true: Iterable[float], cal_pred: Iterable[float],
                       levels: Tuple[float, ...] = (0.50, 0.80, 0.90)
                       ) -> Dict[str, Dict[str, float]]:
    """Fit half-widths on calibration data, report test coverage per level."""
    cal_residuals = (np.asarray(list(cal_true), dtype=np.float64) -
                     np.asarray(list(cal_pred), dtype=np.float64))
    out: Dict[str, Dict[str, float]] = {}
    for level in levels:
        half_width = conformal_quantile(cal_residuals, level)
        out[f"{level:.2f}"] = {
            "half_width_mmhg": half_width,
            "coverage": interval_coverage(y_true, y_pred, half_width),
            "target_coverage": float(level),
        }
    return out
