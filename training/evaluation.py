"""Shared evaluation metrics for training and gates."""

from __future__ import annotations

from typing import Dict

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=np.float64) -
                                np.asarray(y_pred, dtype=np.float64))))


def per_column_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    names = ["SBP", "DBP", "MAP", "PP"]
    return {n: rmse(y_true[:, i], y_pred[:, i]) for i, n in enumerate(names)}


def coverage(y_true: np.ndarray, mean: np.ndarray,
             sigma: np.ndarray, z: float = 1.96) -> float:
    """Fraction of truths inside mean +/- z*sigma (marginal, per element)."""
    y = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(mean, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    return float(np.mean(np.abs(y - m) <= z * s))
