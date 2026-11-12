"""Leakage-safe split helpers.

Patient-level grouping is mandatory: segments from one patient must not
appear on both sides of a split (build plan Gate 6). For the synthetic
dataset there are no patient ids, so a deterministic index split is used
and labelled as such.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def grouped_split(patient_ids, train_frac: float = 0.70,
                  val_frac: float = 0.15,
                  seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split ROW indices with no patient crossing splits."""
    ids = np.asarray(patient_ids)
    if ids.ndim != 1:
        raise ValueError("patient_ids must be 1-D")
    unique = np.array(sorted(set(ids.tolist())))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train_ids = set(unique[:n_train].tolist())
    val_ids = set(unique[n_train:n_train + n_val].tolist())
    train = np.where(np.isin(ids, list(train_ids)))[0]
    val = np.where(np.isin(ids, list(val_ids)))[0]
    test = np.where(~np.isin(ids, list(train_ids | val_ids)))[0]
    return train, val, test


def temporal_split(timestamps, train_frac: float = 0.70,
                   val_frac: float = 0.15
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-forward split for repeated visits: past -> future.

    Rows are ordered by `timestamps` and cut so that all rows sharing a
    timestamp stay on the same side. A patient MAY appear in both train and
    test: that is intentional for forecasting later visits, but evaluation
    must still aggregate per patient. For a diagnostic model (not a
    forecast), use `grouped_split` instead.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.ndim != 1 or ts.size == 0:
        raise ValueError("timestamps must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(ts)):
        raise ValueError("timestamps must be finite")
    if not 0.0 < train_frac < 1.0 or not 0.0 <= val_frac < 1.0:
        raise ValueError("train_frac must be in (0,1) and val_frac in [0,1)")
    if train_frac + val_frac >= 1.0:
        raise ValueError("train_frac + val_frac must be < 1")

    order = np.argsort(ts, kind="stable")
    n = order.size
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))

    def _extend(pos: int) -> int:
        # Move forward while the next row has the same timestamp as the last
        # row already assigned; never split a tie across sides.
        while pos < n and ts[order[pos]] == ts[order[pos - 1]]:
            pos += 1
        return pos

    cut1 = _extend(max(n_train, 1))
    cut2 = _extend(max(cut1 + n_val, cut1))
    train = np.sort(order[:cut1])
    val = np.sort(order[cut1:cut2])
    test = np.sort(order[cut2:])
    return train, val, test


def index_split(n: int, train_frac: float = 0.70, val_frac: float = 0.15,
                seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic index split for datasets without patient ids.

    The synthetic dataset has no patient identity, so this cannot provide a
    patient-level guarantee; callers must label results synthetic-only.
    """
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    return (np.sort(idx[:n_train]), np.sort(idx[n_train:n_train + n_val]),
            np.sort(idx[n_train + n_val:]))
