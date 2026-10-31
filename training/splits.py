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
