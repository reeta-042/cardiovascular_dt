"""Data contracts and leakage guards for CardioSynx benchmark suites."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from sensor.feature_extraction import FEATURE_NAMES

N_FEATURES = len(FEATURE_NAMES)


def check_no_patient_leakage(
    train_patient_ids: Optional[Sequence[Any]],
    test_patient_ids: Sequence[Any],
) -> Dict[str, Any]:
    """Verify strict patient-disjoint evaluation (no subject crosses splits)."""
    test_set = {str(pid) for pid in test_patient_ids}
    if train_patient_ids is None:
        return {
            "checked": False,
            "leakage_detected": None,
            "overlap_count": None,
            "n_test_patients": len(test_set),
            "note": "train_patient_ids not provided; caller must verify split hygiene",
        }
    train_set = {str(pid) for pid in train_patient_ids}
    overlap = sorted(train_set & test_set)
    return {
        "checked": True,
        "leakage_detected": bool(overlap),
        "overlap_count": len(overlap),
        "overlap_sample": overlap[:10],
        "n_train_patients": len(train_set),
        "n_test_patients": len(test_set),
    }


@dataclass
class BenchmarkDataset:
    """Normalized benchmark split consumed by ``benchmark.runner``.

    Every external or built-in adapter converts its native files into this
    single contract so all models and standards-grade metrics run identically.
    """

    name: str
    protocol: str  # "calfree" | "calbased" | "paired_ehr" | "synthetic_ablation" | "hardware_pilot"
    validation_status: str  # "real_data_evaluation" | "synthetic_only" | "independent_1d_synthetic" | "hardware_pilot"
    features: np.ndarray  # (N, 12) float64
    labels_bp: np.ndarray  # (N, 2) float64 [SBP, DBP] in mmHg
    patient_ids: np.ndarray  # (N,) str
    feature_quality: Optional[np.ndarray] = None  # (N,) float64 in [0, 1]
    labels_hr: Optional[np.ndarray] = None  # (N,) float64 bpm
    theta_true: Optional[np.ndarray] = None  # (N, 4) float64 [R, C, HR, SV] (synthetic/1D only)
    prior_mean: Optional[np.ndarray] = None  # (N, 4) float64
    prior_cov: Optional[np.ndarray] = None  # (N, 4, 4) float64
    prior_quality: Optional[np.ndarray] = None  # (N,) float64 in [0, 1]
    reference_population_bp: Optional[np.ndarray] = None  # (2,) [mean_SBP, mean_DBP] from train split
    train_patient_ids: Optional[np.ndarray] = None
    subgroups: Dict[str, np.ndarray] = field(default_factory=dict)
    source_path: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.features = np.asarray(self.features, dtype=np.float64)
        self.labels_bp = np.asarray(self.labels_bp, dtype=np.float64)
        self.patient_ids = np.asarray([str(p) for p in self.patient_ids], dtype=object)

        n = len(self.features)
        if n == 0:
            raise ValueError(f"benchmark dataset {self.name!r} is empty")
        if self.features.ndim != 2 or self.features.shape[1] != N_FEATURES:
            raise ValueError(
                f"features must have shape (N, {N_FEATURES}), got {self.features.shape}"
            )
        if self.labels_bp.shape != (n, 2):
            raise ValueError(
                f"labels_bp must have shape ({n}, 2), got {self.labels_bp.shape}"
            )
        if len(self.patient_ids) != n:
            raise ValueError(
                f"patient_ids length {len(self.patient_ids)} != {n}"
            )
        if self.feature_quality is None:
            self.feature_quality = np.ones(n, dtype=np.float64)
        else:
            self.feature_quality = np.clip(
                np.asarray(self.feature_quality, dtype=np.float64).ravel(), 0.0, 1.0
            )
            if len(self.feature_quality) != n:
                raise ValueError("feature_quality length mismatch")

        if self.labels_hr is not None:
            self.labels_hr = np.asarray(self.labels_hr, dtype=np.float64).ravel()
            if len(self.labels_hr) != n:
                raise ValueError("labels_hr length mismatch")

        if self.theta_true is not None:
            self.theta_true = np.asarray(self.theta_true, dtype=np.float64)
            if self.theta_true.shape != (n, 4):
                raise ValueError("theta_true must have shape (N, 4)")

        if self.has_priors:
            self.prior_mean = np.asarray(self.prior_mean, dtype=np.float64)
            self.prior_cov = np.asarray(self.prior_cov, dtype=np.float64)
            self.prior_quality = np.clip(
                np.asarray(self.prior_quality, dtype=np.float64).ravel(), 0.0, 1.0
            )
            if self.prior_mean.shape != (n, 4):
                raise ValueError("prior_mean must have shape (N, 4)")
            if self.prior_cov.shape != (n, 4, 4):
                raise ValueError("prior_cov must have shape (N, 4, 4)")
            if len(self.prior_quality) != n:
                raise ValueError("prior_quality length mismatch")

        for sg_name, values in list(self.subgroups.items()):
            arr = np.asarray([str(v) for v in values], dtype=object)
            if len(arr) != n:
                raise ValueError(f"subgroup {sg_name!r} length {len(arr)} != {n}")
            self.subgroups[sg_name] = arr

    @property
    def n_segments(self) -> int:
        return int(len(self.features))

    @property
    def n_patients(self) -> int:
        return int(len(set(self.patient_ids.tolist())))

    @property
    def has_priors(self) -> bool:
        return (
            self.prior_mean is not None
            and self.prior_cov is not None
            and self.prior_quality is not None
        )

    def subset_patients(self, max_patients: int) -> "BenchmarkDataset":
        """Deterministic prefix subset by unique patient order (for quick dry runs)."""
        if max_patients <= 0 or max_patients >= self.n_patients:
            return self
        keep_pids = []
        seen = set()
        for pid in self.patient_ids:
            if pid not in seen:
                seen.add(pid)
                keep_pids.append(pid)
                if len(keep_pids) >= max_patients:
                    break
        keep_set = set(keep_pids)
        mask = np.array([pid in keep_set for pid in self.patient_ids], dtype=bool)
        return BenchmarkDataset(
            name=self.name,
            protocol=self.protocol,
            validation_status=self.validation_status,
            features=self.features[mask],
            labels_bp=self.labels_bp[mask],
            patient_ids=self.patient_ids[mask],
            feature_quality=self.feature_quality[mask],
            labels_hr=self.labels_hr[mask] if self.labels_hr is not None else None,
            theta_true=self.theta_true[mask] if self.theta_true is not None else None,
            prior_mean=self.prior_mean[mask] if self.has_priors else None,
            prior_cov=self.prior_cov[mask] if self.has_priors else None,
            prior_quality=self.prior_quality[mask] if self.has_priors else None,
            reference_population_bp=self.reference_population_bp,
            train_patient_ids=self.train_patient_ids,
            subgroups={k: v[mask] for k, v in self.subgroups.items()},
            source_path=self.source_path,
            notes=list(self.notes) + [f"subsetted to first {len(keep_set)} patients ({int(mask.sum())} segments)"],
        )
