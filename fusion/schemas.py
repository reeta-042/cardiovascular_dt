"""Fusion-layer contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

FUSION_VERSION = "bayesian-fusion-v1"


@dataclass
class FusionResult:
    mean: np.ndarray
    covariance: np.ndarray
    quality: float
    version: str = FUSION_VERSION
    provenance: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "theta_names": ["R", "C", "HR", "SV"],
            "mean": [float(x) for x in np.asarray(self.mean).ravel()],
            "covariance": [[float(x) for x in row]
                           for row in np.asarray(self.covariance)],
            "quality": float(self.quality),
            "version": self.version,
            "provenance": dict(self.provenance),
            "notes": list(self.notes),
        }
