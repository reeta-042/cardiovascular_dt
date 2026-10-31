"""Runtime configuration (environment only -- no secrets in source)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("CARDIOTWIN_API_KEY") or None)
    max_upload_mb: int = field(
        default_factory=lambda: _int("CARDIOTWIN_MAX_UPLOAD_MB", 20))
    sensor_timeout_s: float = field(
        default_factory=lambda: _float("CARDIOTWIN_SENSOR_TIMEOUT_S", 30.0))
    max_store_patients: int = field(
        default_factory=lambda: _int("CARDIOTWIN_MAX_STORE_PATIENTS", 500))
    root_dir: Path = ROOT
    sensor_checkpoint: Path = ROOT / "backbone_features_best.ckpt"
    phi_checkpoint: Path = ROOT / "phi_M_surrogate.ckpt"
    phi_norm_stats: Path = ROOT / "phi_M_norm_stats.npz"
    feature_stats: Path = ROOT / "deploy_feature_stats.npz"
    prior_aware_checkpoint: Path = ROOT / "prior_aware_synthetic.ckpt"

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    def describe(self) -> dict:
        return {
            "auth": "api_key" if self.auth_enabled else "disabled_dev_only",
            "max_upload_mb": self.max_upload_mb,
            "sensor_timeout_s": self.sensor_timeout_s,
            "max_store_patients": self.max_store_patients,
        }


settings = Settings()
