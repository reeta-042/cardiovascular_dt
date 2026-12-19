"""Artifact metadata and lazy loading.

Every artifact carries its validation status so no caller can present a
synthetic-only model as clinically validated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from deployment.config import settings


@dataclass(frozen=True)
class Artifact:
    name: str
    path: Path
    kind: str
    validation_status: str
    purpose: str

    def exists(self) -> bool:
        return self.path.exists()

    def describe(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "purpose": self.purpose,
            "present": self.exists(),
        }


ARTIFACTS: Dict[str, Artifact] = {
    "sensor_backbone": Artifact(
        "sensor_backbone", settings.sensor_checkpoint, "mindspore_checkpoint",
        "research_only",
        "ECG/PPG features -> theta (fine-tuned on real held-out BP)"),
    "sensor_weights": Artifact(
        "sensor_weights", settings.sensor_weights_npz, "npz",
        "research_only",
        "Pure-NumPy exported weights for sensor_backbone (Render slim mode)"),
    "phi_M_surrogate": Artifact(
        "phi_M_surrogate", settings.phi_checkpoint, "mindspore_checkpoint",
        "research_only",
        "theta -> SBP/DBP/MAP/PP surrogate; training/eval only, not serving"),
    "phi_norm_stats": Artifact(
        "phi_norm_stats", settings.phi_norm_stats, "npz",
        "deterministic", "surrogate input/output normalization"),
    "feature_stats": Artifact(
        "feature_stats", settings.feature_stats, "npz",
        "deterministic", "sensor feature normalization"),
    "cardiosynx": Artifact(
        "cardiosynx", settings.cardiosynx_checkpoint,
        "mindspore_checkpoint", "synthetic_only",
        "CardioSynx paired ECG/PPG + EHR prior model"),
    "cardiosynx_weights": Artifact(
        "cardiosynx_weights", settings.cardiosynx_weights_npz,
        "npz", "synthetic_only",
        "Pure-NumPy exported weights for CardioSynx (Render slim mode)"),
}

_phi = None
_norm = None


def load_phi_surrogate():
    """Lazily load the frozen theta->pressure surrogate."""
    global _phi, _norm
    if _phi is None:
        import mindspore as ms
        import numpy as np

        from training.models import SurrogateNet

        net = SurrogateNet()
        ms.load_checkpoint(str(settings.phi_checkpoint), net)
        net.set_train(False)
        _phi = net
        _norm = dict(np.load(settings.phi_norm_stats))
    return _phi, _norm


def theta_to_pressures(theta) -> dict:
    """SURROGATE bridge -- training/evaluation only, never serving.

    Serving and the analysis report use the exact solver via
    `physiology.numerical_windkessel.pressure_dict`. This helper remains for
    surrogate-parity tests and offline evaluation; do not call it from the API
    or twin.
    """
    import mindspore as ms
    import numpy as np

    phi, norm = load_phi_surrogate()
    tn = ((np.asarray(theta, dtype=np.float64) - norm["theta_mean"]) /
          norm["theta_std"]).astype(np.float32)
    out = phi(ms.Tensor(tn, ms.float32)).asnumpy()
    out = out * norm["xbar_std"] + norm["xbar_mean"]
    row = out.reshape(-1)[:4]
    return {k: float(row[i]) for i, k in
            enumerate(("SBP", "DBP", "MAP", "PP"))}
