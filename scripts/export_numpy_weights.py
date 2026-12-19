#!/usr/bin/env python3
"""Export MindSpore serving MLPs (.ckpt) to pure-NumPy archives (.npz).

Enables lightweight serving on memory-constrained hosts (e.g. Render 512 MB)
without importing the MindSpore runtime, while guaranteeing numerical parity.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


WEIGHT_KEYS = (
    "net.0.weight",
    "net.0.bias",
    "net.2.weight",
    "net.2.bias",
    "net.3.weight",
    "net.3.bias",
)


def _export_one(ckpt_path: Path, out_path: Path) -> Dict[str, np.ndarray]:
    import mindspore as ms

    params = ms.load_checkpoint(str(ckpt_path))
    arrays: Dict[str, np.ndarray] = {}
    for key in WEIGHT_KEYS:
        if key not in params:
            raise KeyError(f"{ckpt_path} missing expected parameter {key!r}")
        arrays[key] = np.asarray(params[key].asnumpy(), dtype=np.float32)
    np.savez(out_path, **arrays)
    return arrays


def _numpy_forward(x: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    from twin.uncertainty import THETA_BOUNDS

    x32 = np.asarray(x, dtype=np.float32)
    h = np.tanh(x32 @ weights["net.0.weight"].T + weights["net.0.bias"])
    h = np.tanh(h @ weights["net.2.weight"].T + weights["net.2.bias"])
    logits = h @ weights["net.3.weight"].T + weights["net.3.bias"]
    # Numerically stable sigmoid in float32.
    logits = np.clip(logits, -60.0, 60.0)
    raw = (1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
    lo = THETA_BOUNDS[:, 0]
    span = THETA_BOUNDS[:, 1] - THETA_BOUNDS[:, 0]
    return lo + raw * span


def verify_parity(ckpt_path: Path, npz_path: Path, model_cls, in_dim: int,
                  seed: int = 42) -> float:
    import mindspore as ms
    from mindspore import Tensor

    ms.set_context(mode=ms.PYNATIVE_MODE)
    net = model_cls(dropout=0.0)
    ms.load_checkpoint(str(ckpt_path), net)
    net.set_train(False)

    rng = np.random.RandomState(seed)
    x = rng.randn(64, in_dim).astype(np.float32)
    ms_out = np.asarray(net(Tensor(x, ms.float32)).asnumpy(), dtype=np.float64)

    with np.load(npz_path, allow_pickle=False) as loaded:
        weights = {k: np.asarray(loaded[k], dtype=np.float32) for k in WEIGHT_KEYS}
    np_out = _numpy_forward(x, weights)

    from twin.uncertainty import THETA_BOUNDS
    spans = THETA_BOUNDS[:, 1] - THETA_BOUNDS[:, 0]
    abs_diff = np.abs(ms_out - np_out)
    max_diff = float(np.max(abs_diff))
    max_rel = float(np.max(abs_diff / spans))
    if max_rel >= 1e-4:
        raise AssertionError(
            f"parity check failed for {ckpt_path.name}: "
            f"max_diff={max_diff}, max_rel={max_rel}")
    return max_rel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT))
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    from training.models import FeatureBackbone, PriorAwareFeatureBackbone

    backbone_ckpt = model_dir / "cardiosynx_sensor.ckpt"
    backbone_npz = model_dir / "cardiosynx_sensor_weights.npz"
    _export_one(backbone_ckpt, backbone_npz)
    rel_bb = verify_parity(backbone_ckpt, backbone_npz, FeatureBackbone, 12)
    print(f"Exported {backbone_npz.name} ({backbone_npz.stat().st_size} bytes), max_rel_diff={rel_bb:.2e}")

    cardiosynx_ckpt = model_dir / "cardiosynx.ckpt"
    cardiosynx_npz = model_dir / "cardiosynx_weights.npz"
    _export_one(cardiosynx_ckpt, cardiosynx_npz)
    rel_cs = verify_parity(cardiosynx_ckpt, cardiosynx_npz, PriorAwareFeatureBackbone, 21)
    print(f"Exported {cardiosynx_npz.name} ({cardiosynx_npz.stat().st_size} bytes), max_rel_diff={rel_cs:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
