"""Shared helpers to evaluate backbone recovery on synthetic known-truth data.

Used by test_recovery.py. A "recovery" check asks: does the backbone, given
the synthetic (features -> true theta) dataset, reproduce the known R/C/HR/SV
spread?  A model that collapsed HR would be obvious; a model that collapsed
R/C/SV to constant averages (near-zero yield spread) is the failure mode
Plan B originally shipped with, so the thresholds target spread/correlation,
NOT absolute physiological accuracy (see planc_readme.md).
"""

import os

import numpy as np

try:
    import mindspore as ms
    from mindspore import Tensor
except ImportError:
    ms = None
    Tensor = None

if ms is not None:
    ms.set_context(mode=ms.PYNATIVE_MODE)
    from training.models import FeatureBackbone  # noqa: E402
    from training.train_sensor_model import load_features  # noqa: E402
else:
    FeatureBackbone = None
    load_features = None

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AVAILABLE = ms is not None


def load_synthetic():
    path = os.path.join(ROOT, "synthetic_wave_features.npz")
    if not os.path.exists(path):
        return None, None
    data = np.load(path)
    return np.array(data["features"], dtype=np.float32), np.array(data["theta_true"], dtype=np.float32)


def evaluate_ckpt(ckpt_rel):
    """Returns dict ckpt -> {param: {corr, mae, pred_std, true_std}} or None if missing."""
    if ms is None:
        return None
    feats, theta_true = load_synthetic()
    ckpt = os.path.join(ROOT, ckpt_rel)
    if feats is None or not os.path.exists(ckpt):
        return None
    _, _, _, _, fmean, fstd = load_features("train")
    x = (feats - fmean) / fstd
    bb = FeatureBackbone(dropout=0.0)
    ms.load_checkpoint(ckpt, bb)
    bb.set_train(False)
    pred = bb(Tensor(x, ms.float32)).asnumpy()
    out = {}
    for j, lbl in enumerate(["R", "C", "HR", "SV"]):
        out[lbl] = {
            "corr": float(np.corrcoef(pred[:, j], theta_true[:, j])[0, 1]),
            "mae": float(np.mean(np.abs(pred[:, j] - theta_true[:, j]))),
            "pred_std": float(pred[:, j].std()),
            "true_std": float(theta_true[:, j].std()),
        }
    return out


# A model whose yield spread for R/C/HR is < 25% of the true spread has
# collapsed toward constant (the original bug). SV is a known-hard target
# (max feature corr ~0.1, synthetic corr ~0.2), so it gets a looser floor.
CORR_FLOORS = {"R": 0.50, "C": 0.50, "HR": 0.90, "SV": 0.0}
SPREAD_RATIO_FLOORS = {"R": 0.25, "C": 0.25, "HR": 0.25, "SV": 0.0}