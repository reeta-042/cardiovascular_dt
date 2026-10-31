"""Prior-aware model training -- SYNTHETIC EXPERIMENT ONLY.

There is no paired EHR + ECG/PPG cohort in this repository, so clinical
prior-aware retraining is BLOCKED by missing data. This script implements
the full pipeline and runs a controlled synthetic experiment:

  * inputs   : 12 ECG/PPG features + a synthetic "EHR prior" (mean, sigma,
               quality) generated as oracle-plus-noise (training/datasets.py)
  * targets  : true theta = [R, C, HR, SV] from synthetic_wave_features.npz
  * baselines: sensor-only, prior-only, Bayesian fusion, prior-aware learned

Every artifact and metric produced here is labelled `synthetic_only`.
Do not describe these numbers as clinical validation.

Artifacts (repo root):
    prior_aware_synthetic.ckpt
    prior_aware_synthetic_metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor

from fusion.bayesian_fusion import fuse
from sensor.feature_extraction import FEATURE_NAMES
from training.datasets import (
    THETA_SPAN,
    load_synthetic_theta,
    make_synthetic_prior,
    prior_input_vector,
    truth_bridge_variables,
)
from training.evaluation import mae, rmse
from training.models import (
    FeatureBackbone,
    PriorAwareFeatureBackbone,
    SurrogateNet,
    _RANGES_T,
)
from training.splits import index_split

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_seed(0)

PHI_CKPT = "./phi_M_surrogate.ckpt"
PHI_NORM = "./phi_M_norm_stats.npz"
OUT_CKPT = "./prior_aware_synthetic.ckpt"
OUT_METRICS = "./prior_aware_synthetic_metrics.json"
PTT_INDEX = FEATURE_NAMES.index("PTT_strength")


def _load_phi():
    norm = np.load(PHI_NORM)
    phi = SurrogateNet()
    ms.load_checkpoint(PHI_CKPT, phi)
    phi.set_train(False)
    return phi, norm


def theta_to_xbar(theta: np.ndarray, phi, norm) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float64)
    tn = (theta - norm["theta_mean"]) / norm["theta_std"]
    out = phi(Tensor(tn.astype(np.float32), ms.float32)).asnumpy()
    return out * norm["xbar_std"] + norm["xbar_mean"]


def _train(net, x: np.ndarray, y: np.ndarray, epochs: int, lr: float,
           batch_size: int, seed: int):
    opt = nn.Adam(net.trainable_params(), learning_rate=lr, weight_decay=1e-4)

    def loss_fn(xb, yb):
        pred = net(xb)
        return ops.reduce_mean(ops.square((pred - yb) / _RANGES_T))

    grad_fn = ops.value_and_grad(loss_fn, None, opt.parameters)
    rng = np.random.RandomState(seed)
    n = len(x)
    for _ in range(epochs):
        net.set_train(True)
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            ix = order[s:s + batch_size]
            _, grads = grad_fn(Tensor(x[ix], ms.float32),
                               Tensor(y[ix], ms.float32))
            opt(grads)
    net.set_train(False)
    return net


def _predict(net, x: np.ndarray) -> np.ndarray:
    return net(Tensor(x.astype(np.float32), ms.float32)).asnumpy().astype(np.float64)


def _bridge_metrics(theta_pred: np.ndarray, xbar_true: np.ndarray,
                    phi, norm) -> Dict[str, float]:
    xbar = theta_to_xbar(theta_pred, phi, norm)
    return {
        "sbp_rmse": rmse(xbar_true[:, 0], xbar[:, 0]),
        "dbp_rmse": rmse(xbar_true[:, 1], xbar[:, 1]),
        "map_rmse": rmse(xbar_true[:, 2], xbar[:, 2]),
        "pp_rmse": rmse(xbar_true[:, 3], xbar[:, 3]),
        "sbp_mae": mae(xbar_true[:, 0], xbar[:, 0]),
        "dbp_mae": mae(xbar_true[:, 1], xbar[:, 1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()

    features, theta_true = load_synthetic_theta()
    n = len(features)
    tr, va, te = index_split(n, seed=0)
    feat_mean = features[tr].mean(0)
    feat_std = features[tr].std(0) + 1e-6
    x_feat = ((features - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.RandomState(42)
    prior_mean, prior_sigma, prior_quality = make_synthetic_prior(theta_true, rng)
    x_prior = prior_input_vector(x_feat, prior_mean, prior_sigma, prior_quality)

    phi, norm = _load_phi()
    xbar_true = truth_bridge_variables(theta_true).astype(np.float64)

    # Evaluate where the reference solver is itself meaningful: the frozen
    # phi_M surrogate extrapolates poorly outside plausible human pressures
    # (same rule as tests/twin/test_phi_M_agreement.py).
    from physiology.numerical_windkessel import is_plausible
    plausible = np.array([is_plausible(xbar_true[i]) for i in range(n)])
    te_eval = te[plausible[te]]
    va_eval = va[plausible[va]]
    if len(te_eval) < 10:
        raise SystemExit("too few plausible synthetic test samples to evaluate")

    print(f"Synthetic samples: {n} (train {len(tr)} / val {len(va)} / "
          f"test {len(te)}; plausible test {len(te_eval)})")
    print("Training sensor-only baseline ...")
    sensor = _train(FeatureBackbone(dropout=0.2), x_feat[tr], theta_true[tr],
                    args.epochs, args.lr, args.batch_size, seed=1)
    print("Training prior-aware model ...")
    prior_net = _train(PriorAwareFeatureBackbone(dropout=0.2), x_prior[tr],
                       theta_true[tr], args.epochs, args.lr,
                       args.batch_size, seed=2)

    # Sensor observation covariance from validation residuals (synthetic).
    sensor_val = _predict(sensor, x_feat[va_eval])
    sensor_sigma = np.sqrt(np.mean((sensor_val - theta_true[va_eval]) ** 2, axis=0))
    sensor_sigma = np.maximum(sensor_sigma, 0.02 * THETA_SPAN)

    sensor_test = _predict(sensor, x_feat[te_eval])
    prior_test = _predict(prior_net, x_prior[te_eval])

    # Bayesian baseline: prior (per-sample mean/sigma/quality) + sensor obs.
    fused = []
    for i in range(len(te_eval)):
        row = te_eval[i]
        cov_p = np.diag(prior_sigma[row].astype(np.float64) ** 2)
        cov_s = np.diag(sensor_sigma ** 2)
        q_s = float(np.clip(features[row, PTT_INDEX], 0.0, 1.0))
        res = fuse(prior_mean[row].astype(np.float64), cov_p,
                   float(prior_quality[row]),
                   sensor_test[i], cov_s, q_s)
        fused.append(res.mean)
    fused = np.asarray(fused)

    arms = {
        "sensor_only": sensor_test,
        "prior_only": prior_mean[te_eval].astype(np.float64),
        "bayesian_fusion": fused,
        "prior_aware_learned": prior_test,
    }
    metrics = {
        "validation_status": "synthetic_only",
        "clinical_retraining_status":
            "blocked_missing_paired_ehr_sensor_data",
        "dataset": "synthetic_wave_features.npz",
        "split": "deterministic_index_split (no patient ids in synthetic data)",
        "n_test": int(len(te_eval)),
        "plausible_test_fraction": float(len(te_eval) / len(te)),
        "notes": [
            "Synthetic EHR priors are oracle-plus-noise; this is a controlled "
            "architecture test, not real EHR performance.",
            "SBP/DBP/MAP/PP are produced through the frozen phi_M surrogate.",
            "Evaluation is restricted to samples whose TRUE pressures are "
            "plausible (60-220 / 30-140 mmHg), where the surrogate is a "
            "meaningful reference.",
            "No claim of clinical validation is made.",
        ],
        "arms": {},
    }
    for name, theta_pred in arms.items():
        m = _bridge_metrics(theta_pred, xbar_true[te_eval], phi, norm)
        m["theta_mae"] = {
            k: mae(theta_true[te_eval][:, i], theta_pred[:, i])
            for i, k in enumerate(["R", "C", "HR", "SV"])
        }
        m["hr_rmse"] = rmse(theta_true[te_eval][:, 2], theta_pred[:, 2])
        metrics["arms"][name] = m

    ms.save_checkpoint(prior_net, OUT_CKPT)
    metrics["artifact"] = OUT_CKPT
    metrics["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(OUT_METRICS, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(json.dumps(metrics["arms"], indent=2))
    print(f"\nSaved {OUT_CKPT} and {OUT_METRICS}")
    print("STATUS: synthetic_only -- clinical retraining blocked by missing "
          "paired EHR + ECG/PPG data.")


if __name__ == "__main__":
    main()
