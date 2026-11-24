"""Prior-aware ablation on the synthetic repeated-visit cohort.

Difference from `train_prior_aware_model.py`: the prior here comes from the
REAL `compile_ehr_record -> build_ehr_prior` path applied to noisy measured
BP/HR, not from oracle-plus-noise. That is the experiment the critique asked
for: does a real EHR prior help once the sensor is imperfect?

Arms:
    sensor_only        frozen MIMIC backbone on the 12 features
    prior_only         EHR prior mean
    bayesian_fusion    full 4x4 prior covariance + sensor observation
    prior_aware_net    learned 21-dim model trained on cohort features+priors

Pressures are produced by the EXACT numerical solver, never the surrogate.
Everything is `synthetic_only`; this is architecture evidence, not clinical
validation.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np

import mindspore as ms
from mindspore import Tensor

from fusion.bayesian_fusion import fuse
from physiology.numerical_windkessel import pressure_dict, simulate
from training.calibration import calibration_report
from training.datasets import THETA_SPAN, prior_input_vector
from training.evaluation import mae, rmse
from training.manifest import artifact_entry, build_manifest, write_manifest
from training.models import FeatureBackbone, PriorAwareFeatureBackbone
from training.train_prior_aware_model import _predict, _train

FEATURE_STATS = "deploy_feature_stats.npz"
SENSOR_CKPT = "backbone_features_best.ckpt"
OUT_SENSOR_CKPT = "sensor_cohort.ckpt"
OUT_CKPT = "prior_aware_cohort.ckpt"
OUT_METRICS = "prior_aware_cohort_metrics.json"
AXES = ("R", "C", "HR", "SV")
BP_AXES = ("SBP", "DBP")


def _load_split(cohort_dir: str, name: str) -> Dict[str, np.ndarray]:
    path = os.path.join(cohort_dir, f"{name}.npz")
    with np.load(path) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _feature_norm(features: np.ndarray) -> np.ndarray:
    stats = np.load(FEATURE_STATS)
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    return ((features - mean) / np.maximum(std, 1e-6)).astype(np.float32)


def _theta_inputs(split: Dict[str, np.ndarray]) -> Tuple[np.ndarray,
                                                         np.ndarray,
                                                         np.ndarray]:
    x_feat = _feature_norm(split["features"])
    cov = np.asarray(split["prior_cov"], dtype=np.float64)
    sigma = np.sqrt(np.maximum(np.diagonal(cov, axis1=1, axis2=2), 1e-12))
    x_prior = prior_input_vector(x_feat, split["prior_mean"], sigma,
                                 split["prior_quality"])
    return x_feat, x_prior, cov


def _pressures(theta: np.ndarray) -> np.ndarray:
    out = np.zeros((len(theta), 4), dtype=np.float64)
    for i, row in enumerate(theta):
        p = pressure_dict(*[float(v) for v in row])
        out[i] = [p["SBP"], p["DBP"], p["MAP"], p["PP"]]
    return out


def _bp_metrics(theta: np.ndarray, x_bar_true: np.ndarray
                ) -> Dict[str, Any]:
    x_bar = _pressures(theta)
    out: Dict[str, Any] = {
        "sbp_rmse": rmse(x_bar_true[:, 0], x_bar[:, 0]),
        "dbp_rmse": rmse(x_bar_true[:, 1], x_bar[:, 1]),
        "sbp_mae": mae(x_bar_true[:, 0], x_bar[:, 0]),
        "dbp_mae": mae(x_bar_true[:, 1], x_bar[:, 1]),
        "map_rmse": rmse(x_bar_true[:, 2], x_bar[:, 2]),
        "pp_rmse": rmse(x_bar_true[:, 3], x_bar[:, 3]),
    }
    out["mean_rmse"] = 0.5 * (out["sbp_rmse"] + out["dbp_rmse"])
    return out


def _bootstrap_ci(values: np.ndarray, n_boot: int = 1000,
                  seed: int = 0) -> List[float]:
    rng = np.random.RandomState(seed)
    n = len(values)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        stats[i] = float(np.sqrt(np.mean(values[idx] ** 2)))
    return [float(np.percentile(stats, 2.5)),
            float(np.percentile(stats, 97.5))]


def _sensor_covariance(sensor_val: np.ndarray,
                       theta_true: np.ndarray) -> np.ndarray:
    residual_var = np.mean((sensor_val - theta_true) ** 2, axis=0)
    floor = (0.02 * THETA_SPAN) ** 2
    return np.diag(np.maximum(residual_var, floor))


def run(cohort_dir: str = "data/synthetic/cohort_v1",
        epochs: int = 200, batch_size: int = 64, lr: float = 2e-3,
        seed: int = 0) -> Dict[str, Any]:
    splits = {name: _load_split(cohort_dir, name)
              for name in ("train", "val", "test")}
    x_feat = {name: _theta_inputs(s)[0] for name, s in splits.items()}
    x_prior = {name: _theta_inputs(s)[1] for name, s in splits.items()}
    cov = {name: _theta_inputs(s)[2] for name, s in splits.items()}

    train = splits["train"]
    val = splits["val"]
    test = splits["test"]
    theta_true = {name: np.asarray(s["theta_true"], dtype=np.float64)
                  for name, s in splits.items()}
    x_bar_true = {name: np.asarray(s["x_bar"], dtype=np.float64)
                  for name, s in splits.items()}

    sensor_mimic = FeatureBackbone(dropout=0.0)
    ms.load_checkpoint(SENSOR_CKPT, sensor_mimic)
    sensor_mimic.set_train(False)
    sensor_mimic_theta = _predict(sensor_mimic, x_feat["test"])
    sensor_mimic_val = _predict(sensor_mimic, x_feat["val"])

    ms.set_seed(seed)
    sensor_cohort = _train(
        FeatureBackbone(dropout=0.2), x_feat["train"],
        theta_true["train"].astype(np.float32), epochs, lr, batch_size,
        seed=seed + 2)
    sensor_val = _predict(sensor_cohort, x_feat["val"])
    sensor_cov = _sensor_covariance(sensor_val, theta_true["val"])

    prior_net = _train(PriorAwareFeatureBackbone(dropout=0.2),
                       x_prior["train"], theta_true["train"].astype(np.float32),
                       epochs, lr, batch_size, seed=seed + 1)

    sensor_theta = _predict(sensor_cohort, x_feat["test"])
    prior_theta = np.asarray(test["prior_mean"], dtype=np.float64)
    prior_val = np.asarray(val["prior_mean"], dtype=np.float64)
    learned_theta = _predict(prior_net, x_prior["test"])
    learned_val = _predict(prior_net, x_prior["val"])

    def _fuse_split(split: Dict[str, np.ndarray], cov_split: np.ndarray,
                    prior_mean: np.ndarray, sensor_theta_split: np.ndarray
                    ) -> np.ndarray:
        out = np.zeros_like(prior_mean)
        for i in range(len(prior_mean)):
            result = fuse(
                prior_mean[i],
                np.asarray(cov_split[i], dtype=np.float64),
                float(split["prior_quality"][i]),
                sensor_theta_split[i], sensor_cov,
                float(np.clip(split["feature_quality"][i], 0.0, 1.0)),
            )
            out[i] = result.mean
        return out

    fused_theta = _fuse_split(test, cov["test"], prior_theta, sensor_theta)
    fused_val = _fuse_split(val, cov["val"], prior_val, sensor_val)

    arms = {
        "sensor_mimic_only": sensor_mimic_theta,
        "sensor_only": sensor_theta,
        "prior_only": prior_theta,
        "bayesian_fusion": fused_theta,
        "prior_aware_net": learned_theta,
    }
    val_arms = {
        "sensor_mimic_only": sensor_mimic_val,
        "sensor_only": sensor_val,
        "prior_only": prior_val,
        "bayesian_fusion": fused_val,
        "prior_aware_net": learned_val,
    }
    metrics: Dict[str, Any] = {
        "validation_status": "synthetic_only",
        "paired_training_status": "complete_synthetic_only",
        "clinical_retraining_status":
            "blocked_missing_real_paired_ehr_sensor_data",
        "cohort": cohort_dir,
        "split": "patient_grouped (no patient crosses splits)",
        "n_train": int(len(theta_true["train"])),
        "n_val": int(len(theta_true["val"])),
        "n_test": int(len(theta_true["test"])),
        "arms": {},
        "notes": [
            "Priors come from the real compile_ehr_record/build_ehr_prior path",
            "on noisy measured BP/HR, NOT oracle-plus-noise.",
            "Pressures use the exact numerical solver; the phi_M surrogate is",
            "not used for evaluation.",
            "sensor_only is retrained on the cohort; sensor_mimic_only is the",
            "untouched MIMIC checkpoint and quantifies the domain shift.",
            "Synthetic physiology only; no clinical claim.",
        ],
    }
    for name, theta_pred in arms.items():
        bp = _bp_metrics(theta_pred, x_bar_true["test"])
        x_bar_pred = _pressures(theta_pred)
        x_bar_val = _pressures(val_arms[name])
        err = x_bar_true["test"][:, 0] - x_bar_pred[:, 0]
        bp["sbp_rmse_ci95"] = _bootstrap_ci(err, seed=seed)
        bp["theta_mae"] = {
            axis: mae(theta_true["test"][:, i], theta_pred[:, i])
            for i, axis in enumerate(AXES)}
        bp["hr_rmse"] = rmse(theta_true["test"][:, 2], theta_pred[:, 2])
        bp["bp_calibration"] = {
            axis: calibration_report(
                x_bar_true["test"][:, i], x_bar_pred[:, i],
                x_bar_true["val"][:, i], x_bar_val[:, i])
            for i, axis in enumerate(BP_AXES)}
        metrics["arms"][name] = bp

    ms.save_checkpoint(sensor_cohort, OUT_SENSOR_CKPT)
    ms.save_checkpoint(prior_net, OUT_CKPT)
    metrics["artifacts"] = {
        "sensor_cohort": artifact_entry(
            OUT_SENSOR_CKPT, "mindspore_checkpoint", "synthetic_only",
            "sensor backbone retrained on the synthetic cohort"),
        "prior_aware": artifact_entry(
            OUT_CKPT, "mindspore_checkpoint", "synthetic_only",
            "prior-aware model trained on the synthetic cohort"),
    }
    metrics["artifact"] = metrics["artifacts"]["prior_aware"]
    metrics["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(OUT_METRICS, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    manifest = build_manifest(
        "prior_aware_cohort_eval",
        artifacts=[metrics["artifacts"]["sensor_cohort"],
                   metrics["artifacts"]["prior_aware"],
                   artifact_entry(OUT_METRICS, "json", "synthetic_only",
                                  "ablation metrics")],
        data={"cohort": cohort_dir},
        config={"epochs": epochs, "batch_size": batch_size, "lr": lr,
                "feature_stats": FEATURE_STATS},
        seeds={"training": seed},
        metrics=metrics["arms"],
        validation_status="synthetic_only",
        notes=metrics["notes"],
    )
    write_manifest("prior_aware_cohort_manifest.json", manifest)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prior-aware ablation with real EHR priors on the "
                    "synthetic cohort.")
    parser.add_argument("--cohort-dir", default="data/synthetic/cohort_v1")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    metrics = run(args.cohort_dir, args.epochs, args.batch_size, args.lr,
                  args.seed)
    print(json.dumps(metrics["arms"], indent=2))
    print(f"Saved {OUT_CKPT}, {OUT_METRICS}, "
          "prior_aware_cohort_manifest.json (synthetic_only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
