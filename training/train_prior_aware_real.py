"""Train PriorAwareFeatureBackbone (cardiosynx) on REAL paired CalBased + EHR data.

Supports two reproducible comparison modes:
  * ``mimic_only``         (v2a) -- trains strictly on MIMIC-BP train patients
                                    (1,066 patients) so VitalDB-Test stays 100%
                                    untouched zero-shot cross-hospital evaluation.
  * ``mimic_plus_vitaldb`` (v2b) -- trains on MIMIC-BP train + VitalDB-Train
                                    (real age, sex, BMI, creatinine/eGFR, HTN, DM),
                                    leaving VitalDB-Test and MIMIC-Test untouched.

Key upgrades over v1 (synthetic-only):
  1. Uses the calibrated EHR prior pipeline (compile_ehr_record -> build_ehr_prior).
  2. Applies anti-shortcut anchor sampling + cuff-drift/staleness augmentation so
     the network fuses sensor dynamics rather than blindly copying the prior.
  3. Rehearses light synthetic cohort_v1 batches to preserve non-collapsed R/C.
  4. Selects best checkpoint via EXACT Windkessel ODE validation RMSE (not only
     the surrogate) and writes full epoch history JSON for notebook plotting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.metrics import windkessel_pressures_batch
from ehr.pipeline import compile_ehr_record
from ehr.prior_builder import PriorBuildError, build_ehr_prior
from training.datasets import prior_input_vector
from training.models import PriorAwareFeatureBackbone, SurrogateNet, _RANGES_T

ms.set_context(mode=ms.PYNATIVE_MODE)


def _load_feature_stats(path: Path = ROOT / "deploy_feature_stats.npz") -> Tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    return np.asarray(d["mean"], dtype=np.float64), np.maximum(np.asarray(d["std"], dtype=np.float64), 1e-6)


def _bp_band_weights(sbp: np.ndarray, max_weight: float = 2.5) -> np.ndarray:
    """Gentle inverse-frequency weights across AHA systolic bands (mean = 1.0)."""
    edges = np.array([90.0, 120.0, 130.0, 140.0])
    bands = np.digitize(sbp, edges)  # 0..4
    w = np.ones(len(sbp), dtype=np.float32)
    counts = np.bincount(bands, minlength=5).astype(np.float64)
    total = float(len(sbp))
    for b in range(5):
        if counts[b] > 0:
            raw = total / (5.0 * counts[b])
            w[bands == b] = float(np.clip(np.sqrt(raw), 0.7, max_weight))
    w /= float(np.mean(w))
    return w


def _prior_from_values(
    pid: str,
    sbp: float,
    dbp: float,
    hr: Optional[float] = None,
    extra_static: Optional[Dict[str, Any]] = None,
    context: Optional[Dict[str, Any]] = None,
    stale_years: float = 0.0,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    if not (60.0 <= sbp <= 250.0 and 30.0 <= dbp <= 170.0 and sbp > dbp + 5.0):
        return None
    st: Dict[str, Any] = {"sbp": float(sbp), "dbp": float(dbp)}
    if hr is not None and np.isfinite(hr) and 35.0 <= hr <= 200.0:
        st["heart_rate"] = float(hr)
    if extra_static:
        st.update(extra_static)
    t0 = 1_700_000_000.0
    as_of = t0 + max(0.0, float(stale_years)) * 31_557_600.0
    try:
        rec = compile_ehr_record(
            patient_id=pid,
            measurement_timestamp=t0,
            structured_static=st,
            context=context or {},
            source="real_prior_train",
        )
        pr = build_ehr_prior(rec, as_of=as_of)
    except (PriorBuildError, ValueError):
        return None
    return (
        np.asarray(pr.mean, dtype=np.float64),
        np.asarray(pr.covariance, dtype=np.float64),
        float(pr.quality),
    )


def build_mimic_calbased_arrays(
    split: str,
    f_mean: np.ndarray,
    f_std: np.ndarray,
    *,
    augment_copies: int = 1,
    jitter_sbp: float = 0.0,
    jitter_dbp: float = 0.0,
    jitter_hr: float = 0.0,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Build 21-dim PriorAware arrays from MIMIC-BP {train,val}_features.npz."""
    path = ROOT / "cardiotwin_population_data" / f"{split}_features.npz"
    with np.load(path, allow_pickle=True) as d:
        features = np.asarray(d["features"], dtype=np.float64)
        labels = np.asarray(d["labels"], dtype=np.float64)[:, :2]
        hr = np.asarray(d["hr"], dtype=np.float64)
        pids = np.asarray([str(p) for p in d["patient_ids"]], dtype=object)

    by_pat: Dict[str, List[int]] = {}
    for idx, pid in enumerate(pids):
        by_pat.setdefault(pid, []).append(idx)

    rng = np.random.default_rng(seed)
    x_list, y_list, hr_list, pid_out = [], [], [], []
    p_means, p_stds, p_quals = [], [], []

    for pid, idxs in by_pat.items():
        if len(idxs) < 2:
            continue
        for copy_k in range(augment_copies):
            if copy_k == 0:
                anchor = idxs[0]
                targets = idxs[1:]
                ds, dd, dh, stale = 0.0, 0.0, 0.0, 0.0
            else:
                anchor = int(rng.choice(idxs))
                targets = [j for j in idxs if j != anchor]
                ds = float(rng.normal(0.0, jitter_sbp))
                dd = float(rng.normal(0.0, jitter_dbp))
                dh = float(rng.normal(0.0, jitter_hr))
                stale = float(rng.uniform(0.0, 1.5))

            sbp_a = float(np.clip(labels[anchor, 0] + ds, 65.0, 230.0))
            dbp_a = float(np.clip(labels[anchor, 1] + dd, 35.0, min(sbp_a - 10.0, 150.0)))
            hr_a = float(np.clip(hr[anchor] + dh, 40.0, 175.0))
            built = _prior_from_values(pid, sbp_a, dbp_a, hr_a, stale_years=stale)
            if built is None:
                continue
            pm, pc, pq = built
            pstd = np.sqrt(np.maximum(np.diag(pc), 1e-12))

            t_arr = np.asarray(targets, dtype=np.int64)
            x_norm = np.clip((features[t_arr] - f_mean) / f_std, -5.0, 5.0).astype(np.float32)
            m = len(t_arr)
            x_list.append(x_norm)
            y_list.append(labels[t_arr].astype(np.float32))
            hr_list.append(hr[t_arr].astype(np.float32))
            pid_out.extend([pid] * m)
            p_means.append(np.tile(pm, (m, 1)))
            p_stds.append(np.tile(pstd, (m, 1)))
            p_quals.append(np.full(m, pq, dtype=np.float64))

    xf = np.vstack(x_list)
    pm_all = np.vstack(p_means)
    ps_all = np.vstack(p_stds)
    pq_all = np.concatenate(p_quals)
    x21 = prior_input_vector(xf, pm_all, ps_all, pq_all).astype(np.float32)
    y_all = np.vstack(y_list).astype(np.float32)
    hr_all = np.concatenate(hr_list).astype(np.float32)
    return {
        "x21": x21,
        "y_bp": y_all,
        "hr": hr_all,
        "patient_ids": np.asarray(pid_out, dtype=object),
        "weights": _bp_band_weights(y_all[:, 0]),
    }


def build_vitaldb_train_arrays(
    npz_path: Path,
    f_mean: np.ndarray,
    f_std: np.ndarray,
    *,
    augment_copies: int = 8,
    jitter_sbp: float = 5.0,
    jitter_dbp: float = 3.5,
    jitter_hr: float = 3.0,
    seed: int = 17,
) -> Dict[str, np.ndarray]:
    """Build 21-dim PriorAware arrays from VitalDB-Train (full real EHR + waveforms)."""
    with np.load(npz_path, allow_pickle=True) as d:
        features = np.asarray(d["features"], dtype=np.float64)
        labels = np.asarray(d["labels_bp"], dtype=np.float64)[:, :2]
        hr = np.asarray(d["hr"], dtype=np.float64)
        pids = np.asarray([str(p) for p in d["patient_ids"]], dtype=object)
        ages = np.asarray(d["age"], dtype=np.float64)
        sexes = np.asarray([str(s) for s in d["sex"]], dtype=object)
        heights = np.asarray(d["height_cm"], dtype=np.float64)
        weights = np.asarray(d["weight_kg"], dtype=np.float64)
        crs = np.asarray(d["creatinine"], dtype=np.float64)
        htns = np.asarray(d["hypertension"], dtype=bool)
        dms = np.asarray(d["diabetes"], dtype=bool)

    by_pat: Dict[str, List[int]] = {}
    for idx, pid in enumerate(pids):
        by_pat.setdefault(pid, []).append(idx)

    rng = np.random.default_rng(seed)
    x_list, y_list, hr_list, pid_out = [], [], [], []
    p_means, p_stds, p_quals = [], [], []

    for pid, idxs in by_pat.items():
        if len(idxs) < 2:
            continue
        for copy_k in range(augment_copies):
            if copy_k == 0:
                anchor = idxs[0]
                targets = idxs[1:]
                ds, dd, dh, stale = 0.0, 0.0, 0.0, 0.0
            else:
                anchor = int(rng.choice(idxs))
                targets = [j for j in idxs if j != anchor]
                ds = float(rng.normal(0.0, jitter_sbp))
                dd = float(rng.normal(0.0, jitter_dbp))
                dh = float(rng.normal(0.0, jitter_hr))
                stale = float(rng.uniform(0.0, 1.0))

            sbp_a = float(np.clip(labels[anchor, 0] + ds, 65.0, 230.0))
            dbp_a = float(np.clip(labels[anchor, 1] + dd, 35.0, min(sbp_a - 10.0, 150.0)))
            hr_a = float(np.clip(hr[anchor] + dh, 40.0, 175.0))
            extra = {
                "age": float(ages[anchor]),
                "height_cm": float(heights[anchor]),
                "weight_kg": float(weights[anchor]),
                "creatinine": float(crs[anchor]),
            }
            ctx = {
                "sex": str(sexes[anchor]),
                "bp_treated": bool(htns[anchor]),
                "diabetes": bool(dms[anchor]),
            }
            built = _prior_from_values(pid, sbp_a, dbp_a, hr_a, extra_static=extra, context=ctx, stale_years=stale)
            if built is None:
                continue
            pm, pc, pq = built
            pstd = np.sqrt(np.maximum(np.diag(pc), 1e-12))

            t_arr = np.asarray(targets, dtype=np.int64)
            x_norm = np.clip((features[t_arr] - f_mean) / f_std, -5.0, 5.0).astype(np.float32)
            m = len(t_arr)
            x_list.append(x_norm)
            y_list.append(labels[t_arr].astype(np.float32))
            hr_list.append(hr[t_arr].astype(np.float32))
            pid_out.extend([pid] * m)
            p_means.append(np.tile(pm, (m, 1)))
            p_stds.append(np.tile(pstd, (m, 1)))
            p_quals.append(np.full(m, pq, dtype=np.float64))

    xf = np.vstack(x_list)
    x21 = prior_input_vector(xf, np.vstack(p_means), np.vstack(p_stds), np.concatenate(p_quals)).astype(np.float32)
    y_all = np.vstack(y_list).astype(np.float32)
    hr_all = np.concatenate(hr_list).astype(np.float32)
    return {
        "x21": x21,
        "y_bp": y_all,
        "hr": hr_all,
        "patient_ids": np.asarray(pid_out, dtype=object),
        "weights": _bp_band_weights(y_all[:, 0]),
    }


def _load_synth_rehearsal(f_mean: np.ndarray, f_std: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    path = ROOT / "data" / "synthetic" / "cohort_v1" / "train.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as d:
        xf = np.clip((np.asarray(d["features"], dtype=np.float64) - f_mean) / f_std, -5.0, 5.0).astype(np.float32)
        pm = np.asarray(d["prior_mean"], dtype=np.float64)
        pc = np.asarray(d["prior_cov"], dtype=np.float64)
        pq = np.asarray(d["prior_quality"], dtype=np.float64)
        pstd = np.sqrt(np.maximum(np.diagonal(pc, axis1=1, axis2=2), 1e-12))
        x21 = prior_input_vector(xf, pm, pstd, pq).astype(np.float32)
        theta_true = np.asarray(d["theta_true"], dtype=np.float32)
    return x21, theta_true


def _patient_comb_rmse(pred_bp: np.ndarray, true_bp: np.ndarray, pids: np.ndarray) -> float:
    buckets: Dict[str, List[int]] = {}
    for i, p in enumerate(pids):
        buckets.setdefault(str(p), []).append(i)
    pp = np.vstack([np.mean(pred_bp[ix], axis=0) for ix in buckets.values()])
    pt = np.vstack([np.mean(true_bp[ix], axis=0) for ix in buckets.values()])
    return float(np.sqrt(np.mean((pp - pt) ** 2)))


def train_prior_aware(
    *,
    mode: str = "mimic_only",
    vitaldb_train_path: Path = ROOT / "data" / "external" / "vitaldb_train.npz",
    out_ckpt: Path = ROOT / "cardiosynx.ckpt",
    history_json: Optional[Path] = None,
    epochs: int = 120,
    batch_size: int = 512,
    lr: float = 2e-3,
    dropout: float = 0.2,
    hr_weight: float = 1.0,
    rehearse_weight: float = 0.15,
    vitaldb_copies: int = 12,
    mimic_copies: int = 2,
    patience: int = 15,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ms.set_seed(seed)
    f_mean, f_std = _load_feature_stats()

    print(f"[{mode}] Building real MIMIC-BP CalBased train/val sets with calibrated EHR priors...")
    tr_mimic = build_mimic_calbased_arrays(
        "train", f_mean, f_std,
        augment_copies=mimic_copies, jitter_sbp=6.0, jitter_dbp=4.0, jitter_hr=3.0, seed=seed,
    )
    va_mimic = build_mimic_calbased_arrays(
        "val", f_mean, f_std, augment_copies=1, seed=seed + 1,
    )

    x_train = tr_mimic["x21"]
    y_train = tr_mimic["y_bp"]
    hr_train = tr_mimic["hr"]
    w_train = tr_mimic["weights"]
    n_vdb_train = 0

    if mode == "mimic_plus_vitaldb":
        if not vitaldb_train_path.exists():
            raise FileNotFoundError(f"VitalDB train split missing at {vitaldb_train_path}")
        print(f"[{mode}] Merging external VitalDB-Train ({vitaldb_train_path}) with real EHR...")
        tr_vdb = build_vitaldb_train_arrays(
            vitaldb_train_path, f_mean, f_std,
            augment_copies=vitaldb_copies, jitter_sbp=5.0, jitter_dbp=3.5, jitter_hr=3.0, seed=seed + 2,
        )
        n_vdb_train = int(len(tr_vdb["x21"]))
        # Mild 1.5x sample boost on real full-EHR VitalDB rows so lab/demographic priors register strongly
        w_vdb = tr_vdb["weights"] * 1.5
        x_train = np.vstack([x_train, tr_vdb["x21"]])
        y_train = np.vstack([y_train, tr_vdb["y_bp"]])
        hr_train = np.concatenate([hr_train, tr_vdb["hr"]])
        w_train = np.concatenate([w_train, w_vdb])
        w_train = (w_train / float(np.mean(w_train))).astype(np.float32)

    synth = _load_synth_rehearsal(f_mean, f_std) if rehearse_weight > 0 else None

    norm = np.load(ROOT / "phi_M_norm_stats.npz")
    theta_mean = Tensor(norm["theta_mean"], ms.float32)
    theta_std = Tensor(norm["theta_std"], ms.float32)
    xbar_mean = Tensor(norm["xbar_mean"], ms.float32)
    xbar_std = Tensor(norm["xbar_std"], ms.float32)

    phi_M = SurrogateNet()
    ms.load_checkpoint(str(ROOT / "phi_M_surrogate.ckpt"), phi_M)
    for p in phi_M.trainable_params():
        p.requires_grad = False
    phi_M.set_train(False)

    net = PriorAwareFeatureBackbone(dropout=dropout)
    opt = nn.Adam(net.trainable_params(), learning_rate=lr, weight_decay=1e-4)

    def _huber(diff: Tensor, delta: float = 12.0) -> Tensor:
        ad = ops.abs(diff)
        quad = ops.minimum(ad, delta)
        lin = ad - quad
        return 0.5 * ops.square(quad) + delta * lin

    def loss_fn(xb: Tensor, yb: Tensor, hrb: Tensor, wb: Tensor) -> Tensor:
        theta = net(xb)
        theta_n = (theta - theta_mean) / theta_std
        xbar = phi_M(theta_n) * xbar_std + xbar_mean
        # Weighted MSE + Huber blend: preserves calibration while resisting extreme outlier instability
        diff = xbar[:, :2] - yb
        bp_err = 0.5 * ops.reduce_mean(ops.square(diff), axis=1) + 0.5 * ops.reduce_mean(_huber(diff, 15.0), axis=1)
        bp_loss = ops.reduce_mean(bp_err * wb)
        hr_loss = ops.reduce_mean(ops.square(theta[:, 2:3] - hrb[:, None]))
        return bp_loss + hr_weight * hr_loss

    grad_fn = ops.value_and_grad(loss_fn, None, opt.parameters)

    synth_grad_fn = None
    if synth is not None:
        sx, st = synth
        def synth_loss_fn(sxb: Tensor, stb: Tensor) -> Tensor:
            th = net(sxb)
            err = (th - stb) / _RANGES_T
            return rehearse_weight * ops.reduce_mean(ops.square(err))
        synth_grad_fn = ops.value_and_grad(synth_loss_fn, None, opt.parameters)

    n_train = len(x_train)
    rng = np.random.default_rng(seed)
    best_val_score = float("inf")
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, Any]] = []

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{mode}] Training samples={n_train} (vitaldb_aug={n_vdb_train}), val={len(va_mimic['x21'])}, epochs={epochs}")

    for epoch in range(1, epochs + 1):
        net.set_train(True)
        perm = rng.permutation(n_train)
        ep_losses = []
        for s in range(0, n_train, batch_size):
            ix = perm[s:s + batch_size]
            xb_np = x_train[ix].copy()
            # Device-gain invariance on raw amplitude features (PPG_std=4, ECG_std=10, ECG_range=11)
            mask = rng.random(len(xb_np)) < 0.65
            if np.any(mask):
                k = int(mask.sum())
                xb_np[mask, 4] = rng.uniform(-2.0, 5.0, size=k).astype(np.float32)
                xb_np[mask, 10] = rng.uniform(-2.0, 4.0, size=k).astype(np.float32)
                xb_np[mask, 11] = rng.uniform(-2.0, 4.0, size=k).astype(np.float32)
            lv, grads = grad_fn(
                Tensor(xb_np, ms.float32),
                Tensor(y_train[ix], ms.float32),
                Tensor(hr_train[ix], ms.float32),
                Tensor(w_train[ix], ms.float32),
            )
            opt(grads)
            ep_losses.append(float(lv.asnumpy()))

        if synth_grad_fn is not None and synth is not None:
            sx, st = synth
            six = rng.integers(0, len(sx), size=min(128, len(sx)))
            _, sgrads = synth_grad_fn(Tensor(sx[six], ms.float32), Tensor(st[six], ms.float32))
            opt(sgrads)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            net.set_train(False)
            th_val = net(Tensor(va_mimic["x21"], ms.float32)).asnumpy().astype(np.float64)
            bp_val = windkessel_pressures_batch(th_val)[:, :2]
            err = bp_val - va_mimic["y_bp"]
            sbp_rmse = float(np.sqrt(np.mean(err[:, 0] ** 2)))
            dbp_rmse = float(np.sqrt(np.mean(err[:, 1] ** 2)))
            seg_comb = float(np.sqrt(np.mean(err ** 2)))
            pat_comb = _patient_comb_rmse(bp_val, va_mimic["y_bp"], va_mimic["patient_ids"])
            hr_r = float(np.corrcoef(th_val[:, 2], va_mimic["hr"])[0, 1])
            sbp_me = float(np.mean(err[:, 0]))
            tr_loss = float(np.mean(ep_losses))

            improved = pat_comb < best_val_score - 1e-3
            if improved:
                best_val_score = pat_comb
                best_epoch = epoch
                no_improve = 0
                ms.save_checkpoint(net, str(out_ckpt))
            else:
                no_improve += 1

            rec = {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "val_sbp_rmse": round(sbp_rmse, 3),
                "val_dbp_rmse": round(dbp_rmse, 3),
                "val_seg_comb_rmse": round(seg_comb, 3),
                "val_pat_comb_rmse": round(pat_comb, 3),
                "val_sbp_me": round(sbp_me, 3),
                "val_hr_r": round(hr_r, 4),
                "is_best": improved,
            }
            history.append(rec)
            mark = " *best*" if improved else ""
            print(
                f"  Ep {epoch:3d} | loss {tr_loss:7.2f} | val seg {sbp_rmse:.2f}/{dbp_rmse:.2f} (comb {seg_comb:.2f}) "
                f"| pat {pat_comb:.2f} | SBP ME {sbp_me:+.2f} | HR r {hr_r:.3f}{mark}"
            )
            if no_improve >= patience:
                print(f"  Early stop at epoch {epoch} (best epoch {best_epoch}, val pat RMSE {best_val_score:.2f}).")
                break

    summary = {
        "mode": mode,
        "out_ckpt": str(out_ckpt),
        "best_epoch": best_epoch,
        "best_val_pat_comb_rmse": round(best_val_score, 3),
        "n_train_rows": n_train,
        "n_vitaldb_rows": n_vdb_train,
        "n_val_rows": int(len(va_mimic["x21"])),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "hyperparameters": {
            "epochs": epochs, "batch_size": batch_size, "lr": lr, "dropout": dropout,
            "hr_weight": hr_weight, "rehearse_weight": rehearse_weight,
            "mimic_copies": mimic_copies, "vitaldb_copies": vitaldb_copies if mode == "mimic_plus_vitaldb" else 0,
            "seed": seed,
        },
        "history": history,
    }
    if history_json is not None:
        history_json.parent.mkdir(parents=True, exist_ok=True)
        history_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Train CardioSynx prior-aware model on real CalBased + VitalDB data.")
    ap.add_argument("--mode", choices=("mimic_only", "mimic_plus_vitaldb"), default="mimic_only")
    ap.add_argument("--vitaldb-train", default=str(ROOT / "data" / "external" / "vitaldb_train.npz"))
    ap.add_argument("--out", default=str(ROOT / "cardiosynx.ckpt"))
    ap.add_argument("--history-json", default=None)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hr-weight", type=float, default=1.0)
    ap.add_argument("--rehearse-weight", type=float, default=0.15)
    ap.add_argument("--mimic-copies", type=int, default=2)
    ap.add_argument("--vitaldb-copies", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_prior_aware(
        mode=args.mode,
        vitaldb_train_path=Path(args.vitaldb_train),
        out_ckpt=Path(args.out),
        history_json=Path(args.history_json) if args.history_json else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hr_weight=args.hr_weight,
        rehearse_weight=args.rehearse_weight,
        mimic_copies=args.mimic_copies,
        vitaldb_copies=args.vitaldb_copies,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
