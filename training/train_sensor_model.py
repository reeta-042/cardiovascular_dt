"""
CardioTwin Plan B -- Step 2 (feature route): train a small MLP backbone
on hand-crafted physiological features instead of raw waveforms.

Far cheaper than the raw-waveform CNN (fits the ESP32-class deployment
target and trains on CPU in seconds), and uses the same two-step design:
features -> theta=[R,C,HR,SV] -> frozen phi_M -> [SBP,DBP], plus the same
HR-anchor loss against the measured R-peak HR.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor

from physiology.numerical_windkessel import C_RANGE, HR_RANGE, R_RANGE, SV_RANGE
from training.models import (
    DATA_DIR,
    IN_DIM,
    THETA_RANGES,
    FeatureBackbone,
    SurrogateNet,
    _RANGES_T,
)

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_seed(0)


def load_features(split, mean=None, std=None):
    npz = np.load(f"{DATA_DIR}/{split}_features.npz")
    feats = np.array(npz["features"], dtype=np.float32)
    labels = np.array(npz["labels"][:, :2], dtype=np.float32)
    hr = np.array(npz["hr"], dtype=np.float32)
    ids = npz["patient_ids"]
    if mean is None:
        mean, std = feats.mean(0), feats.std(0) + 1e-6
    return np.clip((feats - mean) / std, -5.0, 5.0), labels, hr, ids, mean, std


def _bp_band_weights(sbp: np.ndarray, strength: float = 0.0,
                     max_weight: float = 2.5) -> np.ndarray:
    """Optional gentle inverse-frequency weighting across AHA systolic bands."""
    if strength <= 0.0:
        return np.ones(len(sbp), dtype=np.float32)
    edges = np.array([90.0, 120.0, 130.0, 140.0])
    bands = np.digitize(sbp, edges)
    w = np.ones(len(sbp), dtype=np.float32)
    counts = np.bincount(bands, minlength=5).astype(np.float64)
    total = float(len(sbp))
    for b in range(5):
        if counts[b] > 0:
            raw = (total / (5.0 * counts[b])) ** strength
            w[bands == b] = float(np.clip(raw, 0.65, max_weight))
    w /= float(np.mean(w))
    return w


def theta_loss(a, b):
    """Range-equalized per-parameter MSE between two theta tensors."""
    err = (a - b) / _RANGES_T
    return ops.reduce_mean(ops.square(err))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hr-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--init-from", default=None,
                    help="checkpoint to init weights from (e.g. backbone_pretrained.ckpt)")
    ap.add_argument("--reg-lambda", type=float, default=0.0,
                    help="weight of the pull-toward-pretrained theta loss during fine-tune")
    ap.add_argument("--rehearse", type=int, default=0,
                    help="synthetic batches per epoch (direct true-theta supervision)")
    ap.add_argument("--rehearse-lambda", type=float, default=5.0,
                    help="loss weight on rehearse batches")
    ap.add_argument("--rehearse-decay", type=float, default=1.0,
                    help="per-epoch multiplier on the rehearse weight < 1 anneals it")
    ap.add_argument("--rehearse-floor", type=float, default=0.0,
                    help="floor on the rehearse weight during annealing")
    ap.add_argument("--band-weight", type=float, default=0.0,
                    help="inverse-frequency exponent for AHA systolic BP bands (0=off, e.g. 0.45)")
    ap.add_argument("--huber-delta", type=float, default=0.0,
                    help="if >0, blend 50%% MSE + 50%% Huber loss at this mmHg delta")
    ap.add_argument("--gain-jitter", action="store_true",
                    help="randomize raw amplitude-gain features (PPG_std, ECG_std, ECG_range) during training for cross-device portability")
    ap.add_argument("--history-json", default=None,
                    help="optional path to write epoch-by-epoch training history JSON")
    ap.add_argument("--out", default="./cardiosynx_sensor.ckpt",
                    help="checkpoint output path for the best-epoch weights")
    args = ap.parse_args()

    norm = np.load("./phi_M_norm_stats.npz")
    theta_mean, theta_std = Tensor(norm["theta_mean"], ms.float32), Tensor(norm["theta_std"], ms.float32)
    xbar_mean, xbar_std = Tensor(norm["xbar_mean"], ms.float32), Tensor(norm["xbar_std"], ms.float32)

    phi_M = SurrogateNet()
    ms.load_checkpoint("./phi_M_surrogate.ckpt", phi_M)
    for p in phi_M.trainable_params():
        p.requires_grad = False
    phi_M.set_train(False)

    x_t, y_t, hr_t, ids_t, mean, std = load_features("train")
    x_v, y_v, hr_v, ids_v, _, _ = load_features("val", mean, std)
    x_e, y_e, hr_e, ids_e, _, _ = load_features("test", mean, std)
    n = len(x_t)
    print(f"Features: {n} train / {len(x_v)} val / {len(x_e)} test segments, in_dim={x_t.shape[1]}")

    bm = y_t.mean(0)
    def baseline(y):
        return float(np.sqrt(np.mean((np.tile(bm, (len(y), 1)) - y) ** 2)))
    def patient_agg(pred, ids):
        pm = {}
        for i, pid in enumerate(ids):
            pm.setdefault(pid, []).append(i)
        return np.array([pred[ix].mean(0) for ix in pm.values()]), [ids[ix[0]] for ix in pm.values()]
    def patient_baseline(y, ids):
        pm = {}
        for i, pid in enumerate(ids):
            pm.setdefault(pid, []).append(i)
        py = np.array([y[ix].mean(0) for ix in pm.values()])
        return float(np.sqrt(np.mean((np.tile(bm, (len(py), 1)) - py) ** 2)))
    print(f"Baseline val seg {baseline(y_v):.2f} | patient {patient_baseline(y_v, ids_v):.2f}\n")

    backbone = FeatureBackbone(dropout=args.dropout)
    if args.init_from:
        ms.load_checkpoint(args.init_from, backbone)
        print(f"Initialized backbone from {args.init_from}")

    backbone_ref = None
    if args.reg_lambda > 0 and args.init_from:
        backbone_ref = FeatureBackbone(dropout=args.dropout)
        ms.load_checkpoint(args.init_from, backbone_ref)
        for p in backbone_ref.trainable_params():
            p.requires_grad = False
        backbone_ref.set_train(False)
        print(f"Regularized toward pretrained theta (lambda={args.reg_lambda})")

    synth_x, synth_t = None, None
    if args.rehearse > 0:
        d = np.load("./synthetic_wave_features.npz")
        synth_x = np.clip((np.array(d["features"], dtype=np.float32) - mean) / std, -5.0, 5.0)
        synth_t = np.array(d["theta_true"], dtype=np.float32)
        print(f"Rehearsing {args.rehearse} synth batches/epoch "
              f"(lambda={args.rehearse_lambda}) on {len(synth_x)} synthetic samples")

    opt = nn.Adam(backbone.trainable_params(), learning_rate=args.lr, weight_decay=1e-4)
    sample_weights = _bp_band_weights(y_t[:, 0], strength=args.band_weight)

    def loss_fn(x, y, hr, wb):
        theta = backbone(x)
        theta_n = (theta - theta_mean) / theta_std
        xbar = phi_M(theta_n) * xbar_std + xbar_mean
        diff = xbar[:, :2] - y
        if args.huber_delta > 0.0:
            ad = ops.abs(diff)
            quad = ops.minimum(ad, args.huber_delta)
            huber = 0.5 * ops.square(quad) + args.huber_delta * (ad - quad)
            per_row = 0.5 * ops.reduce_mean(ops.square(diff), axis=1) + 0.5 * ops.reduce_mean(huber, axis=1)
        else:
            per_row = ops.reduce_mean(ops.square(diff), axis=1)
        sbp_dbp = ops.reduce_mean(per_row * wb)
        hr_loss = ops.reduce_mean(ops.square(theta[:, 2:3] - hr[:, None]))
        total = sbp_dbp + args.hr_weight * hr_loss
        if backbone_ref is not None:
            theta_ref = backbone_ref(x)
            total = total + args.reg_lambda * theta_loss(theta, theta_ref)
        return total

    grad_fn = ops.value_and_grad(loss_fn, None, opt.parameters)

    synth_grad_fn = None
    # floor on the annealed rehearse weight so late-epoch structure is retained
    rehearse_scale = max(args.rehearse_lambda, args.rehearse_floor)
    if synth_x is not None:
        def synth_loss_fn(xb, tb):
            theta = backbone(xb)
            return rehearse_scale * theta_loss(theta, tb)
        synth_grad_fn = ops.value_and_grad(synth_loss_fn, None, opt.parameters)

    def evaluate(x, y, hr, ids):
        backbone.set_train(False)
        theta = backbone(Tensor(x, ms.float32)).asnumpy()
        theta_n = (theta - norm["theta_mean"]) / norm["theta_std"]
        xbar = phi_M(Tensor(theta_n, ms.float32)).asnumpy() * norm["xbar_std"] + norm["xbar_mean"]
        backbone.set_train(True)
        pred = xbar[:, :2]
        rmse = np.sqrt(np.mean((pred - y) ** 2, axis=0))
        pp, _ = patient_agg(pred, ids)
        py, _ = patient_agg(y, ids)
        prmse = np.sqrt(np.mean((pp - py) ** 2, axis=0))
        hr_corr = np.corrcoef(theta[:, 2], hr)[0, 1]
        return rmse, prmse, hr_corr

    rng = np.random.RandomState(0)
    best_val, best_epoch, no_improve = float('inf'), 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        backbone.set_train(True)
        order = rng.permutation(n)
        ep_losses = []
        for s in range(0, n, args.batch_size):
            ix = order[s:s + args.batch_size]
            xb_np = x_t[ix].copy()
            if args.gain_jitter:
                # Randomize raw ADC-gain features (PPG_std=4, ECG_std=10, ECG_range=11)
                # so the model relies on gain-invariant timing/morphology across monitors & ESP32.
                mask = rng.rand(len(xb_np)) < 0.65
                if np.any(mask):
                    xb_np[mask, 4] = rng.uniform(-2.0, 5.0, size=int(mask.sum())).astype(np.float32)
                    xb_np[mask, 10] = rng.uniform(-2.0, 4.0, size=int(mask.sum())).astype(np.float32)
                    xb_np[mask, 11] = rng.uniform(-2.0, 4.0, size=int(mask.sum())).astype(np.float32)
            lv, grads = grad_fn(
                Tensor(xb_np, ms.float32), Tensor(y_t[ix], ms.float32),
                Tensor(hr_t[ix], ms.float32), Tensor(sample_weights[ix], ms.float32),
            )
            opt(grads)
            ep_losses.append(float(lv.asnumpy()))
        for _ in range(args.rehearse):
            six = rng.randint(0, len(synth_x), size=args.batch_size)
            _, sgrads = synth_grad_fn(Tensor(synth_x[six], ms.float32),
                                      Tensor(synth_t[six], ms.float32))
            opt(sgrads)
        rehearse_scale *= args.rehearse_decay
        if args.rehearse_floor > 0 and rehearse_scale < args.rehearse_floor:
            rehearse_scale = args.rehearse_floor
        if epoch % 10 == 0 or epoch == 1:
            rmse, prmse, hc = evaluate(x_v, y_v, hr_v, ids_v)
            comb = float(np.sqrt(np.mean(rmse ** 2)))
            pcomb = float(np.sqrt(np.mean(prmse ** 2)))
            flag = ""
            is_best = comb < best_val
            if is_best:
                best_val, best_epoch, no_improve = comb, epoch, 0
                ms.save_checkpoint(backbone, args.out)
                flag = " *best*"
            else:
                no_improve += 1
            history.append({
                "epoch": epoch,
                "train_loss": round(float(np.mean(ep_losses)), 4),
                "val_sbp_rmse": round(float(rmse[0]), 3),
                "val_dbp_rmse": round(float(rmse[1]), 3),
                "val_seg_comb_rmse": round(comb, 3),
                "val_pat_comb_rmse": round(pcomb, 3),
                "val_hr_r": round(float(hc), 4),
                "is_best": is_best,
            })
            print(f"Epoch [{epoch:3d}] val seg SBP {rmse[0]:.2f} DBP {rmse[1]:.2f} comb {comb:.2f} | "
                  f"patient comb {pcomb:.2f} | HR corr {hc:.3f}{flag}")
            if no_improve >= args.patience:
                print(f"Early stop at epoch {epoch}.")
                break

    if args.history_json:
        hp = Path(args.history_json)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(json.dumps({
            "best_epoch": best_epoch,
            "best_val_seg_comb_rmse": round(best_val, 3),
            "args": vars(args),
            "history": history,
        }, indent=2) + "\n", encoding="utf-8")

    ms.load_checkpoint(args.out, backbone)
    print(f"\n== Final (best checkpoint, epoch {best_epoch}) ==")
    for name, (x, y, hr, ids) in [("VAL", (x_v, y_v, hr_v, ids_v)), ("TEST", (x_e, y_e, hr_e, ids_e))]:
        rmse, prmse, hc = evaluate(x, y, hr, ids)
        print(f"{name:4s} seg SBP {rmse[0]:.2f} DBP {rmse[1]:.2f} comb {np.sqrt(np.mean(rmse**2)):.2f} | "
              f"patient comb {np.sqrt(np.mean(prmse**2)):.2f} | HR corr {hc:.3f} | "
              f"baseline seg {baseline(y):.2f} / patient {patient_baseline(y, ids):.2f}")


if __name__ == "__main__":
    main()