"""
CardioTwin Plan B -- Step 2: train the backbone.

ECG+PPG -> theta=[R,C,HR,SV] -> frozen physics surrogate phi_M -> [SBP,DBP,MAP,PP]
The SBP/DBP output is compared to each real segment's labeled SBP/DBP.

Two-step design is unchanged (phi_M is frozen). New here:
  1. Trains on ALL quality-passing segments per patient (~30x more data).
  2. Per-segment DC removal + global-train scale normalization, instead of
     per-segment z-scoring -- preserves relative amplitude, which carries
     some BP signal.
  3. HR-anchor loss: the backbone's HR output is also supervised against the
     directly measurable R-peak HR of the same ECG. HR is NOT a hidden
     parameter, so this is a legitimate extra supervision signal that stops
     the backbone collapsing to a constant theta. With HR pinned and SBP/DBP
     supervised through phi_M, the unobserved R/C/SV combination is held
     down by the physics equations instead of floating free.
  4. Minibatched Adam, best-checkpoint-by-val, and a final unbiased TEST
     evaluation (val is used for checkpoint selection, so test is the real
     number).

Usage:
    python train_part_two.py                 # normal training
    python train_part_two.py --control abp   # diagnostic: feed ABP instead of ECG/PPG
"""

import argparse
import numpy as np
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor

from physiology.numerical_windkessel import C_RANGE, HR_RANGE, R_RANGE, SV_RANGE
from training.models import DATA_DIR, Backbone, SurrogateNet

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_seed(0)


def load_arrays(split):
    npz = np.load(f"{DATA_DIR}/{split}.npz")
    return (np.array(npz["ecg"], dtype=np.float32),
            np.array(npz["ppg"], dtype=np.float32),
            np.array(npz["abp"], dtype=np.float32),
            np.array(npz["labels"][:, :2], dtype=np.float32),
            np.array(npz["hr"], dtype=np.float32),
            npz["patient_ids"])


def dc_remove(x):
    return x - x.mean(axis=1, keepdims=True)


def decimate(x, factor):
    """Anti-aliased integer downsampling by mean-pooling over `factor` samples."""
    if factor <= 1:
        return x
    n, L = x.shape
    L2 = (L // factor) * factor
    return x[:, :L2].reshape(n, L2 // factor, factor).mean(axis=2)


def make_inputs(ecg, ppg, abp, control, decimate_factor):
    """Build the (N,2,L) network input channels."""
    if control == "abp":
        ch0, ch1 = dc_remove(abp), dc_remove(abp)
    else:
        ch0, ch1 = dc_remove(ecg), dc_remove(ppg)
    return decimate(ch0, decimate_factor), decimate(ch1, decimate_factor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", choices=["none", "abp"], default="none",
                    help="'abp' feeds the (otherwise unseen) ABP waveform as input; "
                         "a diagnostic that should crush val RMSE if training is sound.")
    ap.add_argument("--hr-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=20, help="early-stop patience (eval intervals)")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--decimate", type=int, default=5,
                    help="anti-aliased downsampling factor (125/decimate Hz)")
    args = ap.parse_args()

    norm = np.load("./phi_M_norm_stats.npz")
    theta_mean, theta_std = Tensor(norm["theta_mean"], ms.float32), Tensor(norm["theta_std"], ms.float32)
    xbar_mean, xbar_std = Tensor(norm["xbar_mean"], ms.float32), Tensor(norm["xbar_std"], ms.float32)

    phi_M = SurrogateNet()
    ms.load_checkpoint("./phi_M_surrogate.ckpt", phi_M)
    for p in phi_M.trainable_params():
        p.requires_grad = False
    phi_M.set_train(False)

    ecg_t, ppg_t, abp_t, y_t, hr_t, ids_t = load_arrays("train")
    ecg_v, ppg_v, abp_v, y_v, hr_v, ids_v = load_arrays("val")
    ecg_e, ppg_e, abp_e, y_e, hr_e, ids_e = load_arrays("test")

    c0t, c1t = make_inputs(ecg_t, ppg_t, abp_t, args.control, args.decimate)
    c0v, c1v = make_inputs(ecg_v, ppg_v, abp_v, args.control, args.decimate)
    c0e, c1e = make_inputs(ecg_e, ppg_e, abp_e, args.control, args.decimate)

    # Global per-channel scale from TRAIN only (preserves relative amplitude).
    scale0 = c0t.std() + 1e-6
    scale1 = c1t.std() + 1e-6
    np.savez("./cnn_preprocess_scales.npz", scale0=np.float32(scale0),
             scale1=np.float32(scale1))
    x_t = np.stack([c0t / scale0, c1t / scale1], axis=1).astype(np.float32)
    x_v = np.stack([c0v / scale0, c1v / scale1], axis=1).astype(np.float32)
    x_e = np.stack([c0e / scale0, c1e / scale1], axis=1).astype(np.float32)

    n = len(x_t)
    print(f"Control: {args.control} | train segments: {n} | val: {len(x_v)} | test: {len(x_e)}")
    print(f"Input length after decimate x{args.decimate}: {x_t.shape[2]} samples "
          f"({125 // args.decimate} Hz)")
    print(f"Global scales -> ch0 {scale0:.3f}, ch1 {scale1:.3f}\n")

    # Baselines: predict the train-mean SBP/DBP for everyone.
    bm = y_t.mean(0)
    def baseline_rmse(y):
        return float(np.sqrt(np.mean((np.tile(bm, (len(y), 1)) - y) ** 2)))
    def patient_baseline(y, ids):
        pm = {}
        for i, pid in enumerate(ids):
            pm.setdefault(pid, []).append(i)
        py = np.array([y[ix].mean(0) for ix in pm.values()])
        return float(np.sqrt(np.mean((np.tile(bm, (len(py), 1)) - py) ** 2)))
    print(f"Baseline (train-mean) val seg RMSE = {baseline_rmse(y_v):.2f} mmHg | "
          f"patient RMSE = {patient_baseline(y_v, ids_v):.2f} mmHg\n")

    backbone = Backbone(dropout=args.dropout)
    opt = nn.Adam(backbone.trainable_params(), learning_rate=args.lr, weight_decay=1e-4)

    def loss_fn(x, y, hr):
        theta = backbone(x)
        theta_n = (theta - theta_mean) / theta_std
        xbar = phi_M(theta_n) * xbar_std + xbar_mean
        sbp_dbp_loss = ops.reduce_mean(ops.square(xbar[:, :2] - y))
        hr_loss = ops.reduce_mean(ops.square(theta[:, 2:3] - hr[:, None]))
        return sbp_dbp_loss + args.hr_weight * hr_loss, sbp_dbp_loss, hr_loss

    grad_fn = ops.value_and_grad(loss_fn, None, opt.parameters)

    def evaluate(x, y, hr, ids, batch=512):
        backbone.set_train(False)
        preds, hpreds = [], []
        for s in range(0, len(x), batch):
            e = min(s + batch, len(x))
            theta = backbone(Tensor(x[s:e], ms.float32)).asnumpy()
            theta_n = (theta - norm["theta_mean"]) / norm["theta_std"]
            xbar = phi_M(Tensor(theta_n, ms.float32)).asnumpy() * norm["xbar_std"] + norm["xbar_mean"]
            preds.append(xbar[:, :2])
            hpreds.append(theta[:, 2])
        backbone.set_train(True)
        pred = np.concatenate(preds, 0)
        hr_pred = np.concatenate(hpreds, 0)
        rmse = np.sqrt(np.mean((pred - y) ** 2, axis=0))
        # patient-level: average a patient's segment predictions, compare to mean label
        pm = {}
        for i, pid in enumerate(ids):
            pm.setdefault(pid, []).append(i)
        pp = np.array([pred[ix].mean(0) for ix in pm.values()])
        py = np.array([y[ix].mean(0) for ix in pm.values()])
        prmse = np.sqrt(np.mean((pp - py) ** 2, axis=0))
        hr_corr = np.corrcoef(hr_pred, hr)[0, 1] if len(hr) > 1 else 0.0
        return pred, rmse, prmse, hr_corr

    rng = np.random.RandomState(0)
    best_val = float('inf')
    best_epoch = 0
    intervals_no_improve = 0
    for epoch in range(1, args.epochs + 1):
        backbone.set_train(True)
        order = rng.permutation(n)
        running, nb = 0.0, 0
        for s in range(0, n, args.batch_size):
            ix = order[s:s + args.batch_size]
            (loss, _, _), grads = grad_fn(
                Tensor(x_t[ix], ms.float32),
                Tensor(y_t[ix], ms.float32),
                Tensor(hr_t[ix], ms.float32))
            opt(grads)
            running += float(loss.asnumpy())
            nb += 1

        if epoch % args.eval_every == 0 or epoch == 1:
            _, rmse, prmse, hr_corr = evaluate(x_v, y_v, hr_v, ids_v)
            val_comb = float(np.sqrt(np.mean(rmse ** 2)))
            pval_comb = float(np.sqrt(np.mean(prmse ** 2)))
            flag = ""
            if val_comb < best_val:
                best_val, best_epoch = val_comb, epoch
                intervals_no_improve = 0
                ms.save_checkpoint(backbone, f"./backbone_best{'_abpctrl' if args.control == 'abp' else ''}.ckpt")
                flag = " *best*"
            else:
                intervals_no_improve += 1
            print(f"Epoch [{epoch:3d}] train loss {running / max(nb, 1):.4f} | "
                  f"val seg RMSE SBP {rmse[0]:.2f} DBP {rmse[1]:.2f} comb {val_comb:.2f} | "
                  f"patient comb {pval_comb:.2f} | HR corr {hr_corr:.3f}{flag}")
            if intervals_no_improve >= args.patience:
                print(f"Early stop at epoch {epoch} (no val improvement for "
                      f"{args.patience} eval intervals).")
                break

    b_val = np.sqrt(np.mean((np.tile(bm, (len(y_v), 1)) - y_v) ** 2, axis=0))
    print(f"\nBest held-out val combined RMSE: {best_val:.2f} mmHg (epoch {best_epoch})")
    print(f"Baseline (train-mean) val SBP {b_val[0]:.2f} DBP {b_val[1]:.2f} comb {np.sqrt(np.mean(b_val**2)):.2f}")

    # Reload best checkpoint for an unbiased TEST evaluation
    ckpt = f"./backbone_best{'_abpctrl' if args.control == 'abp' else ''}.ckpt"
    ms.load_checkpoint(ckpt, backbone)
    _, rmse_v, prmse_v, hc_v = evaluate(x_v, y_v, hr_v, ids_v)
    _, rmse_e, prmse_e, hc_e = evaluate(x_e, y_e, hr_e, ids_e)
    print("\n== Final (best checkpoint) ==")
    print(f"VAL  segment   SBP {rmse_v[0]:.2f} DBP {rmse_v[1]:.2f} comb {np.sqrt(np.mean(rmse_v**2)):.2f} | "
          f"patient comb {np.sqrt(np.mean(prmse_v**2)):.2f} | HR corr {hc_v:.3f}")
    print(f"TEST segment   SBP {rmse_e[0]:.2f} DBP {rmse_e[1]:.2f} comb {np.sqrt(np.mean(rmse_e**2)):.2f} | "
          f"patient comb {np.sqrt(np.mean(prmse_e**2)):.2f} | HR corr {hc_e:.3f}")
    b_seg = np.sqrt(np.mean((np.tile(bm, (len(y_e), 1)) - y_e) ** 2, axis=0))
    print(f"TEST baseline  SBP {b_seg[0]:.2f} DBP {b_seg[1]:.2f} comb {np.sqrt(np.mean(b_seg**2)):.2f}")
    if args.control == "none":
        print("\nSaved best checkpoint: ./backbone_best.ckpt")


if __name__ == "__main__":
    main()