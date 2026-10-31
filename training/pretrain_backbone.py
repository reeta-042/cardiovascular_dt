"""
CardioTwin -- Phase 1/0D: pretrain the feature backbone on synthetic data
where TRUE theta is known.

This is the Med-Real2Sim two-step fix for the R/C/SV collapse found by
synthetic_data_test.py:

  - On synthetic (features, theta_true) pairs, we *directly* supervise the
    backbone's theta output against the true R/C/HR/SV. Unlike the real
    MIMIC-BP loss, this gives explicit ground truth for the parameters the
    SBP/DBP-only loss never bothered to learn (R/C/SV are free to ride on
    HR's physics contribution without being identified individually).
  - The pretrained weights are then handed to training/train_sensor_model.py, which
    fine-tunes on the real SBP/DBP loss while a regularization loss discourages
    un-learning this synthetic sensitivity.

Normalization: features are Z-scored with the REAL MIMIC-BP train stats
(so the pretrained input distribution matches the fine-tune input). Theta
supervision uses per-parameter normalized MSE (each column scaled by its
plausible range). 2000 samples, CPU, under a minute.

Output: ./backbone_pretrained.ckpt  (and prints recovery correlations)
"""

import argparse
import numpy as np
import os

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor

from physiology.numerical_windkessel import C_RANGE, HR_RANGE, R_RANGE, SV_RANGE
from training.models import FeatureBackbone

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_seed(0)

RANGES = np.array([R_RANGE[1] - R_RANGE[0], C_RANGE[1] - C_RANGE[0],
                   HR_RANGE[1] - HR_RANGE[0], SV_RANGE[1] - SV_RANGE[0]],
                  dtype=np.float32)  # per-column normalization scale


def load_synthetic(path="./synthetic_wave_features.npz"):
    d = np.load(path)
    return (np.array(d["features"], dtype=np.float32),
            np.array(d["theta_true"], dtype=np.float32))


def load_real_stats(data_dir="./cardiotwin_population_data"):
    """Real train split feature mean/std -- reuse so pretrain matches fine-tune inputs."""
    npz = np.load(f"{data_dir}/train_features.npz")
    ft = np.array(npz["features"], dtype=np.float32)
    return ft.mean(0), ft.std(0) + 1e-6


_RANGES_T = Tensor(RANGES, ms.float32)


def per_param_mse(pred_theta, true_theta):
    """Normalized per-parameter MSE on physical theta values (range-equalized)."""
    err = (pred_theta - true_theta) / _RANGES_T
    return ops.reduce_mean(ops.square(err))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="./synthetic_wave_features.npz")
    ap.add_argument("--data-dir", default="./cardiotwin_population_data")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--out", default="./backbone_pretrained.ckpt")
    args = ap.parse_args()

    features, theta_true = load_synthetic(args.synth)
    fmean, fstd = load_real_stats(args.data_dir)
    x = (features - fmean) / fstd
    print(f"Synthetic pretraining data: {x.shape[0]} samples, in_dim={x.shape[1]}")
    print(f"Using REAL feature stats for Z-scoring (mean[0]={fmean[0]:.2f}, std[0]={fstd[0]:.2f})")

    rng = np.random.RandomState(0)
    idx = rng.permutation(len(x))
    n_val = int(len(x) * args.val_frac)
    x_v, t_v = x[idx[:n_val]], theta_true[idx[:n_val]]
    x_tr, t_tr = x[idx[n_val:]], theta_true[idx[n_val:]]
    print(f"  train {len(x_tr)} / val {len(x_v)}\n")

    backbone = FeatureBackbone(dropout=args.dropout)
    opt = nn.Adam(backbone.trainable_params(), learning_rate=args.lr, weight_decay=1e-4)

    def loss_fn(xb, tb):
        return per_param_mse(backbone(xb), tb)

    grad_fn = ops.value_and_grad(loss_fn, None, opt.parameters)

    def evaluate(xb, tb):
        backbone.set_train(False)
        pred = backbone(Tensor(xb, ms.float32)).asnumpy()
        backbone.set_train(True)
        mae = np.mean(np.abs(pred - tb), axis=0)
        corr = [np.corrcoef(pred[:, j], tb[:, j])[0, 1] for j in range(4)]
        return mae, corr

    labels = ["R", "C", "HR", "SV"]
    best_val, best_epoch, no_improve = float('inf'), 0, 0
    for epoch in range(1, args.epochs + 1):
        backbone.set_train(True)
        order = rng.permutation(len(x_tr))
        for s in range(0, len(x_tr), args.batch_size):
            ix = order[s:s + args.batch_size]
            _, grads = grad_fn(Tensor(x_tr[ix], ms.float32), Tensor(t_tr[ix], ms.float32))
            opt(grads)
        if epoch % 10 == 0 or epoch == 1:
            mae, corr = evaluate(x_v, t_v)
            val_loss = float(np.sqrt(np.mean(np.square(np.array(mae) / RANGES))))
            flag = ""
            if val_loss < best_val:
                best_val, best_epoch, no_improve = val_loss, epoch, 0
                ms.save_checkpoint(backbone, args.out)
                flag = " *best*"
            else:
                no_improve += 1
            print(f"Epoch [{epoch:3d}] val NFL {val_loss:.4f} | "
                  f"MAE R {mae[0]:.2f} C {mae[1]:.2f} HR {mae[2]:.1f} SV {mae[3]:.1f} | "
                  f"corr {' '.join(f'{c:.2f}' for c in corr)}{flag}")
            if no_improve >= args.patience:
                print(f"Early stop at epoch {epoch}.")
                break

    ms.load_checkpoint(args.out, backbone)
    print(f"\n== Pretrained backbone recovery on synthetic validation ==")
    print(f"  best NFL {best_val:.4f} @ epoch {best_epoch}")
    mae, corr = evaluate(x_v, t_v)
    for j, lbl in enumerate(labels):
        print(f"  {lbl:3s}: MAE={mae[j]:.3f} | correlation with truth={corr[j]:.3f}")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()