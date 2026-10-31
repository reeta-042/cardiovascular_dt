"""
CardioTwin Plan B -- Step 1: Train the physics surrogate phi_M.

phi_M: theta=[R,C,HR,SV] -> x_bar=[SBP,DBP,MAP,PulsePressure]

This is a small, low-capacity network (per Med-Real2Sim's design: the
"head" is deliberately simple, since it's just learning to imitate a
known deterministic ODE simulator, not to generalize across novel
physics). Once trained and validated here, its weights are FROZEN and
reused in Step 2 -- it never sees real patient data at all.
"""

import numpy as np
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor

from training.models import SurrogateNet

ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_seed(0)
np.random.seed(0)

THETA_NAMES = ["R", "C", "HR", "SV"]
XBAR_NAMES = ["SBP", "DBP", "MAP", "PulsePressure"]

# Accuracy gate: this is a clean regression on exact physics labels, not
# noisy real data -- the surrogate should get very close. A high error
# here means something is wrong with capacity/training, not "real-world
# messiness", and must be fixed before Step 2 is built on top of it.
MAE_GATE_MMHG = 1.5


def normalize(x, mean, std):
    return (x - mean) / std


def denormalize(x_norm, mean, std):
    return x_norm * std + mean


def train_surrogate(theta, x_bar, val_frac=0.1, epochs=4000, verbose=True):
    n = theta.shape[0]
    idx = np.random.RandomState(0).permutation(n)
    n_val = int(n * val_frac)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    theta_train, x_bar_train = theta[train_idx], x_bar[train_idx]
    theta_val, x_bar_val = theta[val_idx], x_bar[val_idx]

    # Normalization stats computed from TRAIN split only, reused for val
    # and later saved for Step 2 -- never fit stats on val/test data.
    theta_mean, theta_std = theta_train.mean(0), theta_train.std(0)
    xbar_mean, xbar_std = x_bar_train.mean(0), x_bar_train.std(0)

    theta_train_n = normalize(theta_train, theta_mean, theta_std)
    xbar_train_n = normalize(x_bar_train, xbar_mean, xbar_std)
    theta_val_n = normalize(theta_val, theta_mean, theta_std)

    t_train_t = Tensor(theta_train_n, ms.float32)
    x_train_t = Tensor(xbar_train_n, ms.float32)
    t_val_t = Tensor(theta_val_n, ms.float32)

    net = SurrogateNet()
    opt = nn.Adam(net.trainable_params(), learning_rate=0.003)

    def loss_fn():
        pred = net(t_train_t)
        return ops.reduce_mean(ops.square(pred - x_train_t))

    grad_fn = ops.value_and_grad(loss_fn, None, opt.parameters)

    for epoch in range(1, epochs + 1):
        loss_val, grads = grad_fn()
        opt(grads)
        if verbose and (epoch % 1000 == 0 or epoch == 1):
            print(f"  Epoch [{epoch:4d}] | train loss (normalized): {float(loss_val.asnumpy()):.6f}")

    # --- Validation: real mmHg error on held-out synthetic patients ---
    pred_val_n = net(t_val_t).asnumpy()
    pred_val = denormalize(pred_val_n, xbar_mean, xbar_std)
    mae_per_var = np.mean(np.abs(pred_val - x_bar_val), axis=0)

    print("\nHeld-out validation MAE (mmHg):")
    for name, mae in zip(XBAR_NAMES, mae_per_var):
        print(f"  {name:16s}: {mae:.3f}")

    sbp_dbp_mae = float(np.mean(mae_per_var[:2]))  # SBP, DBP are what matters for Step 2
    if sbp_dbp_mae > MAE_GATE_MMHG:
        raise RuntimeError(
            f"Surrogate SBP/DBP validation MAE ({sbp_dbp_mae:.2f} mmHg) exceeds the "
            f"{MAE_GATE_MMHG} mmHg gate. This is a clean regression on exact physics "
            f"labels -- this error should be small. Increase capacity/epochs, or check "
            f"the synthetic dataset for bad samples, before proceeding to Step 2."
        )
    print(f"\nPASSED: SBP/DBP MAE ({sbp_dbp_mae:.2f} mmHg) is within the {MAE_GATE_MMHG} mmHg gate.")

    return net, {
        "theta_mean": theta_mean, "theta_std": theta_std,
        "xbar_mean": xbar_mean, "xbar_std": xbar_std,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="CardioTwin Step 1: train the physics surrogate phi_M "
                    "(theta -> bridge variables) on synthetic Windkessel data. "
                    "Frozen forever; gate: SBP/DBP val MAE < 1.5 mmHg.")
    ap.add_argument("--data", default="./synthetic_theta_xbar_dataset.npz")
    args = ap.parse_args()
    data = np.load(args.data)
    theta, x_bar = data["theta"], data["x_bar"]
    print(f"Loaded {len(theta)} synthetic samples.\n")

    print("Training physics surrogate phi_M: [R,C,HR,SV] -> [SBP,DBP,MAP,PP]...")
    net, norm_stats = train_surrogate(theta, x_bar)

    # Freeze and save
    for p in net.trainable_params():
        p.requires_grad = False
    ms.save_checkpoint(net, "./phi_M_surrogate.ckpt")
    np.savez("./phi_M_norm_stats.npz", **norm_stats)
    print("\nSaved frozen surrogate: ./phi_M_surrogate.ckpt")
    print("Saved normalization stats: ./phi_M_norm_stats.npz")
    print("\nphi_M is now frozen. Step 2 will load these and never update them again.")