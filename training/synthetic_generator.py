"""
CardioTwin Plan B -- Step 1: Synthetic dataset for the physics surrogate.

Generates many (theta -> x_bar) pairs by running the KNOWN forward
Windkessel model, where:
  theta  = [R, C, HR, StrokeVolume]   -- the hidden parameters we want a
                                          later network to recover
  x_bar  = [SBP, DBP, MAP, PulsePressure] -- "bridge variables": readable
                                          both from this simulation AND
                                          from a real patient's cuff/ABP
                                          reading, which is what makes
                                          them usable to train against
                                          real MIMIC-BP labels later.

This dataset trains phi_M: theta -> x_bar (the frozen physics surrogate).
It intentionally contains NO sensor noise -- these are exact physics
labels, not a stand-in for a real waveform.
"""

import numpy as np

# The formal 0D lumped model lives in one place. These imports re-export
# the ranges and constants plus the canonical solver so this Step-1
# generator and every downstream consumer share identical physics.
from physiology.numerical_windkessel import (
    C_RANGE,
    DISCARD_CYCLES,
    DT,
    EJECTION_FRAC,
    HR_RANGE,
    N_CYCLES,
    P_INITIAL,
    PLAUSIBLE_DBP,
    PLAUSIBLE_SBP,
    R_RANGE,
    SV_RANGE,
    is_plausible,
    simulate,
)


def sample_theta(rng, n):
    """n independent draws of [R, C, HR, SV], each uniform over its own range."""
    R = rng.uniform(*R_RANGE, size=n)
    C = rng.uniform(*C_RANGE, size=n)
    HR = rng.uniform(*HR_RANGE, size=n)
    SV = rng.uniform(*SV_RANGE, size=n)
    return np.stack([R, C, HR, SV], axis=1).astype(np.float32)


def simulate_one(R, C, HR, SV):
    """
    Forward-solve the Windkessel ODE for one (R, C, HR, SV) combination
    and return steady-state bridge variables [SBP, DBP, MAP, PP].

    Thin wrapper over the canonical solver in
    physiology.numerical_windkessel.simulate.
    """
    return simulate(R, C, HR, SV)


def generate_dataset(n_samples=5000, seed=0, verbose=True, max_attempts_multiplier=5):
    """
    Generates n_samples ACCEPTED (theta, x_bar) pairs via rejection
    sampling: draw theta, simulate, keep only if the resulting SBP/DBP
    are within real human physiological bounds. Corner-case combinations
    of individually-realistic parameters that nonetheless produce an
    impossible outcome are discarded rather than kept in training data.
    """
    rng = np.random.RandomState(seed)
    theta_kept, x_bar_kept = [], []
    n_rejected = 0
    max_attempts = n_samples * max_attempts_multiplier

    attempts = 0
    while len(theta_kept) < n_samples and attempts < max_attempts:
        batch_theta = sample_theta(rng, min(500, n_samples - len(theta_kept)))
        for R, C, HR, SV in batch_theta:
            attempts += 1
            xb = simulate_one(R, C, HR, SV)
            sbp, dbp = xb[0], xb[1]
            if PLAUSIBLE_SBP[0] <= sbp <= PLAUSIBLE_SBP[1] and PLAUSIBLE_DBP[0] <= dbp <= PLAUSIBLE_DBP[1]:
                theta_kept.append([R, C, HR, SV])
                x_bar_kept.append(xb)
            else:
                n_rejected += 1
            if verbose and len(theta_kept) % 500 == 0 and len(theta_kept) > 0:
                print(f"  Accepted {len(theta_kept)}/{n_samples} (rejected {n_rejected} implausible so far)")
            if len(theta_kept) >= n_samples:
                break

    theta = np.array(theta_kept, dtype=np.float32)
    x_bar = np.array(x_bar_kept, dtype=np.float32)

    if verbose:
        reject_rate = n_rejected / max(1, attempts) * 100
        print(f"\nRejection sampling: {n_rejected} implausible combinations discarded "
              f"({reject_rate:.1f}% of attempts) to reach {len(theta)} accepted samples.")
        print("Dataset summary:")
        print(f"  theta columns: R, C, HR, SV")
        print(f"  theta ranges achieved: "
              f"R[{theta[:,0].min():.2f},{theta[:,0].max():.2f}] "
              f"C[{theta[:,1].min():.2f},{theta[:,1].max():.2f}] "
              f"HR[{theta[:,2].min():.1f},{theta[:,2].max():.1f}] "
              f"SV[{theta[:,3].min():.1f},{theta[:,3].max():.1f}]")
        print(f"  x_bar columns: SBP, DBP, MAP, PulsePressure")
        print(f"  SBP range: [{x_bar[:,0].min():.1f}, {x_bar[:,0].max():.1f}] mmHg")
        print(f"  DBP range: [{x_bar[:,1].min():.1f}, {x_bar[:,1].max():.1f}] mmHg")
        bad = np.sum(x_bar[:, 1] >= x_bar[:, 0])
        print(f"  Sanity check -- DBP >= SBP cases (should be 0): {bad}")

    return theta, x_bar


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="CardioTwin Step 1 data: generate synthetic "
                    "(theta, x_bar) pairs by forward-solving the Windkessel "
                    "ODE with physiological rejection sampling.")
    ap.add_argument("--n-samples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="./synthetic_theta_xbar_dataset.npz")
    args = ap.parse_args()
    print("Generating Step 1 synthetic dataset (theta -> bridge variables)...")
    theta, x_bar = generate_dataset(n_samples=args.n_samples, seed=args.seed)
    np.savez(args.out, theta=theta, x_bar=x_bar)
    print("\nSaved:", args.out)
    print("Columns -- theta: [R, C, HR, SV] | x_bar: [SBP, DBP, MAP, PulsePressure]")