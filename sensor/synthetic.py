"""
CardioTwin -- Phase 1/0D: synthetic (features, theta_true) waveform dataset for
backbone PRETRAINING.

Why it exists: the Step 2 backbone was only ever trained on a real SBP/DBP
loss. On synthetic data with KNOWN true theta, it recovers HR (which is
anchored to a measurable value) but collapses R/C/SV to near-constant
averages (correlations ~0). The fix, per Med-Real2Sim's two-step spirit, is
to PRETRAIN the backbone directly on (features -> true theta), where real
ground truth for R/C/SV genuinely exists, then fine-tune on the real
SBP/DBP loss.

So this generator produces synthetic ECG + PPG waveforms from a KNOWN
theta=[R,C,HR,SV], applies the exact same `extract_features_one` pipeline
used on real data, and stores (features, theta_true). The PPG shape is
genuinely tied to true R/C through the real Windkessel P(t) simulator
(physiology.numerical_windkessel.simulate_to_trace). PTT is linked to C via
a simple, explicit,
monotonic assumption -- NOT derived from real physiology literature; it only
exists so the pretraining signal is self-consistent. The assumption's
DIRECTION matches real physiology (stiffer/lower C -> faster wave -> shorter
PTT). Treat everything this trains as "the model learns a consistent
PPG<->theta mapping", not proof of real-world physiological identity for
R/C/SV.

Output: ./synthetic_wave_features.npz  (features, theta_true)
"""

import numpy as np

from physiology.numerical_windkessel import (
    C_RANGE,
    HR_RANGE,
    R_RANGE,
    SV_RANGE,
    simulate_to_trace,
)
from sensor.feature_extraction import extract_features_one

FS = 125
SEG_SAMPLES = 30 * FS
N_CYCLES = 18
DISCARD_CYCLES = 8
DT = 0.004

# PTT <-> C mapping assumption. PHYSIOLOGY: stiffer arteries (lower C) have
# faster wave speed -> shorter PTT; compliant arteries (higher C) -> longer
# PTT. The delay is measured ECG R-peak -> PPG arrival.
C_REF_RANGE = (0.30, 2.00)
PTT_RANGE_SEC = (0.15, 0.35)  # low C (stiff) -> short PTT; high C -> long PTT


def sample_theta(n, seed=0):
    rng = np.random.RandomState(seed)
    R = rng.uniform(*R_RANGE, n)
    C = rng.uniform(*C_RANGE, n)
    HR = rng.uniform(*HR_RANGE, n)
    SV = rng.uniform(*SV_RANGE, n)
    return np.stack([R, C, HR, SV], axis=1).astype(np.float32)


def build_synthetic_ecg_ppg(R, C, HR, SV, seed=0):
    """Synthetic 30s ECG + PPG driven by the real Windkessel P(t) waveform.

    Returns (ecg, ppg, true_ptt). The PPG pulse is the Windkessel P(t)
    shifted by a C-dependent true PTT, then min-max normalized -- so PPG
    morphology genuinely encodes R/C (shape) and C (timing). ECG is a
    clean spike train at the true HR with a small jitter. This is the same
    generator used by synthetic_data_test.py (recovery check).
    """
    rng = np.random.RandomState(seed)
    t_p, P_steady, _, period = simulate_to_trace(R, C, HR, SV)

    t_out = np.arange(SEG_SAMPLES) / FS
    dur_avail = t_p[-1]
    t_wrapped = t_out % dur_avail

    ptt_frac = (C - C_REF_RANGE[0]) / (C_REF_RANGE[1] - C_REF_RANGE[0])
    ptt_frac = np.clip(ptt_frac, 0.0, 1.0)
    true_ptt = PTT_RANGE_SEC[0] + ptt_frac * (PTT_RANGE_SEC[1] - PTT_RANGE_SEC[0])

    shifted_t = (t_out - true_ptt) % dur_avail
    ppg_raw = np.interp(shifted_t, t_p, P_steady)
    ppg = (ppg_raw - ppg_raw.min()) / (ppg_raw.max() - ppg_raw.min() + 1e-8)
    ppg = ppg + rng.normal(0, 0.02, size=ppg.shape)
    ppg = ppg.astype(np.float32)

    ecg = np.zeros(SEG_SAMPLES, dtype=np.float32)
    beat_t = 0.0
    while beat_t < 30.0:
        idx = int(round((beat_t + rng.normal(0, 0.02 * period)) * FS))
        if 0 <= idx < SEG_SAMPLES - 3:
            ecg[idx:idx + 3] += np.array([0.5, 1.0, 0.5], dtype=np.float32)
        beat_t += period
    ecg = ecg + rng.normal(0, 0.03, size=ecg.shape).astype(np.float32)
    return ecg, ppg, true_ptt


def generate_features_dataset(n_samples=2000, seed=0, verbose=True):
    theta = sample_theta(n_samples, seed=seed)
    feats = np.zeros((n_samples, 12), dtype=np.float32)
    ptts = np.zeros(n_samples, dtype=np.float32)
    for i in range(n_samples):
        R, C, HR, SV = theta[i]
        ecg, ppg, ptt = build_synthetic_ecg_ppg(R, C, HR, SV, seed=1000 + i)
        feats[i] = extract_features_one(ecg, ppg)
        ptts[i] = ptt
        if verbose and (i + 1) % 500 == 0:
            print(f"  Built {i + 1}/{n_samples} synthetic segments")
    return theta, feats, ptts


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="./synthetic_wave_features.npz")
    args = ap.parse_args()

    print(f"Generating {args.n_samples} synthetic (features, theta) samples...")
    theta, features, ptts = generate_features_dataset(args.n_samples, args.seed)
    np.savez(args.out, features=features, theta_true=theta, true_ptt=ptts)
    print(f"\nSaved: {args.out}")
    print(f"  features : {features.shape}  (same 12 as extract_features.FEATURE_NAMES)")
    print(f"  theta    : {theta.shape}  columns R, C, HR, SV")
    print(f"  12-feature column means: {np.round(features.mean(0), 3)}")
    print(f"  theta      means: {np.round(theta.mean(0), 3)}")
    print("\nNote: PTT<->C link is an explicit modeling assumption, not")
    print("real physiology. Use for pretraining/self-consistency only.")