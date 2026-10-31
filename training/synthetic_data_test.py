"""
Synthetic recovery check for the trained Step 2 backbone.

Builds synthetic ECG+PPG signals from a KNOWN true theta=[R,C,HR,SV],
using the real Windkessel P(t) simulator (zerod_model) to shape the PPG
pulse (so PPG shape is genuinely tied to true R/C, not arbitrary). PTT is
linked to C via a simple, explicitly-assumed monotonic relationship
(stiffer/lower C -> faster pulse -> shorter PTT) -- this mapping is NOT
derived from real physiology literature; it exists only so this test has a
known, self-consistent answer to check the pipeline against. Treat results
as "does the trained pipeline behave sensibly when the truth is known",
not proof of real-world physiological accuracy. See planc_readme.md.

Two modes:
    --backbone features : 12 hand-crafted features -> FeatureBackbone.
                          But note: the CANONICAL deployed artifact is the
                          FINE-TUNED backbone (backbone_features_best.ckpt),
                          so by default this mode evaluates the fine-tuned
                          artifact; --ckpt can point at any checkpoint.
    --backbone cnn     : raw ECG+PPG -> waveform CNN (backbone_best.ckpt),
                          using the exact training-time preprocessing
                          (dc-remove, decimate x5, global train per-channel
                          scales). Requires ./cnn_preprocess_scales.npz
                          which train_part_two.py can write; a generted
                          fallback warns loudly.

Usage:
    python synthetic_data_test.py --backbone features
    python synthetic_data_test.py --backbone cnn
    python synthetic_data_test.py --ckpt ./backbone_pretrained.ckpt
"""

import argparse
import os
import sys

import numpy as np

os.environ.setdefault("PYTHONPATH", os.path.join(os.getcwd()))

FS = 125


def build_synthetic_ecg_ppg(R, C, HR, SV, seed=0):
    """Thin wrapper over the generator module (single source of truth)."""
    from sensor.synthetic import build_synthetic_ecg_ppg as _b
    return _b(R, C, HR, SV, seed=seed)


def sample_test_theta(n, seed=0):
    rng = np.random.RandomState(seed)
    R = rng.uniform(0.40, 2.20, n)
    C = rng.uniform(0.30, 2.00, n)
    HR = rng.uniform(45.0, 140.0, n)
    SV = rng.uniform(30.0, 150.0, n)
    return np.stack([R, C, HR, SV], axis=1).astype(np.float32)


def report(theta_true, theta_pred):
    print("\n=== Recovery check (synthetic, known truth) ===")
    for j, lbl in enumerate(["R", "C", "HR", "SV"]):
        t, p = theta_true[:, j], theta_pred[:, j]
        mae = float(np.mean(np.abs(p - t)))
        corr = float(np.corrcoef(t, p)[0, 1])
        print(f"  {lbl:3s}: true mean={t.mean():.3f} std={t.std():.3f} | "
              f"pred mean={p.mean():.3f} std={p.std():.3f} | "
              f"MAE={mae:.3f} | correlation with truth={corr:.3f}")
    print("\nInterpretation: correlation near 0 for R or C means the backbone")
    print("is NOT tracking that parameter even when the true value varies.")
    print("HR should correlate strongly (it's directly measurable/anchored).")
    print("R/C correlation, if present, is new signal real-data eval alone can't show.")


def run_features(n_test, ckpt):
    import mindspore as ms
    from mindspore import Tensor
    ms.set_context(mode=ms.PYNATIVE_MODE)
    from sensor.feature_extraction import extract_features_one
    from training.models import FeatureBackbone
    from training.train_sensor_model import load_features

    theta_true = sample_test_theta(n_test, seed=123)
    features = np.stack([
        extract_features_one(*_ecg_ppg(theta_true[i], i)[:2])
        for i in range(n_test)
    ]).astype(np.float32)

    _, _, _, _, feat_mean, feat_std = load_features("train")
    x = Tensor(((features - feat_mean) / feat_std).astype(np.float32), ms.float32)

    backbone = FeatureBackbone()
    ms.load_checkpoint(ckpt, backbone)
    backbone.set_train(False)
    theta_pred = backbone(x).asnumpy()
    report(theta_true, theta_pred)


def run_cnn(n_test):
    import mindspore as ms
    from mindspore import Tensor
    ms.set_context(mode=ms.PYNATIVE_MODE)
    from training.models import Backbone
    from training.train_part_two import make_inputs

    scales_path = "./cnn_preprocess_scales.npz"
    if os.path.exists(scales_path):
        s = np.load(scales_path)
        scale0, scale1 = float(s["scale0"]), float(s["scale1"])
    else:
        scale0 = scale1 = 1.0  # explicit warning below
        print("\n[WARNING] ./cnn_preprocess_scales.npz not found -- using unit scales.",
              "CNN recovery is only meaningful with real training-time scales.",
              "Re-run train_part_two.py (or bootstrap them from the train split).",
              sep="\n")

    theta_true = sample_test_theta(n_test, seed=123)
    all_ecg = np.stack([_ecg_ppg(theta_true[i], i)[0] for i in range(n_test)])
    all_ppg = np.stack([_ecg_ppg(theta_true[i], i)[1] for i in range(n_test)])

    preds = []
    batch = min(n_test, 64)          # CNN forward in chunks
    for s in range(0, n_test, batch):
        ecg, ppg = all_ecg[s:s + batch], all_ppg[s:s + batch]
        abp = np.zeros_like(ecg)     # make_inputs only uses abp when control='abp'
        c0, c1 = make_inputs(ecg, ppg, abp, "none", 5)
        x = np.stack([c0 / scale0, c1 / scale1], axis=1).astype(np.float32)
        bb = Backbone()
        ms.load_checkpoint("./backbone_best.ckpt", bb)
        bb.set_train(False)
        preds.append(bb(Tensor(x, ms.float32)).asnumpy())
    theta_pred = np.concatenate(preds, axis=0)[:n_test]
    report(theta_true, theta_pred)


def _ecg_ppg(theta, i):
    R, C, HR, SV = theta
    return build_synthetic_ecg_ppg(R, C, HR, SV, seed=1000 + i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["features", "cnn"], default="features")
    ap.add_argument("--ckpt", default="./backbone_features_best.ckpt",
                    help="features-mode checkpoint (default canonical fine-tuned)")
    ap.add_argument("--n-test", type=int, default=300)
    args = ap.parse_args()

    if args.backbone == "features":
        run_features(args.n_test, args.ckpt)
    else:
        run_cnn(args.n_test)


if __name__ == "__main__":
    main()