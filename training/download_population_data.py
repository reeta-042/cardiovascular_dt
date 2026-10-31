"""
CardioTwin Plan B -- Step 2 prep: pull MANY real patients and segments
from MIMIC-BP and package them for backbone training with a proper
held-out evaluation set.

Changes vs the earlier one-segment-per-patient version:
  1. Splits by PATIENT, not by segment/sample (prevents leakage). If any
     segment from a patient goes into training, ALL of that patient's
     data stays out of validation/test.
  2. Keeps ALL quality-passing 30s segments per patient (not just the
     one closest to the patient's median SBP) -> roughly 30x more
     training samples, and test-time averaging across a patient's
     segments becomes possible.
  3. Stores a per-segment measured HR (from ECG R-peak intervals) so
     Step 2 can anchor the backbone's HR output to a directly observable
     value instead of letting it collapse to a constant.
  4. Automated quality filtering stays per-segment.
"""

import os
import numpy as np
from scipy.signal import find_peaks

SIGNAL_DIRS = {
    "ABP": "./dataset/abp",
    "ECG": "./dataset/ecg",
    "PPG": "./dataset/ppg",
}
LABELS_DIR = "./dataset/labels"
OUT_DIR = "./cardiotwin_population_data"
os.makedirs(OUT_DIR, exist_ok=True)

FS = 125
SEG_SAMPLES = 30 * FS
MAX_SEGMENTS_PER_PATIENT = 30  # MIMIC-BP ships exactly this many
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # remainder -> test
SEED = 0


def list_available_patients():
    abp_ids = {f.split('_abp.npy')[0] for f in os.listdir(SIGNAL_DIRS["ABP"]) if f.endswith('_abp.npy')}
    ecg_ids = {f.split('_ecg.npy')[0] for f in os.listdir(SIGNAL_DIRS["ECG"]) if f.endswith('_ecg.npy')}
    ppg_ids = {f.split('_ppg.npy')[0] for f in os.listdir(SIGNAL_DIRS["PPG"]) if f.endswith('_ppg.npy')}
    label_ids = {f.split('_labels.npy')[0] for f in os.listdir(LABELS_DIR) if f.endswith('_labels.npy')}
    return sorted(abp_ids & ecg_ids & ppg_ids & label_ids)


def detect_r_peaks(ecg, fs=FS, max_bpm=180):
    """R-peak positions on the ECG, robust to noise (fixed threshold)."""
    min_distance = int(fs * 60.0 / max_bpm)
    height_thresh = np.mean(ecg) + 0.5 * np.std(ecg)
    peaks, _ = find_peaks(ecg, height=height_thresh, distance=min_distance)
    return peaks


def hr_from_peaks(peaks, fs=FS):
    """Heart rate (bpm) from R-peak positions via the median R-R interval."""
    if len(peaks) < 3:
        return None
    rr = np.diff(peaks) / fs
    hr = 60.0 / np.median(rr)
    return float(hr)


def quality_check(abp, ecg, fs=FS):
    """Automated checks -- returns (passed: bool, reason: str, hr: float|None)."""
    if abp.min() < 30.0 or abp.max() > 240.0:
        return False, f"implausible ABP range [{abp.min():.1f},{abp.max():.1f}]", None
    if not np.isfinite(abp).all() or not np.isfinite(ecg).all():
        return False, "non-finite values in signal", None

    peaks = detect_r_peaks(ecg, fs)
    if len(peaks) < 5:
        return False, f"only {len(peaks)} R-peaks detected in 30s (expected ~20-50)", None

    hr = hr_from_peaks(peaks, fs)
    if hr is None or not (30.0 <= hr <= 200.0):
        return False, f"implausible implied HR {hr if hr else np.nan:.0f} bpm", hr

    return True, "ok", hr


def build_population_dataset():
    patients = list_available_patients()
    print(f"Found {len(patients)} patients with all 4 required files.")

    # Patient-level split FIRST -- this is what prevents leakage.
    rng = np.random.RandomState(SEED)
    shuffled = rng.permutation(patients)
    n = len(shuffled)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)
    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }
    print(f"Patient-level split -> train: {len(splits['train'])}, "
          f"val: {len(splits['val'])}, test: {len(splits['test'])} patients\n")

    for split_name, patient_ids in splits.items():
        ecg_list, ppg_list, abp_list, label_list, id_list, hr_list = [], [], [], [], [], []
        n_dropped = 0
        drop_reasons = {}
        n_segs_kept = 0

        for pid in patient_ids:
            abp_all = np.load(os.path.join(SIGNAL_DIRS["ABP"], f"{pid}_abp.npy"))
            ecg_all = np.load(os.path.join(SIGNAL_DIRS["ECG"], f"{pid}_ecg.npy"))
            ppg_all = np.load(os.path.join(SIGNAL_DIRS["PPG"], f"{pid}_ppg.npy"))
            seg_labels = np.load(os.path.join(LABELS_DIR, f"{pid}_labels.npy"))

            n_segs = min(abp_all.shape[0], MAX_SEGMENTS_PER_PATIENT)
            for seg in range(n_segs):
                abp = abp_all[seg]
                ecg = ecg_all[seg]
                ppg = ppg_all[seg]
                label = seg_labels[seg]

                passed, reason, hr = quality_check(abp, ecg)
                if not passed:
                    n_dropped += 1
                    drop_reasons[reason.split('[')[0].split('{')[0]] = drop_reasons.get(reason, 0) + 1
                    continue

                ecg_list.append(ecg.astype(np.float32))
                ppg_list.append(ppg.astype(np.float32))
                abp_list.append(abp.astype(np.float32))
                label_list.append(label.astype(np.float32))  # [SBP, DBP]
                hr_list.append(hr)
                id_list.append(pid)
                n_segs_kept += 1

        print(f"[{split_name}] kept {n_segs_kept} segments from "
              f"{len(set(id_list))}/{len(patient_ids)} patients "
              f"({n_dropped} segments dropped for quality)")
        if drop_reasons:
            for reason, count in drop_reasons.items():
                print(f"    dropped ({count}x): {reason}")

        out_path = os.path.join(OUT_DIR, f"{split_name}.npz")
        np.savez(out_path,
                 ecg=np.stack(ecg_list), ppg=np.stack(ppg_list), abp=np.stack(abp_list),
                 labels=np.stack(label_list), patient_ids=np.array(id_list),
                 hr=np.array(hr_list, dtype=np.float32),
                 fs=FS, seg_samples=SEG_SAMPLES)
        print(f"    saved: {out_path}  (rows = segments, patient_ids maps each row to a patient)\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="CardioTwin: build {train,val,test}.npz from the MIMIC-BP "
                    "archive (needs the archive prepared by extract_data.py). "
                    "Long-running. Run with --help to see this text.")
    ap.parse_args()
    build_population_dataset()