"""Stream a clean, subject-disjoint external VitalDB cohort with real EHR + waveforms.

Uses VitalDB's public HTTPS endpoints (https://api.vitaldb.net/) with zero login:
  * Clinical metadata & labs: age, sex, height, weight, bmi, preop_cr, preop_htn, preop_dm
  * Hardware-synchronized 500 Hz SNUADC tracks: ECG_II, PLETH (PPG), ART (invasive BP)
  * Anti-aliased 4x decimation -> 125 Hz matching CardioSynx's native feature pipeline
  * Deterministic 50/50 split by unique ``subjectid`` -> ``vitaldb_train.npz`` & ``vitaldb_test.npz``
    plus combined ``vitaldb_cohort.npz`` under ``data/external/`` (gitignored).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.signal import decimate, find_peaks

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensor.feature_extraction import detect_r_peaks, extract_features_with_quality

API_BASE = "https://api.vitaldb.net"
FS_RAW = 500
DECIMATE_FACTOR = 4
FS_OUT = FS_RAW // DECIMATE_FACTOR  # 125 Hz
WIN_SEC = 30
WIN_SAMPLES_RAW = WIN_SEC * FS_RAW  # 15,000 samples
WIN_SAMPLES_OUT = WIN_SEC * FS_OUT  # 3,750 samples

# Skip first 6 min of induction; stream 12 min (~540k rows -> up to 24 candidate 30s windows)
START_SEC = 360
MAX_SEC = 1080
MAX_ROWS = MAX_SEC * FS_RAW + 500
MAX_UNCOMPRESSED_BYTES = 5_800_000  # ~550k CSV lines; fast C-parsed read_csv


def _stream_track_values(tid: str, max_rows: int = MAX_ROWS, timeout: int = 35) -> Optional[np.ndarray]:
    """Stream a bounded prefix of a VitalDB track CSV and C-parse with pandas."""
    url = f"{API_BASE}/{tid}"
    chunks: List[bytes] = []
    total = 0
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                return None
            for chunk in resp.iter_content(chunk_size=131072):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total >= MAX_UNCOMPRESSED_BYTES:
                    break
    except Exception:
        return None
    if total < 200_000:
        return None
    buf = b"".join(chunks)
    last_nl = buf.rfind(b"\n")
    if last_nl <= 0:
        return None
    buf = buf[:last_nl]
    try:
        df = pd.read_csv(
            io.BytesIO(buf),
            usecols=[1],
            nrows=max_rows,
            dtype=np.float32,
            na_values=["", " "],
            engine="c",
            on_bad_lines="skip",
        )
    except Exception:
        return None
    arr = df.iloc[:, 0].to_numpy(dtype=np.float32, copy=False)
    if len(arr) < (START_SEC + WIN_SEC * 3) * FS_RAW:
        return None
    return arr


def _abp_sbp_dbp(abp_125: np.ndarray) -> Optional[Tuple[float, float]]:
    """Extract robust beat-by-beat median SBP and DBP from a 30 s 125 Hz ART wave."""
    if not np.all(np.isfinite(abp_125)):
        return None
    lo, hi = float(np.min(abp_125)), float(np.max(abp_125))
    if lo < 30.0 or hi > 240.0 or (hi - lo) < 15.0:
        return None

    min_dist = int(FS_OUT * 0.35)  # max ~171 bpm
    prom = max(8.0, 0.25 * float(np.std(abp_125)))
    sys_peaks, _ = find_peaks(abp_125, distance=min_dist, prominence=prom)
    dia_peaks, _ = find_peaks(-abp_125, distance=min_dist, prominence=prom)
    if len(sys_peaks) < 10 or len(dia_peaks) < 10:
        return None

    sbp = float(np.median(abp_125[sys_peaks]))
    dbp = float(np.median(abp_125[dia_peaks]))
    pp = sbp - dbp
    if not (65.0 <= sbp <= 220.0 and 35.0 <= dbp <= 140.0 and 15.0 <= pp <= 130.0):
        return None
    # Reject dampened or wild artifact segments (excessive beat-to-beat spread)
    if float(np.std(abp_125[sys_peaks])) > 20.0 or float(np.std(abp_125[dia_peaks])) > 15.0:
        return None
    return sbp, dbp


def _process_case(
    case_meta: Dict[str, Any],
    max_windows: int = 12,
    min_windows: int = 4,
) -> Optional[Dict[str, Any]]:
    art = _stream_track_values(case_meta["tid_art"])
    if art is None:
        return None
    ecg = _stream_track_values(case_meta["tid_ecg"], max_rows=len(art))
    if ecg is None:
        return None
    ppg = _stream_track_values(case_meta["tid_ppg"], max_rows=len(art))
    if ppg is None:
        return None

    n_common = min(len(art), len(ecg), len(ppg))
    start_idx = START_SEC * FS_RAW
    if n_common - start_idx < WIN_SAMPLES_RAW * min_windows:
        return None

    # Candidate non-overlapping 30s windows spaced evenly across available range
    avail_wins = (n_common - start_idx) // WIN_SAMPLES_RAW
    step_wins = max(1, avail_wins // (max_windows * 2))

    feats_list: List[np.ndarray] = []
    qual_list: List[float] = []
    bp_list: List[List[float]] = []
    hr_list: List[float] = []

    for w in range(0, avail_wins, step_wins):
        if len(feats_list) >= max_windows:
            break
        s0 = start_idx + w * WIN_SAMPLES_RAW
        s1 = s0 + WIN_SAMPLES_RAW
        a_seg = art[s0:s1]
        e_seg = ecg[s0:s1]
        p_seg = ppg[s0:s1]
        if not (np.all(np.isfinite(a_seg)) and np.all(np.isfinite(e_seg)) and np.all(np.isfinite(p_seg))):
            continue
        if float(np.std(e_seg)) < 1e-4 or float(np.std(p_seg)) < 1e-4:
            continue

        # Anti-aliased decimation 500 Hz -> 125 Hz
        a125 = decimate(a_seg.astype(np.float64), DECIMATE_FACTOR, zero_phase=True)
        e125 = decimate(e_seg.astype(np.float64), DECIMATE_FACTOR, zero_phase=True)
        p125 = decimate(p_seg.astype(np.float64), DECIMATE_FACTOR, zero_phase=True)

        bp = _abp_sbp_dbp(a125)
        if bp is None:
            continue

        r_peaks = detect_r_peaks(e125, fs=FS_OUT)
        if len(r_peaks) < 12:
            continue
        rr = np.diff(r_peaks) / float(FS_OUT)
        hr_val = float(60.0 / np.median(rr))
        if not (40.0 <= hr_val <= 165.0):
            continue

        try:
            f_vec, info = extract_features_with_quality(e125, p125, fs=float(FS_OUT))
        except Exception:
            continue
        if not np.all(np.isfinite(f_vec)):
            continue
        # Ensure extracted HR aligns with R-peak HR (guards noisy ECG segments)
        if abs(float(f_vec[0]) - hr_val) > 15.0:
            continue

        feats_list.append(f_vec.astype(np.float32))
        qual_list.append(float(info.get("quality", 0.5)))
        bp_list.append([bp[0], bp[1]])
        hr_list.append(hr_val)

    if len(feats_list) < min_windows:
        return None

    return {
        "caseid": int(case_meta["caseid"]),
        "subjectid": str(case_meta["subjectid"]),
        "age": float(case_meta["age"]),
        "sex": str(case_meta["sex"]),
        "height_cm": float(case_meta["height"]),
        "weight_kg": float(case_meta["weight"]),
        "bmi": float(case_meta["bmi"]),
        "creatinine": float(case_meta["preop_cr"]),
        "hypertension": bool(case_meta["preop_htn"]),
        "diabetes": bool(case_meta["preop_dm"]),
        "features": np.vstack(feats_list),
        "feature_quality": np.asarray(qual_list, dtype=np.float32),
        "labels_bp": np.asarray(bp_list, dtype=np.float32),
        "hr": np.asarray(hr_list, dtype=np.float32),
    }


def _pack_cases(cases: List[Dict[str, Any]], out_path: Path) -> None:
    feats = np.vstack([c["features"] for c in cases]).astype(np.float32)
    quals = np.concatenate([c["feature_quality"] for c in cases]).astype(np.float32)
    bps = np.vstack([c["labels_bp"] for c in cases]).astype(np.float32)
    hrs = np.concatenate([c["hr"] for c in cases]).astype(np.float32)

    pids, ages, sexes, bmis, crs, htns, dms, heights, weights = [], [], [], [], [], [], [], [], []
    for c in cases:
        m = len(c["features"])
        pids.extend([f"vdb_{c['subjectid']}"] * m)
        ages.extend([c["age"]] * m)
        sexes.extend([c["sex"]] * m)
        bmis.extend([c["bmi"]] * m)
        crs.extend([c["creatinine"]] * m)
        htns.extend([c["hypertension"]] * m)
        dms.extend([c["diabetes"]] * m)
        heights.extend([c["height_cm"]] * m)
        weights.extend([c["weight_kg"]] * m)

    np.savez(
        out_path,
        features=feats,
        feature_quality=quals,
        labels_bp=bps,
        hr=hrs,
        patient_ids=np.asarray(pids),
        age=np.asarray(ages, dtype=np.float32),
        sex=np.asarray(sexes),
        height_cm=np.asarray(heights, dtype=np.float32),
        weight_kg=np.asarray(weights, dtype=np.float32),
        bmi=np.asarray(bmis, dtype=np.float32),
        creatinine=np.asarray(crs, dtype=np.float32),
        hypertension=np.asarray(htns, dtype=bool),
        diabetes=np.asarray(dms, dtype=bool),
        fs=np.int64(FS_OUT),
        source=np.asarray("VitalDB Open API (SNUADC 500Hz -> 125Hz)"),
    )


def fetch_vitaldb_cohort(
    target_patients: int = 80,
    max_windows: int = 12,
    min_windows: int = 4,
    workers: int = 6,
    out_dir: Path = ROOT / "data" / "external",
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "vitaldb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cases_csv = cache_dir / "cases.csv"
    trks_csv = cache_dir / "trks.csv"

    if not cases_csv.exists():
        print("Downloading VitalDB clinical cases catalog...")
        r = requests.get(f"{API_BASE}/cases", timeout=30)
        r.raise_for_status()
        cases_csv.write_bytes(r.content)
    if not trks_csv.exists():
        print("Downloading VitalDB track index catalog...")
        r = requests.get(f"{API_BASE}/trks", timeout=60)
        r.raise_for_status()
        trks_csv.write_bytes(r.content)

    df_cases = pd.read_csv(cases_csv)
    df_trks = pd.read_csv(trks_csv)

    # Filter cases with all 3 SNUADC 500 Hz tracks
    need_trks = {"SNUADC/ART", "SNUADC/ECG_II", "SNUADC/PLETH"}
    sub_trks = df_trks[df_trks["tname"].isin(need_trks)]
    piv = sub_trks.pivot_table(index="caseid", columns="tname", values="tid", aggfunc="first").dropna()
    piv = piv.rename(columns={
        "SNUADC/ART": "tid_art",
        "SNUADC/ECG_II": "tid_ecg",
        "SNUADC/PLETH": "tid_ppg",
    }).reset_index()

    merged = df_cases.merge(piv, on="caseid", how="inner")
    # Keep adult cases with complete core EHR & duration >= 35 min (and <= 3.5h to keep downloads fast)
    merged["dur"] = pd.to_numeric(merged["caseend"], errors="coerce") - pd.to_numeric(merged["casestart"], errors="coerce")
    for col in ("age", "height", "weight", "bmi", "preop_cr"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    valid = merged[
        (merged["age"].between(18, 95))
        & (merged["sex"].isin(["M", "F"]))
        & (merged["height"].between(120, 220))
        & (merged["weight"].between(35, 180))
        & (merged["bmi"].between(14, 55))
        & (merged["preop_cr"].between(0.3, 8.0))
        & (merged["dur"].between(2100, 12600))
    ].copy()

    # Deduplicate by subjectid so every case is a distinct patient
    valid = valid.drop_duplicates(subset=["subjectid"]).reset_index(drop=True)
    # Shuffle deterministically and stratify slightly so hypertensive/diabetic cases are represented
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(valid))
    valid = valid.iloc[order].reset_index(drop=True)

    candidates = []
    for _, row in valid.iterrows():
        candidates.append({
            "caseid": int(row["caseid"]),
            "subjectid": str(int(row["subjectid"])) if pd.notna(row["subjectid"]) else str(int(row["caseid"])),
            "age": float(row["age"]),
            "sex": str(row["sex"]),
            "height": float(row["height"]),
            "weight": float(row["weight"]),
            "bmi": float(row["bmi"]),
            "preop_cr": float(row["preop_cr"]),
            "preop_htn": bool(pd.to_numeric(row.get("preop_htn"), errors="coerce") == 1),
            "preop_dm": bool(pd.to_numeric(row.get("preop_dm"), errors="coerce") == 1),
            "tid_art": str(row["tid_art"]),
            "tid_ecg": str(row["tid_ecg"]),
            "tid_ppg": str(row["tid_ppg"]),
        })

    print(f"Found {len(candidates)} eligible unique-subject VitalDB cases; streaming until {target_patients} clean patients...")
    t0 = time.perf_counter()
    collected: List[Dict[str, Any]] = []
    tried = 0

    # Process in waves so we stop immediately once target_patients are collected
    wave_size = max(workers * 3, 18)
    idx = 0
    while len(collected) < target_patients and idx < len(candidates):
        batch = candidates[idx:idx + wave_size]
        idx += len(batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process_case, c, max_windows, min_windows) for c in batch]
            for fut in concurrent.futures.as_completed(futs):
                tried += 1
                res = fut.result()
                if res is not None and len(collected) < target_patients:
                    collected.append(res)
        elapsed = time.perf_counter() - t0
        print(f"  progress: {len(collected)}/{target_patients} clean patients ({tried} tried, {elapsed:.1f}s)", flush=True)

    if len(collected) < 20:
        raise RuntimeError(f"Only collected {len(collected)} clean VitalDB patients; check network connectivity.")

    # Deterministic subject-disjoint 50/50 split -> train (~40) / test (~40)
    collected.sort(key=lambda c: c["caseid"])
    rng_split = np.random.default_rng(seed + 1)
    perm = rng_split.permutation(len(collected))
    n_train = len(collected) // 2
    train_cases = [collected[i] for i in perm[:n_train]]
    test_cases = [collected[i] for i in perm[n_train:]]

    all_path = out_dir / "vitaldb_cohort.npz"
    train_path = out_dir / "vitaldb_train.npz"
    test_path = out_dir / "vitaldb_test.npz"

    _pack_cases(collected, all_path)
    _pack_cases(train_cases, train_path)
    _pack_cases(test_cases, test_path)

    summary = {
        "n_patients_total": len(collected),
        "n_patients_train": len(train_cases),
        "n_patients_test": len(test_cases),
        "n_segments_total": int(sum(len(c["features"]) for c in collected)),
        "n_segments_train": int(sum(len(c["features"]) for c in train_cases)),
        "n_segments_test": int(sum(len(c["features"]) for c in test_cases)),
        "htn_patients": int(sum(c["hypertension"] for c in collected)),
        "dm_patients": int(sum(c["diabetes"] for c in collected)),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "paths": {
            "all": str(all_path),
            "train": str(train_path),
            "test": str(test_path),
        },
    }
    (out_dir / "vitaldb_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch clean external VitalDB cohort with real EHR + waveforms.")
    ap.add_argument("--target-patients", type=int, default=80)
    ap.add_argument("--max-windows", type=int, default=12)
    ap.add_argument("--min-windows", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    fetch_vitaldb_cohort(
        target_patients=args.target_patients,
        max_windows=args.max_windows,
        min_windows=args.min_windows,
        workers=args.workers,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
