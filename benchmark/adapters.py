"""Dataset adapters mapping built-in & external benchmarks to BenchmarkDataset.

Built-in (work immediately on local repo data):
  * ``load_mimic_bp_calfree``   -- real held-out MIMIC-BP (6,898 segs / 230 patients)
  * ``load_mimic_bp_calbased``  -- real held-out MIMIC-BP with segment-0 cuff prior
                                   (evaluates BOTH cardiosynx_sensor and cardiosynx)
  * ``load_cohort_v1``          -- paired synthetic cohort with ground-truth theta

External plug-in adapters (drop downloaded/recorded files under data/external/):
  * ``load_pwdb_npz``           -- Charlton 1D Navier-Stokes PWDB virtual subjects
  * ``load_pulsedb_npz``        -- PulseDB CalFree / CalBased standardized splits
  * ``load_hardware_pilot``     -- ESP32 + ADS1292R + MAX30102 pilot CSV + CTB1/NPZ
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from benchmark.schema import BenchmarkDataset
from ehr.pipeline import compile_ehr_record
from ehr.prior_builder import PriorBuildError, build_ehr_prior
from sensor.binary_packet import decode_packet
from sensor.feature_extraction import extract_features_with_quality

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MIMIC_DIR = ROOT / "cardiotwin_population_data"
DEFAULT_COHORT_DIR = ROOT / "data" / "synthetic" / "cohort_v1"
DEFAULT_VITALDB_TEST = ROOT / "data" / "external" / "vitaldb_test.npz"
DEFAULT_VITALDB_TRAIN = ROOT / "data" / "external" / "vitaldb_train.npz"


def _build_prior_from_dict(
    patient_id: str,
    static: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
    timestamp: float = 1_700_000_000.0,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Run the production EHR -> Prior pipeline; return None if rejected/blocked."""
    try:
        rec = compile_ehr_record(
            patient_id=patient_id,
            measurement_timestamp=timestamp,
            structured_static=static,
            context=context or {},
            source="benchmark_adapter",
        )
        prior = build_ehr_prior(rec, as_of=timestamp)
    except (PriorBuildError, ValueError):
        return None
    return (
        np.asarray(prior.mean, dtype=np.float64),
        np.asarray(prior.covariance, dtype=np.float64),
        float(prior.quality),
    )


def _extract_waveforms_batch(
    ecg_arr: np.ndarray,
    ppg_arr: np.ndarray,
    fs: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract canonical 12 features + quality from raw (N, T) ECG/PPG arrays."""
    n = len(ecg_arr)
    feats = np.zeros((n, 12), dtype=np.float64)
    quals = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    for i in range(n):
        try:
            f, info = extract_features_with_quality(
                np.asarray(ecg_arr[i], dtype=np.float64),
                np.asarray(ppg_arr[i], dtype=np.float64),
                fs=float(fs),
            )
            if np.all(np.isfinite(f)):
                feats[i] = f
                quals[i] = float(info.get("quality", 0.5))
                valid[i] = True
        except Exception:
            continue
    return feats, quals, valid


def _train_reference_bp(path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if not path.exists():
        return None, None
    with np.load(path, allow_pickle=True) as d:
        ref_bp = None
        if "labels" in d.files:
            ref_bp = np.mean(np.asarray(d["labels"], dtype=np.float64)[:, :2], axis=0)
        elif "x_bar" in d.files:
            ref_bp = np.mean(np.asarray(d["x_bar"], dtype=np.float64)[:, :2], axis=0)
        pids = np.asarray(d["patient_ids"]) if "patient_ids" in d.files else None
    return ref_bp, pids


# ---------------------------------------------------------------------------
# 1. Built-in: Real held-out MIMIC-BP (CalFree — sensor-only benchmark)
# ---------------------------------------------------------------------------
def load_mimic_bp_calfree(
    data_dir: str | Path = DEFAULT_MIMIC_DIR,
) -> BenchmarkDataset:
    """Load real held-out MIMIC-BP test split (calibration-free, unseen patients)."""
    dpath = Path(data_dir)
    test_path = dpath / "test_features.npz"
    if not test_path.exists():
        raise FileNotFoundError(
            f"MIMIC-BP test split not found at {test_path}. "
            "Run training/download_population_data.py or pass --data-path."
        )
    with np.load(test_path, allow_pickle=True) as d:
        features = np.asarray(d["features"], dtype=np.float64)
        labels_bp = np.asarray(d["labels"], dtype=np.float64)[:, :2]
        patient_ids = np.asarray(d["patient_ids"])
        labels_hr = np.asarray(d["hr"], dtype=np.float64) if "hr" in d.files else None

    ref_bp, train_pids = _train_reference_bp(dpath / "train_features.npz")
    return BenchmarkDataset(
        name="mimic_bp_calfree",
        protocol="calfree",
        validation_status="real_data_evaluation",
        features=features,
        labels_bp=labels_bp,
        patient_ids=patient_ids,
        feature_quality=np.ones(len(features), dtype=np.float64),
        labels_hr=labels_hr,
        reference_population_bp=ref_bp,
        train_patient_ids=train_pids,
        source_path=str(test_path),
        notes=[
            "Real held-out ICU MIMIC-BP test split (patient-disjoint, calibration-free).",
            "Tests cardiosynx_sensor directly with zero per-patient cuff calibration.",
            "Not a clinical validation claim (ICU invasive ABP, not outpatient cuff).",
        ],
    )


# ---------------------------------------------------------------------------
# 2. Built-in: Real held-out MIMIC-BP (CalBased — BOTH models with seg-0 cuff prior)
# ---------------------------------------------------------------------------
def load_mimic_bp_calbased(
    data_dir: str | Path = DEFAULT_MIMIC_DIR,
) -> BenchmarkDataset:
    """PulseDB-style CalBased evaluation on real held-out MIMIC-BP patients.

    For each unseen patient, segment 0's reference BP/HR acts as a single intake
    cuff measurement passed through the production ``compile_ehr_record ->
    build_ehr_prior`` pipeline. Evaluation runs strictly on remaining held-out
    segments (``1..N-1``) so there is zero segment overlap with the prior.
    """
    dpath = Path(data_dir)
    test_path = dpath / "test_features.npz"
    if not test_path.exists():
        raise FileNotFoundError(f"MIMIC-BP test split not found at {test_path}")

    with np.load(test_path, allow_pickle=True) as d:
        features = np.asarray(d["features"], dtype=np.float64)
        labels_bp = np.asarray(d["labels"], dtype=np.float64)[:, :2]
        patient_ids = np.asarray([str(p) for p in d["patient_ids"]], dtype=object)
        labels_hr = np.asarray(d["hr"], dtype=np.float64) if "hr" in d.files else None

    # Group segment indices by patient preserving stored order
    by_pat: Dict[str, List[int]] = {}
    for idx, pid in enumerate(patient_ids):
        by_pat.setdefault(str(pid), []).append(idx)

    keep_indices: List[int] = []
    prior_means: List[np.ndarray] = []
    prior_covs: List[np.ndarray] = []
    prior_quals: List[float] = []
    skipped_patients = 0

    for pid, idxs in by_pat.items():
        if len(idxs) < 2:
            skipped_patients += 1
            continue
        anchor = idxs[0]
        sbp0, dbp0 = float(labels_bp[anchor, 0]), float(labels_bp[anchor, 1])
        static: Dict[str, Any] = {"sbp": sbp0, "dbp": dbp0}
        if labels_hr is not None and np.isfinite(labels_hr[anchor]) and labels_hr[anchor] > 0:
            static["heart_rate"] = float(labels_hr[anchor])

        built = _build_prior_from_dict(pid, static)
        if built is None:
            skipped_patients += 1
            continue
        p_mean, p_cov, p_qual = built
        for seg_idx in idxs[1:]:
            keep_indices.append(seg_idx)
            prior_means.append(p_mean)
            prior_covs.append(p_cov)
            prior_quals.append(p_qual)

    if not keep_indices:
        raise ValueError("No valid CalBased patients constructed from MIMIC-BP split")

    sel = np.asarray(keep_indices, dtype=np.int64)
    ref_bp, train_pids = _train_reference_bp(dpath / "train_features.npz")
    return BenchmarkDataset(
        name="mimic_bp_calbased",
        protocol="calbased",
        validation_status="real_data_evaluation",
        features=features[sel],
        labels_bp=labels_bp[sel],
        patient_ids=patient_ids[sel],
        feature_quality=np.ones(len(sel), dtype=np.float64),
        labels_hr=labels_hr[sel] if labels_hr is not None else None,
        prior_mean=np.vstack(prior_means),
        prior_cov=np.stack(prior_covs, axis=0),
        prior_quality=np.asarray(prior_quals, dtype=np.float64),
        reference_population_bp=ref_bp,
        train_patient_ids=train_pids,
        source_path=str(test_path),
        notes=[
            "Real held-out MIMIC-BP under PulseDB-style CalBased protocol.",
            "Segment 0 per unseen patient supplies the intake cuff prior (compile_ehr_record -> build_ehr_prior); segments 1..N-1 are scored.",
            f"Skipped {skipped_patients} patients with <2 segments or out-of-range segment-0 BP.",
            "Compares sensor-only, EHR prior-only, analytical Bayesian fusion, and the prior-aware CardioSynx model head-to-head on real held-out patient trajectories.",
        ],
    )


# ---------------------------------------------------------------------------
# 3. Built-in: Paired Synthetic Cohort v1 (All 5 arms + theta_true recovery)
# ---------------------------------------------------------------------------
def load_cohort_v1(
    cohort_dir: str | Path = DEFAULT_COHORT_DIR,
) -> BenchmarkDataset:
    """Load paired synthetic cohort test split (real EHR prior builder + theta_true)."""
    cpath = Path(cohort_dir)
    test_path = cpath / "test.npz"
    if not test_path.exists():
        raise FileNotFoundError(
            f"Synthetic cohort test split not found at {test_path}. "
            "Run training/synthetic_cohort.py to generate it."
        )
    with np.load(test_path, allow_pickle=True) as d:
        features = np.asarray(d["features"], dtype=np.float64)
        labels_bp = np.asarray(d["x_bar"], dtype=np.float64)[:, :2]
        theta_true = np.asarray(d["theta_true"], dtype=np.float64)
        patient_ids = np.asarray(d["patient_ids"])
        feat_q = np.asarray(d["feature_quality"], dtype=np.float64)
        p_mean = np.asarray(d["prior_mean"], dtype=np.float64)
        p_cov = np.asarray(d["prior_cov"], dtype=np.float64)
        p_qual = np.asarray(d["prior_quality"], dtype=np.float64)
        subgroups: Dict[str, np.ndarray] = {}
        if "scenario" in d.files:
            subgroups["scenario"] = np.asarray(d["scenario"])

    ref_bp, train_pids = _train_reference_bp(cpath / "train.npz")
    return BenchmarkDataset(
        name="synthetic_cohort_v1",
        protocol="synthetic_ablation",
        validation_status="synthetic_only",
        features=features,
        labels_bp=labels_bp,
        patient_ids=patient_ids,
        feature_quality=feat_q,
        labels_hr=theta_true[:, 2],
        theta_true=theta_true,
        prior_mean=p_mean,
        prior_cov=p_cov,
        prior_quality=p_qual,
        reference_population_bp=ref_bp,
        train_patient_ids=train_pids,
        subgroups=subgroups,
        source_path=str(test_path),
        notes=[
            "Controlled synthetic repeated-visit ablation (patient-grouped split).",
            "Same-simulator labels (Windkessel ODE) -- algorithmic verification only, NOT clinical validation.",
        ],
    )


# ---------------------------------------------------------------------------
# 4. External Plug-in: Charlton 1D Navier-Stokes PWDB (.npz export)
# ---------------------------------------------------------------------------
def load_pwdb_npz(path: str | Path) -> BenchmarkDataset:
    """Load an exported Charlton 1D Pulse Wave Database (PWDB) ``.npz`` file.

    Expected keys (flexible):
      * ``features`` (N, 12) OR raw ``ecg`` (N, T) + ``ppg`` (N, T) + ``fs`` (float)
      * ``labels_bp`` (N, 2) OR ``sbp`` (N,) + ``dbp`` (N,)
      * Optional: ``patient_ids`` (N,), ``hr`` (N,), ``theta_true`` (N, 4) or
        separate ``R``, ``C``, ``SV`` arrays, and optional ``prior_sbp``/``prior_dbp``
        or ``age``/``sex`` for EHR-prior benchmarking.
    """
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"PWDB export not found at {fpath}")

    with np.load(fpath, allow_pickle=True) as d:
        files = set(d.files)
        if "features" in files:
            features = np.asarray(d["features"], dtype=np.float64)
            feat_q = (
                np.asarray(d["feature_quality"], dtype=np.float64)
                if "feature_quality" in files
                else np.ones(len(features), dtype=np.float64)
            )
            valid = np.all(np.isfinite(features), axis=1)
        elif "ecg" in files and "ppg" in files:
            fs = float(d["fs"]) if "fs" in files else 125.0
            features, feat_q, valid = _extract_waveforms_batch(d["ecg"], d["ppg"], fs)
        else:
            raise ValueError(
                "PWDB .npz must contain either 'features' (N, 12) or 'ecg' + 'ppg' waveforms"
            )

        if "labels_bp" in files:
            labels_bp = np.asarray(d["labels_bp"], dtype=np.float64)[:, :2]
        elif "sbp" in files and "dbp" in files:
            labels_bp = np.column_stack(
                [np.asarray(d["sbp"], dtype=np.float64), np.asarray(d["dbp"], dtype=np.float64)]
            )
        else:
            raise ValueError("PWDB .npz must contain 'labels_bp' or ('sbp', 'dbp')")

        n = len(features)
        patient_ids = (
            np.asarray(d["patient_ids"])
            if "patient_ids" in files
            else np.asarray([f"pwdb_{i:04d}" for i in range(n)])
        )
        labels_hr = np.asarray(d["hr"], dtype=np.float64) if "hr" in files else None

        theta_true = None
        if "theta_true" in files:
            theta_true = np.asarray(d["theta_true"], dtype=np.float64)
        elif {"R", "C", "SV"}.issubset(files) and labels_hr is not None:
            theta_true = np.column_stack(
                [
                    np.asarray(d["R"], dtype=np.float64),
                    np.asarray(d["C"], dtype=np.float64),
                    labels_hr,
                    np.asarray(d["SV"], dtype=np.float64),
                ]
            )

        prior_mean = prior_cov = prior_qual = None
        if {"prior_sbp", "prior_dbp"}.issubset(files):
            p_sbp = np.asarray(d["prior_sbp"], dtype=np.float64)
            p_dbp = np.asarray(d["prior_dbp"], dtype=np.float64)
            ages = np.asarray(d["age"], dtype=np.float64) if "age" in files else None
            pms, pcs, pqs = [], [], []
            for i in range(n):
                if not valid[i]:
                    continue
                st: Dict[str, Any] = {"sbp": float(p_sbp[i]), "dbp": float(p_dbp[i])}
                if labels_hr is not None and np.isfinite(labels_hr[i]):
                    st["heart_rate"] = float(labels_hr[i])
                if ages is not None and np.isfinite(ages[i]):
                    st["age"] = float(ages[i])
                built = _build_prior_from_dict(str(patient_ids[i]), st)
                if built is None:
                    valid[i] = False
                else:
                    pms.append(built[0])
                    pcs.append(built[1])
                    pqs.append(built[2])
            if pms:
                prior_mean = np.vstack(pms)
                prior_cov = np.stack(pcs, axis=0)
                prior_qual = np.asarray(pqs, dtype=np.float64)

        subgroups: Dict[str, np.ndarray] = {}
        if "age_group" in files:
            subgroups["age_group"] = np.asarray(d["age_group"])[valid]

    return BenchmarkDataset(
        name="charlton_pwdb_1d",
        protocol="paired_ehr" if prior_mean is not None else "calfree",
        validation_status="independent_1d_synthetic",
        features=features[valid],
        labels_bp=labels_bp[valid],
        patient_ids=patient_ids[valid],
        feature_quality=feat_q[valid],
        labels_hr=labels_hr[valid] if labels_hr is not None else None,
        theta_true=theta_true[valid] if theta_true is not None else None,
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        prior_quality=prior_qual,
        subgroups=subgroups,
        source_path=str(fpath),
        notes=[
            "Independent 1D Navier-Stokes synthetic benchmark (Charlton PWDB).",
            "Breaks the 0D inverse crime by testing Windkessel parameter recovery against higher-fidelity wave-propagation physics.",
        ],
    )


# ---------------------------------------------------------------------------
# 5. External Plug-in: PulseDB Standardized Subset (.npz export)
# ---------------------------------------------------------------------------
def load_pulsedb_npz(path: str | Path, mode: str = "calfree") -> BenchmarkDataset:
    """Load an exported PulseDB subset ``.npz`` (CalFree or CalBased).

    Expected keys:
      * ``features`` (N, 12) OR ``ecg`` (N, T) + ``ppg`` (N, T) [or ``Signals`` (N, 3, T)
        with channels ``[ECG, PPG, ABP]``], ``fs`` (default 125.0)
      * ``sbp`` + ``dbp`` OR ``labels_bp`` (N, 2)
      * ``patient_ids`` OR ``Subj_Name``
      * Optional: ``hr``, ``age``, ``sex`` / ``gender``
    """
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"PulseDB export not found at {fpath}")

    mode = mode.lower().strip()
    if mode not in ("calfree", "calbased"):
        raise ValueError("PulseDB mode must be 'calfree' or 'calbased'")

    with np.load(fpath, allow_pickle=True) as d:
        files = set(d.files)
        fs = float(d["fs"]) if "fs" in files else 125.0
        if "features" in files:
            features = np.asarray(d["features"], dtype=np.float64)
            feat_q = np.ones(len(features), dtype=np.float64)
            valid = np.all(np.isfinite(features), axis=1)
        elif "ecg" in files and "ppg" in files:
            features, feat_q, valid = _extract_waveforms_batch(d["ecg"], d["ppg"], fs)
        elif "Signals" in files:
            sig = np.asarray(d["Signals"], dtype=np.float64)
            # Support both (N, 3, T) and (N, T, 3)
            if sig.ndim == 3 and sig.shape[1] == 3:
                ecg, ppg = sig[:, 0, :], sig[:, 1, :]
            elif sig.ndim == 3 and sig.shape[2] == 3:
                ecg, ppg = sig[:, :, 0], sig[:, :, 1]
            else:
                raise ValueError(f"Unexpected PulseDB Signals shape: {sig.shape}")
            features, feat_q, valid = _extract_waveforms_batch(ecg, ppg, fs)
        else:
            raise ValueError("PulseDB .npz must contain 'features', ('ecg','ppg'), or 'Signals'")

        if "labels_bp" in files:
            labels_bp = np.asarray(d["labels_bp"], dtype=np.float64)[:, :2]
        elif "sbp" in files and "dbp" in files:
            labels_bp = np.column_stack(
                [np.asarray(d["sbp"], dtype=np.float64), np.asarray(d["dbp"], dtype=np.float64)]
            )
        elif "SBP" in files and "DBP" in files:
            labels_bp = np.column_stack(
                [np.asarray(d["SBP"], dtype=np.float64), np.asarray(d["DBP"], dtype=np.float64)]
            )
        else:
            raise ValueError("PulseDB .npz must contain labels_bp or sbp/dbp")

        pid_key = "patient_ids" if "patient_ids" in files else ("Subj_Name" if "Subj_Name" in files else None)
        if pid_key is None:
            raise ValueError("PulseDB .npz must include 'patient_ids' or 'Subj_Name'")
        patient_ids = np.asarray([str(p) for p in d[pid_key]], dtype=object)
        labels_hr = np.asarray(d["hr"], dtype=np.float64) if "hr" in files else None
        ages = np.asarray(d["age"], dtype=np.float64) if "age" in files else (
            np.asarray(d["Age"], dtype=np.float64) if "Age" in files else None
        )
        sexes = np.asarray(d["sex"]) if "sex" in files else (
            np.asarray(d["Gender"]) if "Gender" in files else None
        )

    features = features[valid]
    feat_q = feat_q[valid]
    labels_bp = labels_bp[valid]
    patient_ids = patient_ids[valid]
    if labels_hr is not None:
        labels_hr = labels_hr[valid]
    if ages is not None:
        ages = ages[valid]
    if sexes is not None:
        sexes = sexes[valid]

    if mode == "calfree":
        return BenchmarkDataset(
            name="pulsedb_calfree",
            protocol="calfree",
            validation_status="real_data_evaluation",
            features=features,
            labels_bp=labels_bp,
            patient_ids=patient_ids,
            feature_quality=feat_q,
            labels_hr=labels_hr,
            source_path=str(fpath),
            notes=["PulseDB standardized calibration-free benchmark (unseen subjects)."],
        )

    # CalBased: first segment per subject serves as calibration cuff + demographics prior
    by_pat: Dict[str, List[int]] = {}
    for idx, pid in enumerate(patient_ids):
        by_pat.setdefault(str(pid), []).append(idx)

    keep, pms, pcs, pqs = [], [], [], []
    for pid, idxs in by_pat.items():
        if len(idxs) < 2:
            continue
        a = idxs[0]
        st: Dict[str, Any] = {"sbp": float(labels_bp[a, 0]), "dbp": float(labels_bp[a, 1])}
        if labels_hr is not None and np.isfinite(labels_hr[a]) and labels_hr[a] > 0:
            st["heart_rate"] = float(labels_hr[a])
        if ages is not None and np.isfinite(ages[a]):
            st["age"] = float(ages[a])
        ctx: Dict[str, Any] = {}
        if sexes is not None:
            sv = str(sexes[a]).strip().upper()
            if sv.startswith("F") or sv == "0":
                ctx["sex"] = "F"
            elif sv.startswith("M") or sv == "1":
                ctx["sex"] = "M"
        built = _build_prior_from_dict(pid, st, context=ctx)
        if built is None:
            continue
        for seg_idx in idxs[1:]:
            keep.append(seg_idx)
            pms.append(built[0])
            pcs.append(built[1])
            pqs.append(built[2])

    sel = np.asarray(keep, dtype=np.int64)
    return BenchmarkDataset(
        name="pulsedb_calbased",
        protocol="calbased",
        validation_status="real_data_evaluation",
        features=features[sel],
        labels_bp=labels_bp[sel],
        patient_ids=patient_ids[sel],
        feature_quality=feat_q[sel],
        labels_hr=labels_hr[sel] if labels_hr is not None else None,
        prior_mean=np.vstack(pms),
        prior_cov=np.stack(pcs, axis=0),
        prior_quality=np.asarray(pqs, dtype=np.float64),
        source_path=str(fpath),
        notes=["PulseDB CalBased benchmark: segment 0 per subject provides calibration prior."],
    )


# ---------------------------------------------------------------------------
# 6. External Plug-in: Real Hardware Pilot CSV + CTB1 Binary / NPZ Waveforms
# ---------------------------------------------------------------------------
def load_hardware_pilot(manifest_csv: str | Path) -> BenchmarkDataset:
    """Load paired ESP32 + ADS1292R + MAX30102 hardware pilot recordings.

    CSV columns:
      Required: ``patient_id``, ``ref_sbp``, ``ref_dbp``, ``waveform_path``
      Optional: ``ref_hr``, ``fs`` (default 125), ``prior_sbp``, ``prior_dbp``,
                ``prior_hr``, ``age``, ``sex``, ``smoker``, ``diabetes``,
                ``bp_treated``, ``creatinine``, ``fitzpatrick_skin_tone``, ``site``

    ``waveform_path`` (relative to manifest CSV directory or absolute) may be:
      * a native CardioSynx ``CTB1`` binary packet (``.bin`` / ``.ctb1``), OR
      * an ``.npz`` containing ``ecg`` + ``ppg`` (and optional ``fs``).
    """
    mpath = Path(manifest_csv).resolve()
    if not mpath.exists():
        raise FileNotFoundError(f"Hardware pilot manifest not found at {mpath}")
    base_dir = mpath.parent

    feats_list: List[np.ndarray] = []
    quals_list: List[float] = []
    bp_list: List[List[float]] = []
    hr_list: List[float] = []
    pids_list: List[str] = []
    p_means: List[np.ndarray] = []
    p_covs: List[np.ndarray] = []
    p_quals: List[float] = []
    all_have_prior = True
    skin_tones: List[str] = []
    sites: List[str] = []
    skipped = 0

    def _opt_float(row: Dict[str, str], key: str) -> Optional[float]:
        raw = (row.get(key) or "").strip()
        if not raw:
            return None
        try:
            v = float(raw)
            return v if np.isfinite(v) else None
        except ValueError:
            return None

    with open(mpath, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pid = (row.get("patient_id") or "").strip()
            ref_sbp = _opt_float(row, "ref_sbp")
            ref_dbp = _opt_float(row, "ref_dbp")
            wf_raw = (row.get("waveform_path") or "").strip()
            if not pid or ref_sbp is None or ref_dbp is None or not wf_raw:
                skipped += 1
                continue

            wf_path = Path(wf_raw)
            if not wf_path.is_absolute():
                wf_path = base_dir / wf_path
            if not wf_path.exists():
                skipped += 1
                continue

            try:
                if wf_path.suffix.lower() in (".bin", ".ctb1"):
                    pkt = decode_packet(wf_path.read_bytes())
                    ecg = np.asarray(pkt.ecg, dtype=np.float64)
                    ppg = np.asarray(pkt.ppg, dtype=np.float64)
                    fs = float(pkt.metadata.sample_rate_hz)
                else:
                    with np.load(wf_path) as wf:
                        ecg = np.asarray(wf["ecg"], dtype=np.float64).ravel()
                        ppg = np.asarray(wf["ppg"], dtype=np.float64).ravel()
                        fs = float(wf["fs"]) if "fs" in wf.files else (_opt_float(row, "fs") or 125.0)
                f_vec, info = extract_features_with_quality(ecg, ppg, fs=fs)
                if not np.all(np.isfinite(f_vec)):
                    skipped += 1
                    continue
            except Exception:
                skipped += 1
                continue

            # Optional EHR prior from intake cuff + demographics/labs
            prior_sbp = _opt_float(row, "prior_sbp")
            prior_dbp = _opt_float(row, "prior_dbp")
            if prior_sbp is not None and prior_dbp is not None:
                st: Dict[str, Any] = {"sbp": prior_sbp, "dbp": prior_dbp}
                for csv_k, ehr_k in (
                    ("prior_hr", "heart_rate"),
                    ("age", "age"),
                    ("creatinine", "creatinine"),
                    ("total_chol", "total_chol"),
                    ("hdl", "hdl"),
                ):
                    val = _opt_float(row, csv_k)
                    if val is not None:
                        st[ehr_k] = val
                ctx: Dict[str, Any] = {}
                if (row.get("sex") or "").strip():
                    ctx["sex"] = row["sex"].strip()
                for bkey in ("smoker", "diabetes", "bp_treated"):
                    if (row.get(bkey) or "").strip().lower() in ("1", "true", "yes"):
                        ctx[bkey] = True
                built = _build_prior_from_dict(pid, st, context=ctx)
                if built is not None:
                    p_means.append(built[0])
                    p_covs.append(built[1])
                    p_quals.append(built[2])
                else:
                    all_have_prior = False
            else:
                all_have_prior = False

            feats_list.append(f_vec)
            quals_list.append(float(info.get("quality", 0.5)))
            bp_list.append([ref_sbp, ref_dbp])
            ref_hr = _opt_float(row, "ref_hr")
            hr_list.append(ref_hr if ref_hr is not None else float("nan"))
            pids_list.append(pid)
            skin_tones.append((row.get("fitzpatrick_skin_tone") or "unspecified").strip())
            sites.append((row.get("site") or "default").strip())

    if not feats_list:
        raise ValueError(f"No valid recordings loaded from {mpath} (skipped={skipped})")

    subgroups: Dict[str, np.ndarray] = {}
    if any(s != "unspecified" for s in skin_tones):
        subgroups["fitzpatrick_skin_tone"] = np.asarray(skin_tones, dtype=object)
    if len(set(sites)) > 1:
        subgroups["site"] = np.asarray(sites, dtype=object)

    has_valid_hr = any(np.isfinite(hr_list))
    use_priors = all_have_prior and len(p_means) == len(feats_list)
    return BenchmarkDataset(
        name="hardware_pilot",
        protocol="hardware_pilot",
        validation_status="hardware_pilot",
        features=np.vstack(feats_list),
        labels_bp=np.asarray(bp_list, dtype=np.float64),
        patient_ids=np.asarray(pids_list, dtype=object),
        feature_quality=np.asarray(quals_list, dtype=np.float64),
        labels_hr=np.asarray(hr_list, dtype=np.float64) if has_valid_hr else None,
        prior_mean=np.vstack(p_means) if use_priors else None,
        prior_cov=np.stack(p_covs, axis=0) if use_priors else None,
        prior_quality=np.asarray(p_quals, dtype=np.float64) if use_priors else None,
        subgroups=subgroups,
        source_path=str(mpath),
        notes=[
            "Paired ESP32 + ADS1292R + MAX30102 hardware recordings against reference cuff.",
            f"Loaded {len(feats_list)} recordings (skipped {skipped}).",
        ],
    )


# ---------------------------------------------------------------------------
# 7. External Real Hospital Benchmark: VitalDB (CalFree & Full-EHR CalBased)
# ---------------------------------------------------------------------------
def load_vitaldb_calfree(
    path: str | Path = DEFAULT_VITALDB_TEST,
    train_path: Optional[str | Path] = DEFAULT_VITALDB_TRAIN,
) -> BenchmarkDataset:
    """Load external VitalDB cohort for zero-shot CalFree evaluation."""
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(
            f"VitalDB cohort not found at {fpath}. Run `python -m benchmark.fetch_vitaldb` first."
        )
    with np.load(fpath, allow_pickle=True) as d:
        features = np.asarray(d["features"], dtype=np.float64)
        feat_q = np.asarray(d["feature_quality"], dtype=np.float64)
        labels_bp = np.asarray(d["labels_bp"], dtype=np.float64)[:, :2]
        labels_hr = np.asarray(d["hr"], dtype=np.float64) if "hr" in d.files else None
        patient_ids = np.asarray([str(p) for p in d["patient_ids"]], dtype=object)
        subgroups: Dict[str, np.ndarray] = {}
        if "hypertension" in d.files:
            subgroups["hypertension"] = np.asarray(
                ["htn" if bool(v) else "no_htn" for v in d["hypertension"]], dtype=object
            )
        if "sex" in d.files:
            subgroups["sex"] = np.asarray([str(v) for v in d["sex"]], dtype=object)

    ref_bp, train_pids = (None, None)
    if train_path and Path(train_path).exists() and Path(train_path).resolve() != fpath.resolve():
        ref_bp, train_pids = _train_reference_bp(Path(train_path))
        if ref_bp is None:
            with np.load(train_path, allow_pickle=True) as td:
                if "labels_bp" in td.files:
                    ref_bp = np.mean(np.asarray(td["labels_bp"], dtype=np.float64)[:, :2], axis=0)

    return BenchmarkDataset(
        name="vitaldb_calfree",
        protocol="calfree",
        validation_status="real_data_evaluation",
        features=features,
        labels_bp=labels_bp,
        patient_ids=patient_ids,
        feature_quality=feat_q,
        labels_hr=labels_hr,
        reference_population_bp=ref_bp,
        train_patient_ids=train_pids,
        subgroups=subgroups,
        source_path=str(fpath),
        notes=[
            "External cross-hospital real surgical cohort from VitalDB (Seoul National University Hospital).",
            "Synchronized 500 Hz -> 125 Hz SNUADC ECG_II, PLETH, and ART waveforms; calibration-free.",
        ],
    )


def load_vitaldb_ehr_calbased(
    path: str | Path = DEFAULT_VITALDB_TEST,
    train_path: Optional[str | Path] = DEFAULT_VITALDB_TRAIN,
) -> BenchmarkDataset:
    """External VitalDB benchmark with FULL REAL EHR (age, sex, height, weight,
    creatinine/eGFR, HTN, DM) + segment-0 BP/HR calibration prior.

    Evaluates strictly on held-out segments ``1..K-1`` per unseen surgical patient.
    """
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(
            f"VitalDB cohort not found at {fpath}. Run `python -m benchmark.fetch_vitaldb` first."
        )
    with np.load(fpath, allow_pickle=True) as d:
        features = np.asarray(d["features"], dtype=np.float64)
        feat_q = np.asarray(d["feature_quality"], dtype=np.float64)
        labels_bp = np.asarray(d["labels_bp"], dtype=np.float64)[:, :2]
        labels_hr = np.asarray(d["hr"], dtype=np.float64)
        patient_ids = np.asarray([str(p) for p in d["patient_ids"]], dtype=object)
        ages = np.asarray(d["age"], dtype=np.float64)
        sexes = np.asarray([str(s) for s in d["sex"]], dtype=object)
        heights = np.asarray(d["height_cm"], dtype=np.float64) if "height_cm" in d.files else None
        weights = np.asarray(d["weight_kg"], dtype=np.float64) if "weight_kg" in d.files else None
        crs = np.asarray(d["creatinine"], dtype=np.float64) if "creatinine" in d.files else None
        htns = np.asarray(d["hypertension"], dtype=bool) if "hypertension" in d.files else None
        dms = np.asarray(d["diabetes"], dtype=bool) if "diabetes" in d.files else None

    by_pat: Dict[str, List[int]] = {}
    for idx, pid in enumerate(patient_ids):
        by_pat.setdefault(str(pid), []).append(idx)

    keep, pms, pcs, pqs = [], [], [], []
    skipped = 0
    for pid, idxs in by_pat.items():
        if len(idxs) < 2:
            skipped += 1
            continue
        a = idxs[0]
        st: Dict[str, Any] = {
            "sbp": float(labels_bp[a, 0]),
            "dbp": float(labels_bp[a, 1]),
            "heart_rate": float(labels_hr[a]),
            "age": float(ages[a]),
        }
        if heights is not None and np.isfinite(heights[a]):
            st["height_cm"] = float(heights[a])
        if weights is not None and np.isfinite(weights[a]):
            st["weight_kg"] = float(weights[a])
        if crs is not None and np.isfinite(crs[a]):
            st["creatinine"] = float(crs[a])
        ctx: Dict[str, Any] = {"sex": str(sexes[a])}
        if htns is not None:
            ctx["bp_treated"] = bool(htns[a])
        if dms is not None:
            ctx["diabetes"] = bool(dms[a])

        built = _build_prior_from_dict(pid, st, context=ctx)
        if built is None:
            skipped += 1
            continue
        for seg_idx in idxs[1:]:
            keep.append(seg_idx)
            pms.append(built[0])
            pcs.append(built[1])
            pqs.append(built[2])

    if not keep:
        raise ValueError("No valid VitalDB EHR CalBased patients constructed")
    sel = np.asarray(keep, dtype=np.int64)

    subgroups: Dict[str, np.ndarray] = {}
    if htns is not None:
        subgroups["hypertension"] = np.asarray(["htn" if bool(v) else "no_htn" for v in htns[sel]], dtype=object)
    subgroups["sex"] = sexes[sel]

    ref_bp, train_pids = (None, None)
    if train_path and Path(train_path).exists() and Path(train_path).resolve() != fpath.resolve():
        ref_bp, train_pids = _train_reference_bp(Path(train_path))
        if ref_bp is None:
            with np.load(train_path, allow_pickle=True) as td:
                if "labels_bp" in td.files:
                    ref_bp = np.mean(np.asarray(td["labels_bp"], dtype=np.float64)[:, :2], axis=0)

    return BenchmarkDataset(
        name="vitaldb_ehr_calbased",
        protocol="paired_ehr",
        validation_status="real_data_evaluation",
        features=features[sel],
        labels_bp=labels_bp[sel],
        patient_ids=patient_ids[sel],
        feature_quality=feat_q[sel],
        labels_hr=labels_hr[sel],
        prior_mean=np.vstack(pms),
        prior_cov=np.stack(pcs, axis=0),
        prior_quality=np.asarray(pqs, dtype=np.float64),
        reference_population_bp=ref_bp,
        train_patient_ids=train_pids,
        subgroups=subgroups,
        source_path=str(fpath),
        notes=[
            "External cross-hospital VitalDB cohort with FULL REAL EHR (age, sex, height, weight, creatinine/eGFR, HTN, DM) + seg-0 BP/HR.",
            f"Evaluated strictly on held-out segments 1..K-1 (skipped {skipped} patients).",
        ],
    )

