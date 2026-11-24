"""Generate a synthetic patient cohort with repeated visits.

Why: the repository has no paired EHR + ECG/PPG + reference-BP dataset, so the
prior-aware path cannot be trained or ablated on real data. 

  * latent physiology theta = [R, C, HR, SV] is sampled inside the same
    physiological box as the solver, then the EXACT numerical Windkessel
    solver produces SBP/DBP/MAP/PP ;
  * each patient has an identity, a baseline scenario, and repeated visits
    with AR(1) drift, so patient-level and temporal splits are meaningful;
  * the EHR record is built from NOISY measured BP/HR (not from theta) and is
    passed through the real `compile_ehr_record` -> `build_ehr_prior` path;
  * ECG/PPG come from the same generator used for pretraining, with optional
    motion artifact, and features are extracted by the production extractor.


Usage
-----
    python -m training.synthetic_cohort --patients 120 --out data/synthetic/cohort_v1

Outputs `{train,val,test}.npz` plus `manifest.json`. Splits group by patient
(no patient crosses splits); visit order is preserved for temporal work.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ehr.clinical_scores import bp_category
from ehr.pipeline import compile_ehr_record
from ehr.prior_builder import PriorBuildError, build_ehr_prior
from physiology.numerical_windkessel import (
    C_RANGE,
    HR_RANGE,
    R_RANGE,
    SV_RANGE,
    is_plausible,
    simulate,
)
from sensor.feature_extraction import extract_features_with_quality
from sensor.synthetic import FS, SEG_SAMPLES, build_synthetic_ecg_ppg
from training.manifest import artifact_entry, build_manifest, write_manifest
from training.splits import grouped_split

COHORT_VERSION = "synthetic-cohort-v1"
FEATURE_VERSION = "sensor-features-v1"

SCENARIOS = ("normal", "elevated", "stage1", "stage2", "crisis")
# Target proportions (crisis is deliberately oversampled for gate coverage).
SCENARIO_PROPORTIONS = {
    "normal": 0.28,
    "elevated": 0.18,
    "stage1": 0.27,
    "stage2": 0.17,
    "crisis": 0.10,
}
CATEGORY_TO_SCENARIO = {
    "Normal": "normal",
    "Elevated": "elevated",
    "Hypertension Stage 1": "stage1",
    "Hypertension Stage 2": "stage2",
    "Hypertensive Crisis": "crisis",
}
SCENARIO_SEVERITY = {
    "normal": 0.10, "elevated": 0.30, "stage1": 0.50,
    "stage2": 0.75, "crisis": 0.95,
}
SEX_CODE = {"F": 0.0, "M": 1.0}
STATIC_FIELDS = (
    "age", "sex_code", "sbp", "dbp", "heart_rate", "weight_kg",
    "height_cm", "creatinine", "bmi", "bp_treated", "smoker",
    "diabetes", "stroke_volume_ml",
)
BASE_TIMESTAMP = 1_704_067_200.0   # 2024-01-01T00:00:00Z
DAY = 86_400.0
VISIT_SPACING_DAYS = (90.0, 365.0)


def _classify(sbp: float, dbp: float) -> str:
    return CATEGORY_TO_SCENARIO[bp_category(float(sbp), float(dbp))]


def _sample_theta(rng: np.random.RandomState) -> np.ndarray:
    return np.array([
        rng.uniform(*R_RANGE), rng.uniform(*C_RANGE),
        rng.uniform(*HR_RANGE), rng.uniform(*SV_RANGE),
    ], dtype=np.float64)


def _candidate_pool(rng: np.random.RandomState,
                    targets: Dict[str, int],
                    max_attempts: int) -> Dict[str, List[Tuple[np.ndarray,
                                                               np.ndarray]]]:
    """Draw plausible (theta, x_bar) pairs until each scenario has enough.

    Rejection sampling is mandatory: individually plausible R/C/HR/SV draws
    can still produce an impossible pressure. Candidates are bucketed by the
    exact solver's guideline category, so the scenario label is never
    asserted -- it is measured.
    """
    buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {
        name: [] for name in SCENARIOS}
    attempts = 0
    while attempts < max_attempts and any(
            len(buckets[name]) < targets[name] for name in SCENARIOS):
        theta = _sample_theta(rng)
        attempts += 1
        x_bar = simulate(*theta)
        if not is_plausible(x_bar):
            continue
        name = _classify(x_bar[0], x_bar[1])
        if len(buckets[name]) < targets[name]:
            buckets[name].append((theta, np.asarray(x_bar, dtype=np.float64)))
    for name in SCENARIOS:
        if len(buckets[name]) < targets[name]:
            # Fill a short bucket by jittering an existing candidate. The
            # jittered draw is re-simulated, so it still cannot be impossible.
            if buckets[name]:
                while len(buckets[name]) < targets[name]:
                    base, _ = buckets[name][rng.randint(len(buckets[name]))]
                    jitter = np.exp(rng.normal(0.0, 0.02, size=4))
                    theta = np.clip(base * jitter, [R_RANGE[0], C_RANGE[0],
                                                    HR_RANGE[0], SV_RANGE[0]],
                                    [R_RANGE[1], C_RANGE[1], HR_RANGE[1],
                                     SV_RANGE[1]])
                    x_bar = simulate(*theta)
                    if is_plausible(x_bar):
                        buckets[name].append(
                            (theta, np.asarray(x_bar, dtype=np.float64)))
    return buckets


def _sample_profile(rng: np.random.RandomState, scenario: str
                    ) -> Dict[str, Any]:
    severity = SCENARIO_SEVERITY[scenario]
    age = float(np.clip(rng.normal(42.0 + 28.0 * severity, 12.0), 18, 90))
    sex = "M" if rng.rand() < 0.5 else "F"
    bmi = float(np.clip(rng.normal(26.0 + 4.0 * severity, 4.0), 17, 45))
    height = float(np.clip(rng.normal(176.0 if sex == "M" else 163.0, 7.0),
                           145, 205))
    weight = bmi * (height / 100.0) ** 2
    creatinine = float(np.clip(
        rng.lognormal(np.log(0.85 + 0.35 * severity), 0.20), 0.4, 4.0))
    return {
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "height_cm": height,
        "weight_kg": weight,
        "creatinine": creatinine,
        "smoker": bool(rng.rand() < 0.12 + 0.18 * severity),
        "diabetes": bool(rng.rand() < 0.06 + 0.22 * severity),
        "bp_treated": bool(rng.rand() < 0.25 + 0.40 * severity),
        "race": str(rng.choice(["white", "black", "asian", "other"],
                               p=[0.62, 0.16, 0.15, 0.07])),
    }


def _drift_theta(rng: np.random.RandomState, base: np.ndarray,
                 treated: bool) -> np.ndarray:
    """One AR(1)-style visit: parameters stay near the patient's baseline."""
    drift = np.exp(rng.normal(0.0, [0.035, 0.035, 0.025, 0.045]))
    theta = base * drift
    if treated:
        theta[0] *= 0.94      # vasodilator-like reduction in resistance
        theta[1] *= 1.04      # slight compliance increase
    return np.clip(theta,
                   [R_RANGE[0], C_RANGE[0], HR_RANGE[0], SV_RANGE[0]],
                   [R_RANGE[1], C_RANGE[1], HR_RANGE[1], SV_RANGE[1]])


def _measure(rng: np.random.RandomState, x_bar: np.ndarray,
             hr: float) -> Tuple[float, float, float]:
    """Cuff-like measurement noise -- the EHR sees this, never theta."""
    sbp = float(np.clip(x_bar[0] + rng.normal(0.0, 5.0), 70, 230))
    dbp = float(np.clip(x_bar[1] + rng.normal(0.0, 3.0), 35, 140))
    measured_hr = float(np.clip(hr + rng.normal(0.0, 4.0),
                                HR_RANGE[0], HR_RANGE[1]))
    return sbp, dbp, measured_hr


def _static_row(profile: Dict[str, Any], sbp: float, dbp: float,
                hr: float, measured_sv: Optional[float]) -> Tuple[Dict[str, Any],
                                                                  np.ndarray]:
    static = {
        "age": round(float(profile["age"]), 1),
        "sex": profile["sex"],
        "sbp": round(float(sbp), 1),
        "dbp": round(float(dbp), 1),
        "heart_rate": round(float(hr), 1),
        "weight_kg": round(float(profile["weight_kg"]), 1),
        "height_cm": round(float(profile["height_cm"]), 1),
        "creatinine": round(float(profile["creatinine"]), 2),
    }
    if measured_sv is not None:
        static["stroke_volume_ml"] = round(float(measured_sv), 1)
    row = np.array([
        static["age"], SEX_CODE[profile["sex"]], static["sbp"],
        static["dbp"], static["heart_rate"], static["weight_kg"],
        static["height_cm"], static["creatinine"], profile["bmi"],
        float(profile["bp_treated"]), float(profile["smoker"]),
        float(profile["diabetes"]),
        float(measured_sv) if measured_sv is not None else np.nan,
    ], dtype=np.float32)
    return static, row


def generate_cohort(patients: int = 120, visits_min: int = 2,
                    visits_max: int = 4, seed: int = 0,
                    candidate_multiplier: int = 40,
                    artifact_fraction: float = 0.05,
                    verbose: bool = True) -> Dict[str, Any]:
    """Generate the cohort in memory, split by patient, and return arrays."""
    if patients < 5:
        raise ValueError("patients must be >= 5")
    if not (1 <= visits_min <= visits_max):
        raise ValueError("require 1 <= visits_min <= visits_max")

    rng = np.random.RandomState(seed)
    targets = {name: max(1, int(round(patients * frac)))
               for name, frac in SCENARIO_PROPORTIONS.items()}
    # The rounded targets can exceed `patients` by one or two; fix the largest.
    while sum(targets.values()) > patients:
        targets[max(targets, key=targets.get)] -= 1
    while sum(targets.values()) < patients:
        targets["normal"] += 1

    max_attempts = max(patients * candidate_multiplier, 2_000)
    if verbose:
        print(f"Sampling candidate pool (targets={targets})...")
    buckets = _candidate_pool(rng, targets, max_attempts)
    if verbose:
        counts = {k: len(v) for k, v in buckets.items()}
        print(f"  candidates: {counts}")

    available = [name for name in SCENARIOS if buckets[name]]
    if not available:
        raise RuntimeError("candidate pool is empty; increase max_attempts")
    patient_scenarios: List[str] = []
    for name in SCENARIOS:
        patient_scenarios.extend([name] * min(targets[name],
                                              len(buckets[name])))
    while len(patient_scenarios) < patients:
        patient_scenarios.append(available[rng.randint(len(available))])
    rng.shuffle(patient_scenarios)

    rows: Dict[str, List[Any]] = {
        "ecg": [], "ppg": [], "theta_true": [], "x_bar": [], "labels": [],
        "measured_bp": [], "prior_mean": [], "prior_cov": [],
        "prior_quality": [], "features": [], "feature_quality": [],
        "feature_flags": [], "static": [], "patient_ids": [],
        "session_ids": [], "scenario": [], "baseline_scenario": [],
        "visit_index": [], "timestamp": [], "record_status": [],
        "corrupted": [], "true_ptt": [],
    }
    cursor = {name: 0 for name in SCENARIOS}

    for p in range(patients):
        pid = f"S{p:05d}"
        scenario = patient_scenarios[p]
        if cursor[scenario] >= len(buckets[scenario]):
            scenario = max(available,
                           key=lambda n: len(buckets[n]) - cursor[n])
        bucket = buckets[scenario]
        base_theta, _ = bucket[cursor[scenario] % len(bucket)]
        cursor[scenario] += 1
        profile = _sample_profile(rng, scenario)
        n_visits = int(rng.randint(visits_min, visits_max + 1))
        patient_age = profile["age"]

        visit_time = BASE_TIMESTAMP + float(rng.uniform(0, 180) * DAY)
        for v in range(n_visits):
            theta = _drift_theta(rng, base_theta, profile["bp_treated"])
            x_bar = np.asarray(simulate(*theta), dtype=np.float64)
            if not is_plausible(x_bar):
                theta = base_theta.copy()
                x_bar = np.asarray(simulate(*theta), dtype=np.float64)

            measured_sbp, measured_dbp, measured_hr = _measure(
                rng, x_bar, theta[2])
            visit_scenario = _classify(x_bar[0], x_bar[1])
            measured_sv = None
            if rng.rand() < 0.20:
                measured_sv = float(np.clip(
                    theta[3] * np.exp(rng.normal(0.0, 0.06)), SV_RANGE[0],
                    SV_RANGE[1]))
            static, static_row = _static_row(
                dict(profile, age=patient_age + (visit_time - BASE_TIMESTAMP)
                     / (365.25 * DAY)),
                measured_sbp, measured_dbp, measured_hr, measured_sv)
            context = {
                "race": profile["race"], "smoker": profile["smoker"],
                "diabetes": profile["diabetes"],
                "bp_treated": profile["bp_treated"],
            }
            record = compile_ehr_record(
                patient_id=pid,
                record_id=f"{pid}-v{v:02d}",
                measurement_timestamp=visit_time,
                structured_static=static,
                context=context,
                source="synthetic_cohort",
            )
            try:
                prior = build_ehr_prior(record, as_of=visit_time)
            except PriorBuildError:
                # A generated record always has BP, so this should not happen;
                # skip rather than fabricate a prior.
                continue

            corrupted = bool(rng.rand() < artifact_fraction)
            wf_seed = int(rng.randint(0, 2 ** 31 - 1))
            ecg, ppg, true_ptt = build_synthetic_ecg_ppg(
                *theta, seed=wf_seed)
            if corrupted:
                ppg = (ppg * 0.05 +
                       rng.normal(0, 0.02, size=ppg.shape)).astype(np.float32)
            features, info = extract_features_with_quality(ecg, ppg, fs=FS)

            rows["ecg"].append(ecg)
            rows["ppg"].append(ppg)
            rows["theta_true"].append(theta.astype(np.float32))
            rows["x_bar"].append(x_bar.astype(np.float32))
            rows["labels"].append(x_bar[:2].astype(np.float32))
            rows["measured_bp"].append(
                np.array([measured_sbp, measured_dbp], dtype=np.float32))
            rows["prior_mean"].append(
                np.asarray(prior.mean, dtype=np.float32))
            rows["prior_cov"].append(
                np.asarray(prior.covariance, dtype=np.float32))
            rows["prior_quality"].append(float(prior.quality))
            rows["features"].append(features)
            rows["feature_quality"].append(float(info["quality"]))
            rows["feature_flags"].append([
                info["hr_fallback"], info["ptt_fallback"],
                info["rhythm_irregular"]])
            rows["static"].append(static_row)
            rows["patient_ids"].append(pid)
            rows["session_ids"].append(record.record_id)
            rows["scenario"].append(visit_scenario)
            rows["baseline_scenario"].append(scenario)
            rows["visit_index"].append(v)
            rows["timestamp"].append(visit_time)
            rows["record_status"].append(record.status)
            rows["corrupted"].append(corrupted)
            rows["true_ptt"].append(float(true_ptt))

            visit_time += float(rng.uniform(*VISIT_SPACING_DAYS) * DAY)

        if verbose and (p + 1) % 25 == 0:
            print(f"  built {p + 1}/{patients} patients")

    arrays = {
        "ecg": np.stack(rows["ecg"]).astype(np.float32),
        "ppg": np.stack(rows["ppg"]).astype(np.float32),
        "theta_true": np.stack(rows["theta_true"]).astype(np.float32),
        "x_bar": np.stack(rows["x_bar"]).astype(np.float32),
        "labels": np.stack(rows["labels"]).astype(np.float32),
        "measured_bp": np.stack(rows["measured_bp"]).astype(np.float32),
        "prior_mean": np.stack(rows["prior_mean"]).astype(np.float32),
        "prior_cov": np.stack(rows["prior_cov"]).astype(np.float32),
        "prior_quality": np.asarray(rows["prior_quality"], dtype=np.float32),
        "features": np.stack(rows["features"]).astype(np.float32),
        "feature_quality": np.asarray(rows["feature_quality"],
                                      dtype=np.float32),
        "feature_flags": np.asarray(rows["feature_flags"], dtype=bool),
        "static": np.stack(rows["static"]).astype(np.float32),
        "static_fields": np.asarray(STATIC_FIELDS),
        "patient_ids": np.asarray(rows["patient_ids"]),
        "session_ids": np.asarray(rows["session_ids"]),
        "scenario": np.asarray(rows["scenario"]),
        "baseline_scenario": np.asarray(rows["baseline_scenario"]),
        "visit_index": np.asarray(rows["visit_index"], dtype=np.int16),
        "timestamp": np.asarray(rows["timestamp"], dtype=np.float64),
        "record_status": np.asarray(rows["record_status"]),
        "corrupted": np.asarray(rows["corrupted"], dtype=bool),
        "true_ptt": np.asarray(rows["true_ptt"], dtype=np.float32),
        "cohort_version": np.asarray(COHORT_VERSION),
        "feature_version": np.asarray(FEATURE_VERSION),
        "fs": np.asarray(float(FS)),
        "window_seconds": np.asarray(SEG_SAMPLES / FS),
    }
    return arrays


def _subset(arrays: Dict[str, Any], idx: np.ndarray) -> Dict[str, Any]:
    n_rows = len(arrays["patient_ids"])
    out: Dict[str, Any] = {}
    for key, value in arrays.items():
        arr = np.asarray(value)
        if arr.ndim == 0 or arr.shape[0] != n_rows:
            out[key] = arr
        else:
            out[key] = arr[idx]
    return out


def write_cohort(arrays: Dict[str, Any], out_dir: str, seed: int,
                 patients: int, visits_min: int, visits_max: int,
                 train_frac: float = 0.70, val_frac: float = 0.15) -> str:
    os.makedirs(out_dir, exist_ok=True)
    train_idx, val_idx, test_idx = grouped_split(
        arrays["patient_ids"], train_frac=train_frac, val_frac=val_frac,
        seed=seed)
    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    paths = []
    n_train = 0
    for name, idx in splits.items():
        path = os.path.join(out_dir, f"{name}.npz")
        np.savez(path, **_subset(arrays, idx))
        paths.append(path)
        if name == "train":
            n_train = len(idx)

    metrics: Dict[str, Any] = {
        "patients": patients,
        "visits": int(len(arrays["patient_ids"])),
        "train_rows": int(n_train),
        "val_rows": int(len(val_idx)),
        "test_rows": int(len(test_idx)),
        "scenario_counts": {
            name: int(np.sum(arrays["scenario"] == name))
            for name in SCENARIOS},
        "baseline_scenario_counts": {
            name: int(np.sum(arrays["baseline_scenario"] == name))
            for name in SCENARIOS},
        "corrupted_windows": int(np.sum(arrays["corrupted"])),
        "prior_quality_mean": float(np.mean(arrays["prior_quality"])),
        "feature_quality_mean": float(np.mean(arrays["feature_quality"])),
    }
    manifest = build_manifest(
        "synthetic_cohort_v1",
        artifacts=[artifact_entry(p, "npz", "synthetic_only",
                                  "synthetic cohort split") for p in paths],
        data={"cohort_version": COHORT_VERSION,
              "feature_version": FEATURE_VERSION,
              "fs": float(FS),
              "window_seconds": float(SEG_SAMPLES / FS)},
        config={"patients": patients, "visits_min": visits_min,
                "visits_max": visits_max, "train_frac": train_frac,
                "val_frac": val_frac,
                "scenario_proportions": SCENARIO_PROPORTIONS},
        seeds={"global": seed},
        metrics=metrics,
        validation_status="synthetic_only",
        notes=[
            "Synthetic physiology, not clinical data. R/C/SV are not",
            "recoverable identifiers; use this for pipeline/gate testing.",
            "Splits are grouped by patient; visit order is preserved.",
            "The EHR prior is built from noisy measured BP/HR, not theta.",
        ],
    )
    manifest_path = os.path.join(out_dir, "manifest.json")
    write_manifest(manifest_path, manifest)
    return manifest_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a reproducible synthetic CardioTwin cohort.")
    parser.add_argument("--patients", type=int, default=120)
    parser.add_argument("--visits-min", type=int, default=2)
    parser.add_argument("--visits-max", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate-multiplier", type=int, default=40)
    parser.add_argument("--artifact-fraction", type=float, default=0.05)
    parser.add_argument("--out", default="data/synthetic/cohort_v1")
    args = parser.parse_args(argv)

    started = time.time()
    arrays = generate_cohort(
        patients=args.patients, visits_min=args.visits_min,
        visits_max=args.visits_max, seed=args.seed,
        candidate_multiplier=args.candidate_multiplier,
        artifact_fraction=args.artifact_fraction)
    path = write_cohort(arrays, args.out, args.seed, args.patients,
                        args.visits_min, args.visits_max)
    elapsed = time.time() - started
    print(f"Wrote {len(arrays['patient_ids'])} visits to {args.out} "
          f"in {elapsed:.1f}s")
    print(f"Manifest: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
