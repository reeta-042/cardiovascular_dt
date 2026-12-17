"""Run from the repository root with python -m benchmark.cardiosynx_audit.

Print aggregate results only. Use the local data and archived NumPy weights.
The observation service probes run in a temporary in-memory patient store.
"""

import os
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from app.errors import StageError
from benchmark import adapters, runner
from benchmark.metrics import windkessel_pressures_batch
from ehr.clinical_scores import bp_category
from ehr.pipeline import compile_ehr_record
from ehr.prior_builder import build_ehr_prior
from physiology.numerical_windkessel import simulate, simulate_to_trace
from sensor.feature_extraction import extract_features_with_quality
from twin import sensor_observation
from twin.state_schema import EHRUpdateEvent

ROOT = adapters.ROOT
V2A = ROOT / "archived_models/v2_candidates/cardiosynx_v2a_mimic_only_weights.npz"


def groups(ids):
    return [np.flatnonzero(ids == pid) for pid in np.unique(ids)]


def fit_intake_only(path, label_key, test_ids):
    """OLS per cohort. One row per training patient, one constant prediction per test patient."""
    with np.load(path) as data:
        ids = data["patient_ids"]
        assert set(ids).isdisjoint(test_ids)
        bp = data[label_key][:, :2].astype(float)
        hr = data["hr"]
    rows = [g for g in groups(ids) if len(g) >= 2]
    x = np.array([[1, *bp[g[0]], hr[g[0]]] for g in rows])
    y = np.array([bp[g[1:]].mean(axis=0) for g in rows])
    return np.linalg.lstsq(x, y, rcond=None)[0]


def recompute_quality(dataset, indices):
    with np.load(adapters.DEFAULT_MIMIC_DIR / "test.npz") as data:
        assert np.array_equal(data["patient_ids"][indices], dataset.patient_ids)
        assert np.array_equal(data["labels"][indices, :2], dataset.labels_bp)
        ecg, ppg, fs = data["ecg"], data["ppg"], float(data["fs"])
        map_reference = data["abp"].mean(axis=1)[indices]
    quality = []
    for j, i in enumerate(indices):
        features, info = extract_features_with_quality(ecg[i], ppg[i], fs)
        np.testing.assert_allclose(features, dataset.features[j], atol=1e-5)
        quality.append(info["quality"])
    print("MIMIC quality quartiles", np.percentile(quality, [25, 50, 75]))
    return replace(dataset, feature_quality=np.array(quality)), map_reference


def intake_only_prior(dataset, intake):
    priors = {}
    for pid, (_, sbp, dbp, hr) in zip(dataset.patient_ids, intake):
        if pid not in priors:
            priors[pid] = adapters._build_prior_from_dict(
                str(pid), dict(sbp=float(sbp), dbp=float(dbp), heart_rate=float(hr))
            )
    means, covs, quality = zip(*(priors[pid] for pid in dataset.patient_ids))
    return replace(dataset, prior_mean=np.stack(means), prior_cov=np.stack(covs),
                   prior_quality=np.array(quality))


def learned(dataset, weights):
    # The serving cache uses a fixed key even when the weights file changes.
    with patch.object(sensor_observation, "CARDIOSYNX_WEIGHTS_PATH", str(weights)), \
            patch.dict(sensor_observation._CACHE, clear=True):
        print(weights.name, runner.artifact_fingerprints()["cardiosynx_weights"]["sha256"])
        return runner._predict_prior_aware_model(dataset)


def compare(dataset, raw, train, label_key):
    y = dataset.labels_bp
    ids = dataset.patient_ids
    patients, inverse = np.unique(ids, return_inverse=True)
    patient_rows = groups(ids)
    first = {raw.patient_ids[g[0]]: g[0] for g in groups(raw.patient_ids)}
    anchors = np.array([first[p] for p in ids])
    kept = np.concatenate([np.flatnonzero(raw.patient_ids == p)[1:]
                           for p in dict.fromkeys(raw.patient_ids)])
    assert np.array_equal(raw.features[kept], dataset.features)
    assert np.array_equal(raw.labels_bp[kept], y)
    intake = np.column_stack((np.ones(len(y)), raw.labels_bp[anchors], raw.labels_hr[anchors]))
    high, low = y[:, 0] >= 140, y[:, 0] < 90
    print(dataset.name, len(patients), "patients", len(y), "windows")
    print("high/low windows and contributing patients", high.sum(), low.sum(),
          len(set(ids[high])), len(set(ids[low])))
    print("first HR feature MAE", abs(dataset.features[:, 0] - dataset.labels_hr).mean())
    print("outside HR bounds", np.sum((dataset.labels_hr < 45) | (dataset.labels_hr > 140)))
    sampling = np.random.default_rng(42).integers(0, len(patients), (5000, len(patients)))
    draws = {}

    def means(values):
        return np.stack([values[g].mean(axis=0) for g in patient_rows])

    centered = y - means(y)[inverse]

    def score(name, pred):
        error = pred - y
        patient_mse = (means(error) ** 2).mean(axis=1)
        draws[name] = np.sqrt(patient_mse[sampling].mean(axis=1))
        residual = pred - means(pred)[inverse]
        within = [np.corrcoef(residual[:, i], centered[:, i])[0, 1]
                  if residual[:, i].std() > 1e-8 else None for i in (0, 1)]
        pos, neg = pred[:, 0] >= 140, pred[:, 0] < 90
        print(name, "patient/window RMSE", round(np.sqrt(patient_mse.mean()), 3),
              round(np.sqrt((error ** 2).mean()), 3), "MAE", abs(error).mean(axis=0),
              "within r", [round(r, 3) if r is not None else None for r in within],
              "SD ratio", residual.std(axis=0) / centered.std(axis=0),
              "high TP/FP, low TP/FP", sum(pos & high), sum(pos & ~high),
              sum(neg & low), sum(neg & ~low), flush=True)

    score("repeat intake", intake[:, 1:3])
    score("linear intake", intake @ fit_intake_only(train, label_key, set(ids)))
    sensor = runner._predict_sensor_only(dataset)
    score("sensor", windkessel_pressures_batch(sensor)[:, :2])
    score("v2a", windkessel_pressures_batch(learned(dataset, V2A))[:, :2])
    v2b = ROOT / "cardiosynx_weights.npz"
    prediction = windkessel_pressures_batch(learned(dataset, v2b))
    score("v2b", prediction[:, :2])
    print("v2b within 5/10/15", [(abs(prediction[:, :2] - y) <= k).mean(axis=0)
                                  for k in (5, 10, 15)])
    fused = runner._predict_bayesian_fusion(dataset, sensor)
    score("Bayesian benchmark", windkessel_pressures_batch(fused)[:, :2])
    if dataset.name == "mimic_bp_calbased":
        live, map_reference = recompute_quality(dataset, kept)
        print("MAP MAE against ABP time mean", abs(prediction[:, 2] - map_reference).mean())
        print("MAP MAE against formula", abs(prediction[:, 2] - y @ [1/3, 2/3]).mean())
        fused = runner._predict_bayesian_fusion(live, sensor)
        score("Bayesian raw quality", windkessel_pressures_batch(fused)[:, :2])
    else:
        reduced = intake_only_prior(dataset, intake)
        score("v2b BP+HR prior", windkessel_pressures_batch(learned(reduced, v2b))[:, :2])
    for name, sample in draws.items():
        if name != "v2b":
            print("95% paired interval, patient RMSE, v2b minus", name,
                  np.percentile(draws["v2b"] - sample, [2.5, 97.5]))


def seed_visit(store, pid, sbp, dbp, hr):
    time = 1700000000.0
    values = dict(sbp=float(sbp), dbp=float(dbp), heart_rate=float(hr))
    record = compile_ehr_record(patient_id=pid, measurement_timestamp=time,
                                structured_static=values, context={}, source="audit")
    prior = build_ehr_prior(record, as_of=time).to_dict()
    row = record.to_dict()
    store.put_record(row)
    store.put_prior(pid, row["record_id"], prior)
    store.apply_twin_event(EHRUpdateEvent(patient_id=pid, timestamp=time,
                                          static=values, rule_derived=row["ehr_derived"]))


def compare_views():
    """Inject a fixed one-minute gap to test routing, independent of actual interval."""
    from app.services import observations
    from app.store import PatientStore

    with np.load(adapters.DEFAULT_MIMIC_DIR / "test.npz") as data:
        ecg, ppg = data["ecg"], data["ppg"]
        labels, hr, ids = data["labels"], data["hr"], data["patient_ids"]
    differences = []
    for rows in groups(ids):
        anchor, scan = rows[:2]
        store = PatientStore()
        seed_visit(store, "audit", *labels[anchor, :2], hr[anchor])
        with patch.object(observations, "store", store), \
                patch.object(observations.time, "time", return_value=1700000060.0):
            try:
                result = observations.observe_patient("audit", ecg[scan], ppg[scan], 125)
            except StageError as exc:
                if exc.stage != "sensor":
                    raise
                continue
        report = result["pressures"]["SBP"]
        sensor = simulate(*result["theta_mean"])[0]
        state = simulate(*store.get_twin_state("audit")["theta_mean"])[0]
        differences.append([abs(report - sensor), abs(report - state)])
    print("Accepted service probes", len(differences), "of", len(set(ids)))
    gaps = np.array(differences)
    print("Report vs sensor and vs state, median absolute SBP gap", np.median(gaps, axis=0),
          "count >=10 mmHg", (gaps >= 10).sum(axis=0))


def service_probes():
    from app.services import observations
    from app.store import PatientStore

    print("155/85 and 135/95", bp_category(155, 85), bp_category(135, 95))
    a, b = (1, 1, 75, 80), (1.25, 0.8, 75, 64)
    print("max simulated trace difference",
          abs(simulate_to_trace(*a)[1] - simulate_to_trace(*b)[1]).max())
    store = PatientStore()
    with patch.object(observations, "store", store):
        for pid in ("no_prior", "with_prior"):
            if pid == "with_prior":
                seed_visit(store, pid, 155, 85, 76)
            flat = np.zeros(3750)
            try:
                out = observations.observe_patient(pid, flat, flat, 125)
            except StageError as exc:
                print(pid, exc.code, exc.message, len(store.get_twin_events(pid)))
                continue
            print(pid, out["quality"], out.get("pressures"), len(store.get_twin_events(pid)))
            print(store.get_report(pid)["patient_summary"]["status_text"])
            print(store.get_report(pid)["patient_summary"]["red_flags"])
            state = store.replay_twin_state(pid)
            if state is not None:
                print("replayed state BP", simulate(*state.theta_mean)[:2])


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    with patch.dict(os.environ, CARDIOTWIN_INFERENCE_BACKEND="numpy"), \
            patch.object(sensor_observation, "BACKBONE_WEIGHTS_PATH", str(ROOT / "cardiosynx_sensor_weights.npz")), \
            patch.object(sensor_observation, "FEATURE_STATS_PATH", str(ROOT / "deploy_feature_stats.npz")), \
            patch.object(sensor_observation, "CARDIOSYNX_WEIGHTS_PATH", str(ROOT / "cardiosynx_weights.npz")):
        service_probes()
        compare_views()
        compare(adapters.load_vitaldb_ehr_calbased(), adapters.load_vitaldb_calfree(),
                adapters.DEFAULT_VITALDB_TRAIN, "labels_bp")
        compare(adapters.load_mimic_bp_calbased(), adapters.load_mimic_bp_calfree(),
                adapters.DEFAULT_MIMIC_DIR / "train_features.npz", "labels")
