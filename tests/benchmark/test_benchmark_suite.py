"""Unit and integration tests for the CardioSynx dual-model benchmark suite."""

from __future__ import annotations

import csv
import uuid
from pathlib import Path

import numpy as np
import pytest

from benchmark.adapters import (
    load_hardware_pilot,
    load_pulsedb_npz,
    load_pwdb_npz,
)
from benchmark.metrics import (
    check_aami_iso81060_2,
    grade_bhs,
    grade_ieee_1708,
    windkessel_pressures_batch,
)
from benchmark.runner import (
    build_run_report,
    evaluate_dataset,
    render_markdown_report,
    write_report_files,
)
from benchmark.schema import BenchmarkDataset, check_no_patient_leakage
from physiology.numerical_windkessel import pressure_dict
from sensor.binary_packet import encode_packet
from sensor.binary_packet_schema import Encoding, Unit
from sensor.synthetic import build_synthetic_ecg_ppg


def test_windkessel_batch_matches_scalar_solver():
    rng = np.random.default_rng(123)
    theta = np.column_stack(
        [
            rng.uniform(0.45, 2.15, 25),
            rng.uniform(0.35, 1.95, 25),
            rng.uniform(50.0, 130.0, 25),
            rng.uniform(40.0, 140.0, 25),
        ]
    )
    bat = windkessel_pressures_batch(theta)
    ref = np.array(
        [[pressure_dict(*[float(v) for v in row])[k] for k in ("SBP", "DBP", "MAP", "PP")] for row in theta]
    )
    assert bat.shape == (25, 4)
    assert float(np.max(np.abs(bat - ref))) < 1e-3


def test_ieee_1708_grading_boundaries():
    assert grade_ieee_1708(4.99)["grade"] == "A"
    assert grade_ieee_1708(5.00)["grade"] == "A"
    assert grade_ieee_1708(5.50)["grade"] == "B"
    assert grade_ieee_1708(6.80)["grade"] == "C"
    assert grade_ieee_1708(7.01)["grade"] == "D"
    assert grade_ieee_1708(7.01)["pass"] is False


def test_aami_iso81060_2_criteria():
    ok = check_aami_iso81060_2(me_mmhg=2.1, sde_mmhg=6.4, n_patients=90)
    assert ok["statistical_pass"] is True
    assert ok["sample_size_sufficient"] is True
    assert ok["overall_criteria_met"] is True

    small = check_aami_iso81060_2(me_mmhg=1.0, sde_mmhg=5.0, n_patients=30)
    assert small["statistical_pass"] is True
    assert small["sample_size_sufficient"] is False
    assert small["overall_criteria_met"] is False

    noisy = check_aami_iso81060_2(me_mmhg=1.0, sde_mmhg=9.2, n_patients=100)
    assert noisy["statistical_pass"] is False


def test_bhs_grades():
    assert grade_bhs(np.array([1.0] * 100))["grade"] == "A"
    assert grade_bhs(np.array([4.0] * 55 + [8.0] * 25 + [12.0] * 12 + [18.0] * 8))["grade"] == "B"
    assert grade_bhs(np.array([4.0] * 42 + [8.0] * 25 + [12.0] * 20 + [18.0] * 13))["grade"] == "C"
    assert grade_bhs(np.array([20.0] * 100))["grade"] == "D"


def test_patient_leakage_guard():
    clean = check_no_patient_leakage(["P1", "P2"], ["P3", "P4"])
    assert clean["checked"] is True
    assert clean["leakage_detected"] is False
    assert clean["overlap_count"] == 0

    leaked = check_no_patient_leakage(["P1", "P2", "P3"], ["P3", "P4"])
    assert leaked["leakage_detected"] is True
    assert leaked["overlap_count"] == 1
    assert "P3" in leaked["overlap_sample"]


def test_evaluate_both_models_end_to_end(tmp_path: Path):
    """Runs BOTH shipped pure-NumPy serving models + baselines and writes reports."""
    rng = np.random.default_rng(7)
    n = 12
    # Realistic 12-feature vectors centered near deploy stats
    stats = np.load("deploy_feature_stats.npz")
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    features = mean + rng.normal(0.0, 0.4, size=(n, 12)) * std

    theta_true = np.column_stack(
        [
            rng.uniform(0.8, 1.5, n),
            rng.uniform(0.6, 1.4, n),
            rng.uniform(60.0, 95.0, n),
            rng.uniform(60.0, 95.0, n),
        ]
    )
    bp_4 = windkessel_pressures_batch(theta_true)
    prior_mean = theta_true + rng.normal(0.0, [0.1, 0.1, 3.0, 8.0], size=(n, 4))
    prior_cov = np.tile(np.diag([0.15, 0.15, 25.0, 400.0]), (n, 1, 1))
    prior_quality = np.full(n, 0.8)
    pids = np.array([f"P{i // 2:02d}" for i in range(n)])

    ds = BenchmarkDataset(
        name="unit_test_paired",
        protocol="synthetic_ablation",
        validation_status="synthetic_only",
        features=features,
        labels_bp=bp_4[:, :2],
        patient_ids=pids,
        feature_quality=np.full(n, 0.85),
        labels_hr=theta_true[:, 2],
        theta_true=theta_true,
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        prior_quality=prior_quality,
        train_patient_ids=np.array(["T01", "T02"]),
        subgroups={"group": np.array(["A", "B"] * (n // 2))},
    )

    res = evaluate_dataset(ds, n_boot=50)
    assert res["leakage_check"]["leakage_detected"] is False
    expected_arms = {
        "population_mean",
        "cardiosynx_sensor",
        "prior_only",
        "bayesian_fusion",
        "cardiosynx_prior_aware",
    }
    assert set(res["arms"].keys()) == expected_arms
    for arm_name in expected_arms:
        seg = res["arms"][arm_name]["metrics"]["segment_level"]
        assert np.isfinite(seg["SBP"]["rmse"])
        assert np.isfinite(seg["DBP"]["mae"])
        assert seg["SBP"]["ieee_1708"]["grade"] in ("A", "B", "C", "D")
        assert seg["SBP"]["bhs"]["grade"] in ("A", "B", "C", "D")

    assert "latent_theta" in res["arms"]["cardiosynx_prior_aware"]["metrics"]
    report = build_run_report([res])
    md = render_markdown_report(report)
    assert "cardiosynx_sensor" in md
    assert "cardiosynx_prior_aware" in md
    assert "Latent Hemodynamic Recovery" in md

    paths = write_report_files(report, out_dir=tmp_path, tag="unit")
    assert paths["json"].exists()
    assert paths["markdown"].exists()


def test_hardware_pilot_adapter_ctb1_and_npz(tmp_path: Path):
    fs = 125
    ecg, ppg, _ = build_synthetic_ecg_ppg(R=1.1, C=1.0, HR=72.0, SV=75.0, seed=1)
    bin_path = tmp_path / "p1.bin"
    pkt = encode_packet(
        ecg=ecg,
        ppg=ppg,
        packet_id=uuid.uuid4(),
        patient_id=uuid.uuid4(),
        device_id=uuid.uuid4(),
        capture_start_us=1_700_000_000_000_000,
        sample_rate_hz=fs,
        ecg_encoding=Encoding.FLOAT32,
        ppg_encoding=Encoding.FLOAT32,
        ecg_unit=Unit.NORMALIZED,
        ppg_unit=Unit.NORMALIZED,
    )
    bin_path.write_bytes(pkt)

    npz_path = tmp_path / "p2.npz"
    np.savez(npz_path, ecg=ecg, ppg=ppg, fs=fs)

    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "patient_id", "ref_sbp", "ref_dbp", "ref_hr",
                "prior_sbp", "prior_dbp", "prior_hr", "age", "sex",
                "fitzpatrick_skin_tone", "waveform_path", "fs",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "patient_id": "H01", "ref_sbp": 132, "ref_dbp": 84, "ref_hr": 72,
                "prior_sbp": 135, "prior_dbp": 85, "prior_hr": 74, "age": 50, "sex": "F",
                "fitzpatrick_skin_tone": "V", "waveform_path": "p1.bin", "fs": fs,
            }
        )
        writer.writerow(
            {
                "patient_id": "H02", "ref_sbp": 118, "ref_dbp": 76, "ref_hr": 70,
                "prior_sbp": 120, "prior_dbp": 78, "prior_hr": 71, "age": 38, "sex": "M",
                "fitzpatrick_skin_tone": "VI", "waveform_path": "p2.npz", "fs": fs,
            }
        )

    ds = load_hardware_pilot(manifest)
    assert ds.n_segments == 2
    assert ds.n_patients == 2
    assert ds.has_priors is True
    assert "fitzpatrick_skin_tone" in ds.subgroups


def test_pwdb_and_pulsedb_adapters(tmp_path: Path):
    stats = np.load("deploy_feature_stats.npz")
    mean = np.asarray(stats["mean"], dtype=np.float64)
    feats = np.tile(mean, (6, 1))

    pwdb_path = tmp_path / "pwdb.npz"
    np.savez(
        pwdb_path,
        features=feats,
        sbp=np.array([120, 125, 130, 135, 140, 145], dtype=np.float64),
        dbp=np.array([78, 80, 82, 84, 86, 88], dtype=np.float64),
        hr=np.full(6, 72.0),
        R=np.full(6, 1.1),
        C=np.full(6, 1.0),
        SV=np.full(6, 75.0),
    )
    ds_pwdb = load_pwdb_npz(pwdb_path)
    assert ds_pwdb.validation_status == "independent_1d_synthetic"
    assert ds_pwdb.theta_true is not None

    pdb_path = tmp_path / "pulsedb.npz"
    np.savez(
        pdb_path,
        features=feats,
        SBP=np.array([122, 124, 126, 140, 142, 138], dtype=np.float64),
        DBP=np.array([78, 79, 80, 88, 90, 86], dtype=np.float64),
        Subj_Name=np.array(["S1", "S1", "S1", "S2", "S2", "S2"]),
        hr=np.full(6, 74.0),
    )
    ds_cf = load_pulsedb_npz(pdb_path, mode="calfree")
    assert ds_cf.n_segments == 6
    assert ds_cf.has_priors is False

    ds_cb = load_pulsedb_npz(pdb_path, mode="calbased")
    assert ds_cb.n_segments == 4  # 2 anchor segments removed (1 per patient)
    assert ds_cb.has_priors is True
