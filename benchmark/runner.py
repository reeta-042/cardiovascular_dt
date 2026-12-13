"""Core benchmark runner evaluating BOTH CardioSynx models + baselines.

Every arm runs through the exact production serving code paths (pure-NumPy
weights, Bayesian precision fusion, and exact forward-Euler Windkessel ODE)
so benchmark numbers measure the exact shipped system with zero train/serve skew.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from benchmark.metrics import score_arm, windkessel_pressures_batch
from benchmark.schema import BenchmarkDataset, check_no_patient_leakage
from fusion.bayesian_fusion import fuse
from twin import sensor_observation

ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_fingerprints() -> Dict[str, Any]:
    """Record exact SHA-256 digests of the serving artifacts being benchmarked."""
    paths = {
        "cardiosynx_sensor_weights": Path(sensor_observation.BACKBONE_WEIGHTS_PATH),
        "cardiosynx_weights": Path(sensor_observation.CARDIOSYNX_WEIGHTS_PATH),
        "deploy_feature_stats": Path(sensor_observation.FEATURE_STATS_PATH),
    }
    out: Dict[str, Any] = {}
    for name, p in paths.items():
        out[name] = {
            "path": str(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else None,
            "sha256": _sha256_file(p),
        }
    return out


def _predict_sensor_only(dataset: BenchmarkDataset) -> np.ndarray:
    """Run shipped ``cardiosynx_sensor`` (12 features -> [R, C, HR, SV])."""
    return np.asarray(
        sensor_observation.features_to_theta(dataset.features),
        dtype=np.float64,
    )


def _predict_bayesian_fusion(
    dataset: BenchmarkDataset,
    sensor_theta: np.ndarray,
) -> np.ndarray:
    """Run production quality-weighted Bayesian precision fusion."""
    n = dataset.n_segments
    out = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        q_s = float(dataset.feature_quality[i])
        obs_cov = sensor_observation.observation_covariance(q_s)
        res = fuse(
            dataset.prior_mean[i],
            dataset.prior_cov[i],
            float(dataset.prior_quality[i]),
            sensor_theta[i],
            obs_cov,
            q_s,
        )
        out[i] = res.mean
    return out


def _predict_prior_aware_model(dataset: BenchmarkDataset) -> np.ndarray:
    """Run shipped ``cardiosynx`` (12 features + EHR prior -> [R, C, HR, SV])."""
    n = dataset.n_segments
    out = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        out[i] = sensor_observation.features_and_prior_to_theta(
            dataset.features[i],
            dataset.prior_mean[i],
            dataset.prior_cov[i],
            float(dataset.prior_quality[i]),
        )
    return out


def evaluate_dataset(
    dataset: BenchmarkDataset,
    *,
    n_boot: int = 400,
) -> Dict[str, Any]:
    """Evaluate all applicable model arms on a single ``BenchmarkDataset``."""
    t0 = time.perf_counter()
    leakage = check_no_patient_leakage(dataset.train_patient_ids, dataset.patient_ids)

    arms: Dict[str, Any] = {}

    # Arm 0: Constant population-mean baseline (essential non-triviality floor)
    if dataset.reference_population_bp is not None:
        pop_bp = np.asarray(dataset.reference_population_bp, dtype=np.float64)
        pop_src = "train_split_mean"
    else:
        pop_bp = np.mean(dataset.labels_bp, axis=0)
        pop_src = "eval_split_mean"
    pop_pred = np.tile(pop_bp.reshape(1, 2), (dataset.n_segments, 1))
    arms["population_mean"] = {
        "description": f"Constant mean BP floor ({pop_src}: {pop_bp[0]:.1f}/{pop_bp[1]:.1f} mmHg)",
        "model_artifact": None,
        "metrics": score_arm(
            bp_true=dataset.labels_bp,
            bp_pred=pop_pred,
            patient_ids=dataset.patient_ids,
            subgroups=dataset.subgroups,
            n_boot=n_boot,
        ),
    }

    # Arm 1: Shipped sensor-only model (cardiosynx_sensor)
    t_s = time.perf_counter()
    sensor_theta = _predict_sensor_only(dataset)
    sensor_bp_4 = windkessel_pressures_batch(sensor_theta)
    arms["cardiosynx_sensor"] = {
        "description": "Shipped sensor-only ECG/PPG model (cardiosynx_sensor_weights.npz -> exact Windkessel ODE)",
        "model_artifact": "cardiosynx_sensor_weights.npz",
        "elapsed_seconds": round(time.perf_counter() - t_s, 3),
        "metrics": score_arm(
            bp_true=dataset.labels_bp,
            bp_pred=sensor_bp_4[:, :2],
            patient_ids=dataset.patient_ids,
            hr_true=dataset.labels_hr,
            hr_pred=sensor_theta[:, 2],
            theta_true=dataset.theta_true,
            theta_pred=sensor_theta,
            subgroups=dataset.subgroups,
            n_boot=n_boot,
        ),
    }

    # Arms 2, 3, 4 require EHR / calibration priors
    if dataset.has_priors:
        # Arm 2: Prior-only baseline
        t_p = time.perf_counter()
        prior_theta = dataset.prior_mean
        prior_bp_4 = windkessel_pressures_batch(prior_theta)
        arms["prior_only"] = {
            "description": "EHR / intake cuff prior mean alone -> exact Windkessel ODE",
            "model_artifact": "ehr/prior_builder.py",
            "elapsed_seconds": round(time.perf_counter() - t_p, 3),
            "metrics": score_arm(
                bp_true=dataset.labels_bp,
                bp_pred=prior_bp_4[:, :2],
                patient_ids=dataset.patient_ids,
                hr_true=dataset.labels_hr,
                hr_pred=prior_theta[:, 2],
                theta_true=dataset.theta_true,
                theta_pred=prior_theta,
                subgroups=dataset.subgroups,
                n_boot=n_boot,
            ),
        }

        # Arm 3: Quality-weighted Bayesian precision fusion
        t_f = time.perf_counter()
        fused_theta = _predict_bayesian_fusion(dataset, sensor_theta)
        fused_bp_4 = windkessel_pressures_batch(fused_theta)
        arms["bayesian_fusion"] = {
            "description": "Quality-weighted Product-of-Gaussians fusion (prior + cardiosynx_sensor -> Windkessel ODE)",
            "model_artifact": "fusion/bayesian_fusion.py + cardiosynx_sensor_weights.npz",
            "elapsed_seconds": round(time.perf_counter() - t_f, 3),
            "metrics": score_arm(
                bp_true=dataset.labels_bp,
                bp_pred=fused_bp_4[:, :2],
                patient_ids=dataset.patient_ids,
                hr_true=dataset.labels_hr,
                hr_pred=fused_theta[:, 2],
                theta_true=dataset.theta_true,
                theta_pred=fused_theta,
                subgroups=dataset.subgroups,
                n_boot=n_boot,
            ),
        }

        # Arm 4: Shipped prior-aware neural model (cardiosynx)
        t_c = time.perf_counter()
        prior_net_theta = _predict_prior_aware_model(dataset)
        prior_net_bp_4 = windkessel_pressures_batch(prior_net_theta)
        arms["cardiosynx_prior_aware"] = {
            "description": "Shipped paired ECG/PPG + EHR prior model (cardiosynx_weights.npz -> exact Windkessel ODE)",
            "model_artifact": "cardiosynx_weights.npz",
            "elapsed_seconds": round(time.perf_counter() - t_c, 3),
            "metrics": score_arm(
                bp_true=dataset.labels_bp,
                bp_pred=prior_net_bp_4[:, :2],
                patient_ids=dataset.patient_ids,
                hr_true=dataset.labels_hr,
                hr_pred=prior_net_theta[:, 2],
                theta_true=dataset.theta_true,
                theta_pred=prior_net_theta,
                subgroups=dataset.subgroups,
                n_boot=n_boot,
            ),
        }

    # Highlight relative lift over population_mean & best single source
    summary = _build_comparison_summary(arms)

    return {
        "dataset": dataset.name,
        "protocol": dataset.protocol,
        "validation_status": dataset.validation_status,
        "clinical_validation": False,
        "n_segments": dataset.n_segments,
        "n_patients": dataset.n_patients,
        "has_priors": dataset.has_priors,
        "has_theta_true": dataset.theta_true is not None,
        "source_path": dataset.source_path,
        "leakage_check": leakage,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "notes": dataset.notes,
        "summary": summary,
        "arms": arms,
    }


def _build_comparison_summary(arms: Dict[str, Any]) -> Dict[str, Any]:
    pop_pat = arms["population_mean"]["metrics"]["patient_level"]["combined_bp_rmse"]
    sen_pat = arms["cardiosynx_sensor"]["metrics"]["patient_level"]["combined_bp_rmse"]
    out: Dict[str, Any] = {
        "sensor_vs_population_delta_mmhg": round(sen_pat - pop_pat, 3),
        "sensor_beats_population_mean": bool(sen_pat < pop_pat),
    }
    if "cardiosynx_prior_aware" in arms and "prior_only" in arms and "bayesian_fusion" in arms:
        pri_pat = arms["prior_only"]["metrics"]["patient_level"]["combined_bp_rmse"]
        fus_pat = arms["bayesian_fusion"]["metrics"]["patient_level"]["combined_bp_rmse"]
        pa_pat = arms["cardiosynx_prior_aware"]["metrics"]["patient_level"]["combined_bp_rmse"]
        best_single = min(sen_pat, pri_pat)
        out.update(
            {
                "fusion_vs_best_single_delta_mmhg": round(fus_pat - best_single, 3),
                "prior_aware_vs_best_single_delta_mmhg": round(pa_pat - best_single, 3),
                "fusion_beats_sensor": bool(fus_pat < sen_pat),
                "prior_aware_beats_both_single_sources": bool(pa_pat < best_single),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Report Formatters (JSON + Markdown)
# ---------------------------------------------------------------------------
def build_run_report(suite_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "schema_version": "cardiosynx-benchmark-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inference_backend": (
            "pure_numpy_npz"
            if os.environ.get("CARDIOTWIN_INFERENCE_BACKEND", "auto").lower() != "mindspore"
            else "mindspore"
        ),
        "artifacts": artifact_fingerprints(),
        "clinical_validation_disclaimer": (
            "Benchmark metrics evaluate algorithmic and historical-data performance only. "
            "Clinical validation requires a prospective IRB-approved trial on target hardware "
            "against a validated clinical reference under IEEE 1708 / ISO 81060-2 / ISO 81060-7."
        ),
        "suites": suite_results,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# CardioSynx Model Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Inference Backend:** `{report['inference_backend']}`",
        f"- **Disclaimer:** {report['clinical_validation_disclaimer']}",
        "",
        "## Model Artifacts Benchmarked",
        "",
        "| Artifact | Size (bytes) | SHA-256 (prefix) |",
        "|---|---:|---|",
    ]
    for name, info in report["artifacts"].items():
        sha = (info.get("sha256") or "missing")[:16]
        size = info.get("size_bytes") or 0
        lines.append(f"| `{name}` | {size:,} | `{sha}...` |")

    for suite in report["suites"]:
        lines.extend(
            [
                "",
                f"## Suite: `{suite['dataset']}` ({suite['protocol']})",
                "",
                f"- **Validation Status:** `{suite['validation_status']}`  |  "
                f"**Patients:** `{suite['n_patients']}`  |  "
                f"**Segments:** `{suite['n_segments']}`  |  "
                f"**Runtime:** `{suite['elapsed_seconds']}s`",
            ]
        )
        lk = suite["leakage_check"]
        if lk["checked"]:
            status_str = "PASS (0 overlapping patients)" if not lk["leakage_detected"] else f"FAIL ({lk['overlap_count']} overlapping!)"
            lines.append(f"- **Patient-Leakage Guard:** {status_str}")
        else:
            lines.append(f"- **Patient-Leakage Guard:** Not checked ({lk['note']})")

        lines.extend(
            [
                "",
                "### Segment-Level & Standards-Grade Results",
                "",
                "| Model Arm | SBP RMSE / MAE | DBP RMSE / MAE | SBP ME ± SDE | DBP ME ± SDE | IEEE 1708 (S/D) | AAMI Stat (S/D) | BHS (S/D) | Pat. Comb. RMSE | HR r |",
                "|---|---:|---:|---:|---:|:---:|:---:|:---:|---:|---:|",
            ]
        )
        for arm_name, arm in suite["arms"].items():
            m = arm["metrics"]
            seg = m["segment_level"]
            pat = m["patient_level"]
            sbp = seg["SBP"]
            dbp = seg["DBP"]
            ieee = f"{sbp['ieee_1708']['grade']} / {dbp['ieee_1708']['grade']}"
            aami = (
                f"{'PASS' if sbp['aami_iso81060_2']['statistical_pass'] else 'FAIL'} / "
                f"{'PASS' if dbp['aami_iso81060_2']['statistical_pass'] else 'FAIL'}"
            )
            bhs = f"{sbp['bhs']['grade']} / {dbp['bhs']['grade']}"
            hr_r = m.get("HR", {}).get("pearson_r")
            hr_str = f"{hr_r:.3f}" if isinstance(hr_r, (int, float)) else "—"
            lines.append(
                f"| `{arm_name}` | "
                f"{sbp['rmse']:.2f} / {sbp['mae']:.2f} | "
                f"{dbp['rmse']:.2f} / {dbp['mae']:.2f} | "
                f"{sbp['me']:+.2f} ± {sbp['sde']:.2f} | "
                f"{dbp['me']:+.2f} ± {dbp['sde']:.2f} | "
                f"{ieee} | {aami} | {bhs} | "
                f"**{pat['combined_bp_rmse']:.2f}** | {hr_str} |"
            )

        # Latent theta recovery table if present on any arm
        latent_arms = [
            (k, v["metrics"]["latent_theta"]["axes"])
            for k, v in suite["arms"].items()
            if "latent_theta" in v["metrics"]
        ]
        if latent_arms:
            lines.extend(
                [
                    "",
                    "### Latent Hemodynamic Recovery `[R, C, HR, SV]` *(research-only, non-clinical)*",
                    "",
                    "| Model Arm | R (Pearson r / Spearman ρ) | C (r / ρ) | HR (r / ρ) | SV (r / ρ) |",
                    "|---|:---:|:---:|:---:|:---:|",
                ]
            )
            for arm_name, axes in latent_arms:
                def _fmt(ax: str) -> str:
                    a = axes[ax]
                    pr = f"{a['pearson_r']:.3f}" if a["pearson_r"] is not None else "—"
                    sr = f"{a['spearman_rho']:.3f}" if a["spearman_rho"] is not None else "—"
                    return f"{pr} / {sr}"
                lines.append(
                    f"| `{arm_name}` | {_fmt('R')} | {_fmt('C')} | {_fmt('HR')} | {_fmt('SV')} |"
                )

        # Highlight BP-band stratification for primary model(s)
        focus_arms = [
            a for a in ("cardiosynx_sensor", "bayesian_fusion", "cardiosynx_prior_aware")
            if a in suite["arms"]
        ]
        if focus_arms:
            lines.extend(["", "### Systolic BP-Band Stratification (MAE / Mean Bias mmHg)", ""])
            band_keys = list(suite["arms"][focus_arms[0]]["metrics"]["bp_bands"].keys())
            header = "| Arm | " + " | ".join(band_keys) + " |"
            sep = "|---|" + "|".join("---:" for _ in band_keys) + "|"
            lines.extend([header, sep])
            for arm_name in focus_arms:
                bands = suite["arms"][arm_name]["metrics"]["bp_bands"]
                cells = [
                    f"{bands[bk]['sbp_mae']:.1f} ({bands[bk]['sbp_me']:+.1f}, n={bands[bk]['n_segments']})"
                    if bk in bands else "—"
                    for bk in band_keys
                ]
                lines.append(f"| `{arm_name}` | " + " | ".join(cells) + " |")

        if suite["notes"]:
            lines.append("")
            for note in suite["notes"]:
                lines.append(f"> {note}")

    lines.append("")
    return "\n".join(lines)


def write_report_files(
    report: Dict[str, Any],
    out_dir: str | Path = ROOT / "artifacts" / "benchmarks",
    tag: Optional[str] = None,
) -> Dict[str, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prefix = f"{stamp}_{tag}" if tag else stamp
    json_path = out_path / f"{prefix}_benchmark.json"
    md_path = out_path / f"{prefix}_benchmark.md"
    latest_json = out_path / "latest_benchmark.json"
    latest_md = out_path / "latest_benchmark.md"

    json_txt = json.dumps(report, indent=2) + "\n"
    md_txt = render_markdown_report(report)

    json_path.write_text(json_txt, encoding="utf-8")
    md_path.write_text(md_txt, encoding="utf-8")
    latest_json.write_text(json_txt, encoding="utf-8")
    latest_md.write_text(md_txt, encoding="utf-8")
    return {
        "json": json_path,
        "markdown": md_path,
        "latest_json": latest_json,
        "latest_markdown": latest_md,
    }
