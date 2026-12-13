"""Standards-grade cardiovascular evaluation metrics & fast exact Windkessel solver.

Computes:
  * Core regression metrics (RMSE, MAE/MAD, ME bias, SDE, Pearson r, Spearman rho, R^2)
  * Bootstrap 95% confidence intervals (patient-clustered when patient_ids given)
  * IEEE 1708a-2019 cuffless grading (Grade A/B/C/D on MAD)
  * AAMI / ESH / ISO 81060-2 statistical pass/fail (|ME| <= 5 and SDE <= 8 mmHg)
  * BHS grading (% errors <= 5, <= 10, <= 15 mmHg -> Grade A/B/C/D)
  * AHA/ACC systolic blood-pressure band stratification
  * Arbitrary subgroup equity breakdowns (e.g., Fitzpatrick skin tone, scenario)
  * Latent parameter [R, C, HR, SV] recovery checks (strictly tagged non-clinical)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr

from physiology.numerical_windkessel import (
    C_RANGE,
    DISCARD_CYCLES,
    DT,
    EJECTION_FRAC,
    HR_RANGE,
    N_CYCLES,
    P_INITIAL,
    R_RANGE,
    SV_RANGE,
)

AAMI_MAX_ABS_ME = 5.0
AAMI_MAX_SDE = 8.0
AAMI_MIN_PATIENTS = 85

THETA_AXES = ("R", "C", "HR", "SV")


# ---------------------------------------------------------------------------
# Fast exact batch forward Euler Windkessel ODE solver
# ---------------------------------------------------------------------------
def windkessel_pressures_batch(theta: np.ndarray) -> np.ndarray:
    """Vectorized exact match to ``physiology.numerical_windkessel.pressure_dict``.

    Matches the production float32 forward Euler recurrence:
        P[i+1] = P[i] + ((Q[i] - P[i] / R) / C) * DT
    discarding the first ``DISCARD_CYCLES`` beats of ``N_CYCLES``.

    Returns an ``(N, 4)`` float64 array of ``[SBP, DBP, MAP, PP]`` in mmHg.
    """
    arr = np.asarray(theta, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"theta must have shape (N, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("theta contains non-finite values")

    n = len(arr)
    R = np.clip(arr[:, 0], R_RANGE[0], R_RANGE[1]).astype(np.float64)
    C = np.clip(arr[:, 1], C_RANGE[0], C_RANGE[1]).astype(np.float64)
    HR = np.clip(arr[:, 2], HR_RANGE[0], HR_RANGE[1]).astype(np.float64)
    SV = np.clip(arr[:, 3], SV_RANGE[0], SV_RANGE[1]).astype(np.float64)

    period = 60.0 / HR
    dur = EJECTION_FRAC * period
    peak_flow = SV * np.pi / (2.0 * dur)
    total_time = N_CYCLES * period
    n_steps = (total_time / DT).astype(np.int64)
    discard = (DISCARD_CYCLES * period / DT).astype(np.int64)

    max_steps = int(np.max(n_steps))
    # Match linspace(0, total_time, n_steps, dtype=float32) per sample
    step_dt = total_time / np.maximum(n_steps - 1, 1)

    P = np.full(n, P_INITIAL, dtype=np.float32)
    sbp = np.full(n, -np.inf, dtype=np.float64)
    dbp = np.full(n, np.inf, dtype=np.float64)

    inv_R = 1.0 / R
    inv_C = 1.0 / C
    dt32 = np.float32(DT)

    for i in range(max_steps):
        active = i < n_steps
        in_steady = active & (i >= discard)
        if np.any(in_steady):
            p64 = P.astype(np.float64)
            sbp = np.where(in_steady & (p64 > sbp), p64, sbp)
            dbp = np.where(in_steady & (p64 < dbp), p64, dbp)

        if i == max_steps - 1:
            break

        advance = i < (n_steps - 1)
        t_i = (i * step_dt).astype(np.float32)
        cycle_t = np.mod(t_i, period.astype(np.float32))
        q_i = np.where(
            cycle_t < dur,
            peak_flow * np.sin(np.pi * cycle_t / dur),
            0.0,
        ).astype(np.float32)
        dP = ((q_i - P * inv_R) * inv_C) * dt32
        P_next = (P + dP).astype(np.float32)
        P = np.where(advance, P_next, P)

    pp = sbp - dbp
    map_val = dbp + pp / 3.0
    return np.column_stack([sbp, dbp, map_val, pp])


# ---------------------------------------------------------------------------
# Clinical & Academic Standard Grading Functions
# ---------------------------------------------------------------------------
def grade_ieee_1708(mad_mmhg: float) -> Dict[str, Any]:
    """IEEE 1708 / 1708a-2019 cuffless blood pressure grading on MAD (MAE)."""
    mad = float(mad_mmhg)
    if not math.isfinite(mad):
        return {"grade": "Invalid", "pass": False, "mad_mmhg": None}
    if mad <= 5.0:
        grade = "A"
    elif mad <= 6.0:
        grade = "B"
    elif mad <= 7.0:
        grade = "C"
    else:
        grade = "D"
    return {
        "grade": grade,
        "pass": grade in ("A", "B", "C"),
        "mad_mmhg": round(mad, 3),
        "thresholds_mmhg": {"A": "<=5", "B": "<=6", "C": "<=7", "D": ">7 (fail)"},
    }


def check_aami_iso81060_2(
    me_mmhg: float, sde_mmhg: float, n_patients: int
) -> Dict[str, Any]:
    """AAMI / ESH / ISO 81060-2 Criterion 1 statistical boundary check."""
    me = float(me_mmhg)
    sde = float(sde_mmhg)
    stat_pass = (
        math.isfinite(me)
        and math.isfinite(sde)
        and abs(me) <= AAMI_MAX_ABS_ME
        and sde <= AAMI_MAX_SDE
    )
    sample_ok = int(n_patients) >= AAMI_MIN_PATIENTS
    return {
        "statistical_pass": stat_pass,
        "sample_size_sufficient": sample_ok,
        "overall_criteria_met": bool(stat_pass and sample_ok),
        "me_mmhg": round(me, 3),
        "sde_mmhg": round(sde, 3),
        "n_patients": int(n_patients),
        "limits": {
            "abs_me_max_mmhg": AAMI_MAX_ABS_ME,
            "sde_max_mmhg": AAMI_MAX_SDE,
            "min_patients": AAMI_MIN_PATIENTS,
        },
    }


def grade_bhs(abs_errors: np.ndarray) -> Dict[str, Any]:
    """British Hypertension Society (BHS) cumulative error grading."""
    ae = np.asarray(abs_errors, dtype=np.float64).ravel()
    if ae.size == 0:
        return {"grade": "Invalid", "pct_le_5": 0.0, "pct_le_10": 0.0, "pct_le_15": 0.0}
    p5 = float(np.mean(ae <= 5.0) * 100.0)
    p10 = float(np.mean(ae <= 10.0) * 100.0)
    p15 = float(np.mean(ae <= 15.0) * 100.0)
    if p5 >= 60.0 and p10 >= 85.0 and p15 >= 95.0:
        grade = "A"
    elif p5 >= 50.0 and p10 >= 75.0 and p15 >= 90.0:
        grade = "B"
    elif p5 >= 40.0 and p10 >= 65.0 and p15 >= 85.0:
        grade = "C"
    else:
        grade = "D"
    return {
        "grade": grade,
        "pct_le_5": round(p5, 2),
        "pct_le_10": round(p10, 2),
        "pct_le_15": round(p15, 2),
    }


# ---------------------------------------------------------------------------
# Core Scalar & Patient-Aggregated Metric Calculations
# ---------------------------------------------------------------------------
def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if len(y_true) < 3:
        return None
    if float(np.std(y_true)) < 1e-12 or float(np.std(y_pred)) < 1e-12:
        return None
    val = float(pearsonr(y_true, y_pred).statistic)
    return round(val, 4) if math.isfinite(val) else None


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if len(y_true) < 3:
        return None
    if float(np.std(y_true)) < 1e-12 or float(np.std(y_pred)) < 1e-12:
        return None
    val = float(spearmanr(y_true, y_pred).statistic)
    return round(val, 4) if math.isfinite(val) else None


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return None
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return round(1.0 - ss_res / ss_tot, 4)


def _bootstrap_ci_err(
    err: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    n = len(err)
    if n < 2:
        v_rmse = float(np.sqrt(np.mean(err ** 2)))
        v_mae = float(np.mean(np.abs(err)))
        return {"rmse_ci95": [round(v_rmse, 3), round(v_rmse, 3)],
                "mae_ci95": [round(v_mae, 3), round(v_mae, 3)]}
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = err[idx]
    rmses = np.sqrt(np.mean(samples ** 2, axis=1))
    maes = np.mean(np.abs(samples), axis=1)
    return {
        "rmse_ci95": [round(float(np.percentile(rmses, 2.5)), 3),
                      round(float(np.percentile(rmses, 97.5)), 3)],
        "mae_ci95": [round(float(np.percentile(maes, 2.5)), 3),
                     round(float(np.percentile(maes, 97.5)), 3)],
    }


def score_axis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_patients: int,
    include_bp_standards: bool = True,
    n_boot: int = 500,
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    err = yp - yt  # signed error: positive = overestimation
    abs_err = np.abs(err)

    rmse_v = float(np.sqrt(np.mean(err ** 2)))
    mae_v = float(np.mean(abs_err))
    me_v = float(np.mean(err))
    sde_v = float(np.std(err, ddof=1)) if len(err) > 1 else 0.0

    out: Dict[str, Any] = {
        "n": int(len(yt)),
        "rmse": round(rmse_v, 3),
        "mae": round(mae_v, 3),
        "me": round(me_v, 3),
        "sde": round(sde_v, 3),
        "pearson_r": _safe_pearson(yt, yp),
        "spearman_rho": _safe_spearman(yt, yp),
        "r2": _safe_r2(yt, yp),
    }
    out.update(_bootstrap_ci_err(err, n_boot=n_boot))
    if include_bp_standards:
        out["ieee_1708"] = grade_ieee_1708(mae_v)
        out["aami_iso81060_2"] = check_aami_iso81060_2(me_v, sde_v, n_patients)
        out["bhs"] = grade_bhs(abs_err)
    return out


def aggregate_by_patient(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    patient_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Average segments within each patient for patient-level scoring."""
    order: List[str] = []
    buckets: Dict[str, List[int]] = {}
    for idx, pid in enumerate(patient_ids):
        key = str(pid)
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(idx)

    yt_p = np.vstack([np.mean(y_true[buckets[k]], axis=0) for k in order])
    yp_p = np.vstack([np.mean(y_pred[buckets[k]], axis=0) for k in order])
    return yt_p, yp_p, order


def stratified_bp_bands(
    sbp_true: np.ndarray,
    sbp_pred: np.ndarray,
    dbp_true: np.ndarray,
    dbp_pred: np.ndarray,
) -> Dict[str, Any]:
    """Stratify systolic/diastolic errors across AHA/ACC systolic BP bands."""
    bands = [
        ("hypotensive_lt90", lambda s: s < 90.0),
        ("normal_90_119", lambda s: (s >= 90.0) & (s < 120.0)),
        ("elevated_120_129", lambda s: (s >= 120.0) & (s < 130.0)),
        ("stage1_130_139", lambda s: (s >= 130.0) & (s < 140.0)),
        ("stage2_ge140", lambda s: s >= 140.0),
    ]
    out: Dict[str, Any] = {}
    for label, fn in bands:
        mask = fn(sbp_true)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        s_err = sbp_pred[mask] - sbp_true[mask]
        d_err = dbp_pred[mask] - dbp_true[mask]
        out[label] = {
            "n_segments": cnt,
            "sbp_mae": round(float(np.mean(np.abs(s_err))), 3),
            "sbp_rmse": round(float(np.sqrt(np.mean(s_err ** 2))), 3),
            "sbp_me": round(float(np.mean(s_err)), 3),
            "dbp_mae": round(float(np.mean(np.abs(d_err))), 3),
            "dbp_rmse": round(float(np.sqrt(np.mean(d_err ** 2))), 3),
            "dbp_me": round(float(np.mean(d_err)), 3),
        }
    return out


def subgroup_breakdown(
    sbp_true: np.ndarray,
    sbp_pred: np.ndarray,
    dbp_true: np.ndarray,
    dbp_pred: np.ndarray,
    subgroups: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Compute SBP/DBP MAE, RMSE, and bias across metadata subgroups (e.g. skin tone)."""
    out: Dict[str, Any] = {}
    for col, values in subgroups.items():
        col_stats: Dict[str, Any] = {}
        for val in sorted(set(str(v) for v in values)):
            mask = np.array([str(v) == val for v in values], dtype=bool)
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            s_err = sbp_pred[mask] - sbp_true[mask]
            d_err = dbp_pred[mask] - dbp_true[mask]
            col_stats[val] = {
                "n_segments": cnt,
                "sbp_mae": round(float(np.mean(np.abs(s_err))), 3),
                "sbp_rmse": round(float(np.sqrt(np.mean(s_err ** 2))), 3),
                "sbp_me": round(float(np.mean(s_err)), 3),
                "dbp_mae": round(float(np.mean(np.abs(d_err))), 3),
                "dbp_rmse": round(float(np.sqrt(np.mean(d_err ** 2))), 3),
                "dbp_me": round(float(np.mean(d_err)), 3),
            }
        out[col] = col_stats
    return out


def evaluate_latent_theta(
    theta_true: np.ndarray,
    theta_pred: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate latent [R, C, HR, SV] recovery (non-clinical synthetic/1D check)."""
    axes: Dict[str, Any] = {}
    for i, name in enumerate(THETA_AXES):
        yt = theta_true[:, i]
        yp = theta_pred[:, i]
        err = yp - yt
        axes[name] = {
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "me": round(float(np.mean(err)), 4),
            "pearson_r": _safe_pearson(yt, yp),
            "spearman_rho": _safe_spearman(yt, yp),
        }
    return {
        "status": "research_only_non_clinical",
        "note": (
            "Latent R/C/SV comparison against generator or 1D model ground truth; "
            "verifies non-collapse and directional tracking, not invasive clinical validity."
        ),
        "axes": axes,
    }


def score_arm(
    *,
    bp_true: np.ndarray,
    bp_pred: np.ndarray,
    patient_ids: np.ndarray,
    hr_true: Optional[np.ndarray] = None,
    hr_pred: Optional[np.ndarray] = None,
    theta_true: Optional[np.ndarray] = None,
    theta_pred: Optional[np.ndarray] = None,
    subgroups: Optional[Dict[str, np.ndarray]] = None,
    n_boot: int = 500,
) -> Dict[str, Any]:
    """Full standards-grade metric bundle for a single model arm."""
    sbp_t, dbp_t = bp_true[:, 0], bp_true[:, 1]
    sbp_p, dbp_p = bp_pred[:, 0], bp_pred[:, 1]
    map_t = dbp_t + (sbp_t - dbp_t) / 3.0
    map_p = dbp_p + (sbp_p - dbp_p) / 3.0
    pp_t = sbp_t - dbp_t
    pp_p = sbp_p - dbp_p

    n_pat = len(set(str(p) for p in patient_ids))

    seg_sbp = score_axis(sbp_t, sbp_p, n_patients=n_pat, include_bp_standards=True, n_boot=n_boot)
    seg_dbp = score_axis(dbp_t, dbp_p, n_patients=n_pat, include_bp_standards=True, n_boot=n_boot)
    seg_map = score_axis(map_t, map_p, n_patients=n_pat, include_bp_standards=False, n_boot=n_boot)
    seg_pp = score_axis(pp_t, pp_p, n_patients=n_pat, include_bp_standards=False, n_boot=n_boot)

    # Combined SBP+DBP RMSE matches archive/eval_backbone.py convention:
    # sqrt(mean(((pred - true)**2))) over both columns jointly, plus mean of RMSEs.
    seg_combined_rmse = float(np.sqrt(np.mean((bp_pred - bp_true) ** 2)))

    yt_pat, yp_pat, _ = aggregate_by_patient(bp_true, bp_pred, patient_ids)
    pat_sbp = score_axis(yt_pat[:, 0], yp_pat[:, 0], n_patients=n_pat, include_bp_standards=True, n_boot=n_boot)
    pat_dbp = score_axis(yt_pat[:, 1], yp_pat[:, 1], n_patients=n_pat, include_bp_standards=True, n_boot=n_boot)
    pat_combined_rmse = float(np.sqrt(np.mean((yp_pat - yt_pat) ** 2)))

    result: Dict[str, Any] = {
        "n_segments": int(len(bp_true)),
        "n_patients": int(n_pat),
        "segment_level": {
            "SBP": seg_sbp,
            "DBP": seg_dbp,
            "MAP": seg_map,
            "PP": seg_pp,
            "combined_bp_rmse": round(seg_combined_rmse, 3),
            "mean_bp_rmse": round(0.5 * (seg_sbp["rmse"] + seg_dbp["rmse"]), 3),
            "mean_bp_mae": round(0.5 * (seg_sbp["mae"] + seg_dbp["mae"]), 3),
        },
        "patient_level": {
            "SBP": pat_sbp,
            "DBP": pat_dbp,
            "combined_bp_rmse": round(pat_combined_rmse, 3),
            "mean_bp_rmse": round(0.5 * (pat_sbp["rmse"] + pat_dbp["rmse"]), 3),
            "mean_bp_mae": round(0.5 * (pat_sbp["mae"] + pat_dbp["mae"]), 3),
        },
        "bp_bands": stratified_bp_bands(sbp_t, sbp_p, dbp_t, dbp_p),
    }

    if hr_true is not None and hr_pred is not None:
        mask = np.isfinite(hr_true) & np.isfinite(hr_pred) & (hr_true > 0)
        if int(np.sum(mask)) >= 2:
            result["HR"] = score_axis(
                hr_true[mask], hr_pred[mask],
                n_patients=n_pat, include_bp_standards=False, n_boot=n_boot,
            )

    if theta_true is not None and theta_pred is not None:
        result["latent_theta"] = evaluate_latent_theta(theta_true, theta_pred)

    if subgroups:
        result["subgroups"] = subgroup_breakdown(sbp_t, sbp_p, dbp_t, dbp_p, subgroups)

    return result
