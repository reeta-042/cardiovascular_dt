"""
hemodynamics.py
===============
Step 6: the two digital-twin parameters -- vascular RESISTANCE and arterial
COMPLIANCE (the R and C of the 2-element Windkessel model) -- plus how they
are expected to change along the patient's hypertension trajectory.

How R and C are obtained
------------------------
Neither can be read off a cuff BP. Both need blood flow (cardiac output,
CO) as well as pressure:

    R (resistance)  = (MAP - CVP) / CO            [mmHg*s/mL]
    C (compliance)  = SV / PP   (stroke volume / pulse pressure)   [mL/mmHg]
    tau             = R * C                       [s]  (diastolic decay constant)

Pressure (SBP, DBP -> MAP, PP) and heart rate come from the OCR'd record.
Flow (SV, CO) is resolved in this priority order, and the source is always
reported so nobody mistakes an assumption for a measurement:

    1. measured stroke volume            (stroke_volume_ml in static)
    2. measured cardiac output           (cardiac_output_lmin in static)
    3. echo LVEDV x LVEF                 (lvedv_ml, lvef_pct in static)
    4. ASSUMED cardiac index x BSA       (population prior -- LOW confidence)

Where the ML trajectory comes in
--------------------------------
R and C themselves are physics, not ML (no R/C labels exist to train on).
The trajectory enters in two ways:
  - the BP trend (mmHg/month from the visit history) projects SBP/DBP
    forward, and R and C are recomputed at the projected pressures;
  - the hypertension-progression probability from ml_derived.py weights
    the "trend continues" scenario against the "stays stable" one.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

# ---- Assumptions (explicit, so they can be challenged and changed) -------
CVP_DEFAULT_MMHG = 5.0          # central venous pressure; normal ~2-8
CARDIAC_INDEX_DEFAULT = 3.0     # L/min/m2; normal resting range ~2.5-4.0
MMHG_S_PER_ML_TO_DYN = 1333.22  # 1 mmHg*s/mL = 1333.22 dyn*s/cm^5
#these harcoded variables are gotten from where and how are they used

# plausibility bounds for flow values read from a record
FLOW_RANGES = {
    "stroke_volume_ml": (20, 200),
    "cardiac_output_lmin": (1.5, 15),
    "lvedv_ml": (40, 400),
    "lvef_pct": (10, 85),
}
BP_BOUNDS = {"sbp": (60, 260), "dbp": (30, 180)}
MIN_PULSE_PRESSURE = 10.0


def body_surface_area_mosteller(height_cm: float, weight_kg: float) -> float:
    return math.sqrt(height_cm * weight_kg / 3600.0)


def _in_range(name: str, value) -> bool:
    lo, hi = FLOW_RANGES[name]
    return value is not None and lo <= value <= hi


def resolve_cardiac_output(static: dict, hr: float, bsa: float | None,
                           notes: list) -> tuple[float, float, str] | None:
    """Returns (co_lmin, sv_ml, source), or None if flow can't be resolved."""
    for key in FLOW_RANGES:
        if key in static and not _in_range(key, static[key]):
            notes.append(f"{key}={static[key]} is outside the plausible range "
                         f"{FLOW_RANGES[key]} -- ignored")

    sv = static.get("stroke_volume_ml")
    if _in_range("stroke_volume_ml", sv):
        return sv * hr / 1000.0, sv, "measured_stroke_volume"

    co = static.get("cardiac_output_lmin")
    if _in_range("cardiac_output_lmin", co):
        return co, co * 1000.0 / hr, "measured_cardiac_output"

    edv, ef = static.get("lvedv_ml"), static.get("lvef_pct")
    if _in_range("lvedv_ml", edv) and _in_range("lvef_pct", ef):
        sv = edv * ef / 100.0
        return sv * hr / 1000.0, sv, "echo_lvedv_x_lvef"

    if bsa is not None:
        co = CARDIAC_INDEX_DEFAULT * bsa
        return co, co * 1000.0 / hr, "assumed_cardiac_index"
    return None


def windkessel_parameters(sbp: float, dbp: float, hr: float, co_lmin: float,
                          cvp: float = CVP_DEFAULT_MMHG) -> dict:
    pp = sbp - dbp
    mean_ap = dbp + pp / 3.0
    co_ml_s = co_lmin * 1000.0 / 60.0 #(what is this variable for)
    sv_ml = co_lmin * 1000.0 / hr
    r = (mean_ap - cvp) / co_ml_s
    c = sv_ml / pp
    return {
        "sbp": round(sbp, 1), "dbp": round(dbp, 1),
        "map": round(mean_ap, 1), "pulse_pressure": round(pp, 1),
        "resistance_mmhg_s_per_ml": round(r, 3),
        "svr_dyn_s_cm5": round(r * MMHG_S_PER_ML_TO_DYN, 0),
        "compliance_ml_per_mmhg": round(c, 3),
        "time_constant_s": round(r * c, 3),
    }


def bp_trend_per_month(visits: pd.DataFrame) -> dict | None:
    """
    SBP/DBP slope in mmHg per MONTH, using real elapsed time between visits
    (unlike feature_engineering's per-visit slope, which ignores date gaps).
    `visits`: one patient's rows with visit_date, sbp, dbp.
    """
    v = visits.sort_values("visit_date")
    if len(v) < 2:
        return None
    months = (v["visit_date"] - v["visit_date"].iloc[0]).dt.days / 30.4375
    if months.nunique() < 2:
        return None
    return {
        "sbp_slope_per_month": float(np.polyfit(months, v["sbp"], 1)[0]),
        "dbp_slope_per_month": float(np.polyfit(months, v["dbp"], 1)[0]),
        "observed_span_months": float(months.iloc[-1]),
        "num_visits": int(len(v)),
    }


def _pct_change(new: float, old: float) -> float:
    return round((new - old) / old * 100.0, 1)


def compute_hemodynamic_parameters(static: dict, ml_derived: dict | None = None,
                                   bp_trend: dict | None = None,
                                   horizon_months: float = 12.0,
                                   cvp: float = CVP_DEFAULT_MMHG
                                   ) -> tuple[dict, dict]:
    """
    static:     cleaned dict (step 3); needs sbp, dbp, heart_rate, and either a
                measured flow value or height_cm + weight_kg for the fallback
    ml_derived: step 5 output; uses hypertension_progression_proba if present
    bp_trend:   output of bp_trend_per_month(); without it no projection is made
    Returns (hemodynamics, skipped), same contract as steps 4 and 5.
    """
    out: dict = {}
    skipped: dict = {}
    notes: list = []

    missing = [k for k in ("sbp", "dbp", "heart_rate") if k not in static]
    if missing:
        skipped["hemodynamics"] = f"missing input(s): {missing}"
        return out, skipped
    sbp, dbp, hr = static["sbp"], static["dbp"], static["heart_rate"]
    if sbp - dbp < MIN_PULSE_PRESSURE:
        skipped["hemodynamics"] = f"pulse pressure {sbp - dbp} mmHg is implausibly low"
        return out, skipped

    bsa = None
    if "height_cm" in static and "weight_kg" in static:
        bsa = body_surface_area_mosteller(static["height_cm"], static["weight_kg"])

    flow = resolve_cardiac_output(static, hr, bsa, notes)
    if flow is None:
        skipped["hemodynamics"] = ("no flow information: need stroke volume, cardiac "
                                   "output, LVEDV+LVEF, or height+weight for the fallback")
        return out, skipped
    co_lmin, sv_ml, source = flow

    measured = source != "assumed_cardiac_index"
    out["flow_source"] = source
    out["confidence"] = "higher (flow measured)" if measured else \
        "low (flow ASSUMED from population cardiac index)"
    out["inputs"] = {"heart_rate": hr, "cardiac_output_lmin": round(co_lmin, 2),
                     "stroke_volume_ml": round(sv_ml, 1), "cvp_mmhg_assumed": cvp,
                     "bsa_m2": round(bsa, 2) if bsa else None}
    if not measured:
        notes.append(
            "Flow is assumed, so R and C are rescalings of MAP and pulse pressure "
            "(by BSA and heart rate). They cannot reveal patient-specific differences "
            "in cardiac output. Add an echo/stroke-volume value for real estimates.")

    base = windkessel_parameters(sbp, dbp, hr, co_lmin, cvp)
    out["baseline"] = base

    # ---- trajectory projection -------------------------------------------
    if bp_trend is None:
        skipped["projection"] = ("no bp_trend supplied (needs >=2 visits with distinct "
                                 "dates; see bp_trend_per_month)")
    else:
        sbp_h = float(np.clip(sbp + bp_trend["sbp_slope_per_month"] * horizon_months,
                              *BP_BOUNDS["sbp"]))
        dbp_h = float(np.clip(dbp + bp_trend["dbp_slope_per_month"] * horizon_months,
                              *BP_BOUNDS["dbp"]))
        if sbp_h - dbp_h < MIN_PULSE_PRESSURE:
            sbp_h = dbp_h + MIN_PULSE_PRESSURE
        if horizon_months > bp_trend["observed_span_months"]:
            notes.append(
                f"Projection horizon ({horizon_months:g} mo) is longer than the observed "
                f"history ({bp_trend['observed_span_months']:.1f} mo, "
                f"{bp_trend['num_visits']} visits); a linear extrapolation this far is crude.")

        # Cardiac output held constant: a deliberate simplification. In
        # established hypertension CO is typically near-normal while resistance
        # rises, so pressure changes map onto R and C.
        proj = windkessel_parameters(sbp_h, dbp_h, hr, co_lmin, cvp)
        proj["horizon_months"] = horizon_months
        proj["change_vs_baseline_pct"] = {
            "resistance": _pct_change(proj["resistance_mmhg_s_per_ml"],
                                      base["resistance_mmhg_s_per_ml"]),
            "compliance": _pct_change(proj["compliance_ml_per_mmhg"],
                                      base["compliance_ml_per_mmhg"]),
        }
        out["projected_if_trend_continues"] = proj

        p = (ml_derived or {}).get("hypertension_progression_proba")
        if p is None:
            skipped["probability_weighted"] = (
                "hypertension_progression_proba unavailable from ml_derived.py")
        else:
            w = lambda a, b: round((1 - p) * a + p * b, 3)
            out["probability_weighted"] = {
                "progression_probability_used": p,
                "resistance_mmhg_s_per_ml": w(base["resistance_mmhg_s_per_ml"],
                                              proj["resistance_mmhg_s_per_ml"]),
                "compliance_ml_per_mmhg": w(base["compliance_ml_per_mmhg"],
                                            proj["compliance_ml_per_mmhg"]),
            }
            notes.append(
                "probability_weighted treats the model's probability of reaching a worse "
                "BP category as the chance the trend continues -- a modelling choice, "
                "and only as reliable as the trajectory model behind it.")

    svr = base["svr_dyn_s_cm5"]
    out["interpretation"] = {
        "resistance": ("above the usual resting range (~800-1200 dyn*s/cm5)" if svr > 1200
                       else "below the usual resting range" if svr < 800
                       else "within the usual resting range (~800-1200 dyn*s/cm5)"),
        "compliance": "no universal cutoff (falls with age and hypertension); "
                      "interpret via the projected change, not the absolute value",
    }
    out["notes"] = notes
    return out, skipped


if __name__ == "__main__":
    # import json
    # from training.features import build_longitudinal_features
    # from ehr.derived import compute_rule_derived_parameters
    # from ehr.ml_derived import compute_ml_derived_parameters

    # # Stand-in for the (not yet built) visit store: 4 visits, one patient.
    # visits = pd.DataFrame({
    #     "patient_id": [101] * 4,
    #     "visit_date": pd.to_datetime(["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]),
    #     "sbp": [132, 138, 144, 150], "dbp": [84, 87, 90, 93],
    #     "heart_rate": [76, 78, 79, 81], "total_chol": [205, 208, 210, 212],
    #     "hdl": [45, 44, 44, 43], "ldl": [128, 130, 132, 135],
    #     "glucose": [98, 100, 102, 104], "creatinine": [0.95, 0.96, 0.97, 0.98],
    #     "bmi": [28.0, 28.3, 28.6, 28.9], "age": [61] * 4, "sex": ["M"] * 4,
    #     "smoker": [0] * 4, "diabetes": [0] * 4,
    # })

    # latest = visits.sort_values("visit_date").iloc[-1]
    # static = {"sbp": float(latest.sbp), "dbp": float(latest.dbp),
    #           "heart_rate": float(latest.heart_rate), "age": 61.0,
    #           "total_chol": 212.0, "hdl": 43.0, "ldl": 135.0, "glucose": 104.0,
    #           "creatinine": 0.98, "height_cm": 172.0, "weight_kg": 85.5}

    # rule, _ = compute_rule_derived_parameters(static, sex="M")
    # feats = build_longitudinal_features(visits).iloc[0].to_dict()
    # ml, _ = compute_ml_derived_parameters(static, rule, sex="M",
    #                                       longitudinal_features=feats)
    # trend = bp_trend_per_month(visits)

    # print("=== Case A: flow ASSUMED (no echo in the record) ===")
    # hemo, skipped = compute_hemodynamic_parameters(static, ml, trend, horizon_months=12)
    # print(json.dumps(hemo, indent=2))
    # print("skipped:", skipped)

    # print("\n=== Case B: same patient, echo stroke volume available (70 mL) ===")
    # hemo_b, _ = compute_hemodynamic_parameters({**static, "stroke_volume_ml": 70.0},
    #                                            ml, trend, horizon_months=6)
    # print(json.dumps({k: hemo_b[k] for k in
    #                   ("flow_source", "confidence", "baseline",
    #                    "projected_if_trend_continues")}, indent=2))
    pass
