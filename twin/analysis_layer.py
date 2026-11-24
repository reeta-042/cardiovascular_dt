"""
twin/analysis_layer.py -- Layer 4: the clinical report (build README Stage 7).

One dict in, one dict out: State (+ optionally the patient's rule-derived
clinical scores) -> a report that a person or a downstream service can read.

THE VALIDATION CONTRACT (this is gate 5)
Every number the report exposes is a field block carrying an explicit
`validated` boolean, so the caveat travels with the value instead of
living in a code comment:

  R, C, SV, medication/disease outputs
      validated = false. These come from a model whose only ground truth
      is a synthetic generator. planc_readme.md is blunt about what that
      means: "R corr 0.74 means given the generator's assumed physiology
      the model does not collapse the parameters to constants ... it does
      not mean R/C are clinically accurate."
  HR, SBP, DBP, MAP, PP
      validated = true WITH the measured error attached: these were
      checked against real held-out patient data (patient RMSE
      10.63 mmHg on the real TEST split, planc_readme.md, vs an 11.07
      baseline; HR correlation 0.957 on the same split).
  clinical scores
      deterministic guideline definitions are marked validated (nothing is
      being predicted), published risk equations are marked false (they
      were not validated in this project).

`build_report()` never invents a number: pressures come from the exact
solver applied to the state's theta, intervals from the state covariance,
clinical scores from whatever the caller has on file.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ehr.clinical_scores import bp_category
from twin.state_schema import THETA_NAMES, State, iso_from_ts
from twin.uncertainty import Z_90, interval_bounds
from physiology.numerical_windkessel import is_plausible, simulate

__all__ = [
    "build_report",
    "MEASURED_BP_ERROR",
    "THETA_UNITS",
    "UNVALIDATED_FIELDS",
]

# ---------------------------------------------------------------------------
# measured, real-data validation numbers (planc_readme.md, real TEST split)
# ---------------------------------------------------------------------------
MEASURED_BP_ERROR = {
    "source": "real held-out TEST split (planc_readme.md)",
    "patient_rmse_mmhg": 10.63,
    "baseline_patient_rmse_mmhg": 11.07,
    "segment_rmse_mmhg": 14.84,
}
MEASURED_HR_VALIDATION = {
    "source": "real held-out TEST split (planc_readme.md)",
    "hr_correlation": 0.957,
}
SYNTHETIC_ONLY_VALIDATION = {
    "source": "synthetic recovery against the generator (planc_readme.md)",
    "r_correlation": 0.738,
    "c_correlation": 0.912,
    "sv_correlation": 0.018,
    "caveat": ("measured against the synthetic generator, not against real "
               "invasive physiology -- no such ground truth exists in this "
               "repo; this certifies that parameters do not collapse, not "
               "that they are clinically accurate"),
}

THETA_UNITS = {"R": "mmHg*s/mL", "C": "mL/mmHg", "HR": "bpm", "SV": "mL"}

# every field that MUST report validated = false (asserted by gate 5)
UNVALIDATED_FIELDS = frozenset({
    "R", "C", "SV", "med_effect", "dynamic_state_output",
})

DEFINITION_FIELDS = frozenset({
    "bmi", "map", "pulse_pressure", "bp_category",
})
RISK_EQUATION_FIELDS = frozenset({
    "egfr", "ascvd_10yr_risk_pct",
})

OUT_OF_SCOPE_FIELDS = frozenset({
    "cha2ds2_vasc_score", "cha2ds2_vasc_label", "cha2ds2_vasc_detail",
})


def _field(value: Any, validated: bool, unit: Optional[str] = None,
           detail: Optional[Dict[str, Any]] = None,
           reason: Optional[str] = None) -> Dict[str, Any]:
    """One report field: the value plus the flag that must survive to
    whoever reads the report."""
    out: Dict[str, Any] = {"value": value, "validated": bool(validated)}
    if unit is not None:
        out["unit"] = unit
    if detail:
        out.update(detail)
    if reason is not None:
        out["reason"] = reason
    return out


def build_report(state: State,
                 rule_derived: Optional[Dict[str, Any]] = None,
                 static: Optional[Dict[str, Any]] = None
                 ) -> Dict[str, Any]:
    """Build the Layer-4 report for `state`.

    rule_derived / static : the patient's EHR-derived scores and record, if
    any are on file. Without them the report still builds -- it just says
    there is no clinical record attached instead of pretending one exists.
    """
    if not isinstance(state, State):
        raise ValueError(f"build_report needs a State, got {type(state)!r}")

    mean = np.asarray(state.theta_mean, dtype=np.float64)
    lo, hi = interval_bounds(mean, state.theta_cov, z=Z_90)
    std = np.sqrt(np.clip(np.diag(state.theta_cov), 0.0, None))

    # -- theta (the model's own parameters) ------------------------------
    theta: Dict[str, Any] = {}
    for i, name in enumerate(THETA_NAMES):
        if name == "HR":
            theta[name] = _field(
                float(mean[i]), True, THETA_UNITS[name],
                detail={"lo": float(lo[i]), "hi": float(hi[i]),
                        "std": float(std[i]),
                        "interval_level": 0.90,
                        "validation": dict(MEASURED_HR_VALIDATION)})
        else:
            theta[name] = _field(
                float(mean[i]), False, THETA_UNITS[name],
                detail={"lo": float(lo[i]), "hi": float(hi[i]),
                        "std": float(std[i]),
                        "interval_level": 0.90,
                        "validation": dict(SYNTHETIC_ONLY_VALIDATION)})

    # -- dynamics ---------------------------------------------------------
    med_effect = _field(
        float(state.med_effect), False, "a.u.",
        detail={"active_dynamic_state": state.active_dynamic_state,
                "validation": {"source": "state_transition.py",
                               "caveat": ("tau/alpha placeholders, never "
                                          "validated against real "
                                          "pharmacokinetics")}},
        reason=("effect variable of an optional dynamic state; unvalidated "
                "unless active_dynamic_state is None (in which case it is "
                "0 by construction)"))
    dynamics = {"active_dynamic_state": state.active_dynamic_state,
                "med_effect": med_effect}

    # -- pressure, from the exact solver on this theta --------------------
    x_bar = np.asarray(simulate(float(mean[0]), float(mean[1]),
                                float(mean[2]), float(mean[3])),
                       dtype=np.float64)
    plausible = bool(is_plausible(x_bar))
    pressure: Dict[str, Any] = {}
    for key, value in zip(("SBP", "DBP", "MAP", "PP"),
                          np.asarray(x_bar).ravel()[:4]):
        pressure[key] = _field(
            float(value), True, "mmHg",
            detail={"physiologically_plausible": plausible,
                    "measured_error": dict(MEASURED_BP_ERROR)})

    # -- clinical scores --------------------------------------------------
    clinical: Dict[str, Any]
    if rule_derived:
        clinical = {}
        skipped_out_of_scope = False
        for key in sorted(rule_derived):
            if key in OUT_OF_SCOPE_FIELDS:
                skipped_out_of_scope = True
                continue
            value = rule_derived[key]
            if key in RISK_EQUATION_FIELDS:
                clinical[key] = _field(
                    value, False,
                    detail={"validation": {
                        "source": "published risk equation",
                        "caveat": ("not validated in this project; "
                                   "hypothesis-generating at best")}})
            elif key in DEFINITION_FIELDS:
                clinical[key] = _field(
                    value, True,
                    detail={"validation": {
                        "source": "deterministic guideline definition "
                                  "(ehr/clinical_scores.py)",
                        "caveat": "a threshold applied to a measured value, "
                                  "not a prediction"}})
            else:
                clinical[key] = _field(
                    value, False,
                    detail={"validation": {
                        "source": "EHR record as supplied",
                        "caveat": "carried through from the source document; "
                                  "no validation performed here"}})
        clinical["available"] = True
        if skipped_out_of_scope:
            clinical["out_of_scope_note"] = (
                "stroke-specific scores are outside this build's scope and "
                "were not reported")
    else:
        clinical = {"available": False,
                    "note": "no EHR record on file for this patient"}

    report: Dict[str, Any] = {
        "patient_id": state.patient_id,
        "generated_from_timestamp": float(state.last_updated),
        "generated_from_timestamp_iso": iso_from_ts(state.last_updated),
        "model_version": state.model_version,
        "theta": theta,
        "dynamics": dynamics,
        "pressure": pressure,
        "clinical": clinical,
        "summary": _summary(state, theta, pressure, dynamics, clinical),
        "clinician_summary": _clinician_summary(state, theta, pressure, dynamics, clinical),
        "patient_summary": _patient_summary(state, theta, pressure, dynamics, clinical),
        "notes": [
            "R/C/SV and any dynamic-state output are UNVALIDATED model "
            "parameters: read them as directional, never as measurements.",
            "SBP/DBP/MAP/PP are exact-solver outputs of those parameters "
            f"and carry their measured real-data error "
            f"({MEASURED_BP_ERROR['patient_rmse_mmhg']} mmHg patient RMSE).",
        ],
    }
    return report


def _summary(state: State, theta: Dict[str, Any],
             pressure: Dict[str, Any], dynamics: Dict[str, Any],
             clinical: Dict[str, Any]) -> str:
    """One paragraph a clinician can read without opening the dict."""
    parts = [f"Patient {state.patient_id} at "
             f"{iso_from_ts(state.last_updated)}:"]
    r, c, hr, sv = theta["R"], theta["C"], theta["HR"], theta["SV"]
    parts.append(
        f"vascular parameters R {r['value']:.2f} "
        f"[{r['lo']:.2f}, {r['hi']:.2f}] and C {c['value']:.2f} "
        f"[{c['lo']:.2f}, {c['hi']:.2f}] ({r['unit']}, {c['unit']}) are "
        f"unvalidated model outputs; SV {sv['value']:.1f} {sv['unit']} "
        f"likewise.")
    parts.append(
        f"Heart rate {hr['value']:.0f} {hr['unit']} "
        f"(validated on real held-out data).")
    parts.append(
        f"Simulated pressures {pressure['SBP']['value']:.0f}/"
        f"{pressure['DBP']['value']:.0f} mmHg "
        f"(MAP {pressure['MAP']['value']:.0f}, PP "
        f"{pressure['PP']['value']:.0f}), plausible="
        f"{pressure['SBP']['physiologically_plausible']}, measured error "
        f"{MEASURED_BP_ERROR['patient_rmse_mmhg']} mmHg patient RMSE.")
    active = dynamics["active_dynamic_state"]
    if active is None:
        parts.append("No dynamic state is active.")
    else:
        parts.append(
            f"Dynamic state '{active}' is active with effect "
            f"{dynamics['med_effect']['value']:.2f} -- an unvalidated "
            f"placeholder model.")
    if clinical.get("available"):
        category = clinical.get("bp_category")
        if isinstance(category, dict) and "value" in category:
            parts.append(f"EHR on file: BP category "
                         f"{category['value']}.")
    else:
        parts.append("No EHR record on file.")
    return " ".join(parts)


def _determine_patient_guidance(bp_category_str: str, plausible: bool,
                                sbp: float, dbp: float, hr: float) -> Dict[str, Any]:
    """Deterministic non-pharmacological lifestyle and dietary guidance.

    Grounded in ACC/AHA 2017 & ESC 2023 hypertension guidelines.
    """
    cat_lower = bp_category_str.lower()
    is_crisis = "crisis" in cat_lower or sbp >= 180.0 or dbp >= 120.0
    is_stage2 = "stage 2" in cat_lower or sbp >= 140.0 or dbp >= 90.0
    is_stage1 = "stage 1" in cat_lower or sbp >= 130.0 or dbp >= 80.0
    is_elevated = "elevated" in cat_lower or (sbp >= 120.0 and dbp < 80.0)

    # 1. Diet guidance (DASH eating plan & sodium targets)
    diet: List[str] = [
        "Follow the Dietary Approaches to Stop Hypertension (DASH) eating plan: focus on vegetables, fruits, whole grains, and low-fat dairy.",
        "Limit dietary foods high in saturated fats and avoid trans fats.",
    ]
    if is_stage2 or is_crisis:
        diet.append("Strict sodium target: Reduce sodium intake to under 1,500 mg per day.")
        diet.append("Enhance dietary potassium intake (3,500-5,000 mg/day) through whole foods unless contraindicated by renal disease.")
    elif is_stage1 or is_elevated:
        diet.append("Moderate sodium reduction: Aim for less than 2,000 mg of sodium per day (approx. 1 teaspoon of table salt).")
        diet.append("Include potassium-rich foods (bananas, spinach, sweet potatoes, legumes) daily.")
    else:
        diet.append("Maintain a balanced diet rich in dietary fiber and keep sodium intake below 2,300 mg per day.")

    # 2. Activity guidance
    if is_crisis:
        activity: List[str] = [
            "Rest immediately and avoid vigorous or strenuous physical exertion until evaluated by a healthcare professional.",
        ]
    else:
        activity = [
            "Aim for at least 150 minutes of moderate-intensity aerobic exercise per week (e.g., 30 minutes of brisk walking 5 days a week).",
            "Incorporate dynamic resistance / strength training 2 to 3 days per week.",
            "Maintain a healthy body weight; modest weight loss reduces systolic and diastolic vascular load.",
        ]

    # 3. Monitoring guidance
    monitoring: List[str] = [
        "Record your blood pressure and heart rate twice daily (morning and evening) under resting conditions.",
        "Wear your monitoring sensor consistently to capture longitudinal cardiovascular trends.",
    ]

    # 4. Red-flag escalation triggers
    red_flags: List[str] = []
    is_emergency = False

    if is_crisis:
        red_flags.append(
            "CRITICAL: Severely high blood pressure detected (SBP >= 180 or DBP >= 120 mmHg). "
            "Seek emergency medical evaluation immediately if you experience chest pain, shortness of breath, severe headache, numbness/weakness, or vision changes."
        )
        is_emergency = True
    elif is_stage2:
        red_flags.append(
            "Elevated cardiovascular risk (Stage 2 Hypertension). Schedule an appointment with your healthcare provider for clinical review."
        )

    if sbp < 90.0 or dbp < 60.0:
        red_flags.append(
            "Low blood pressure warning (Hypotension). If experiencing dizziness, lightheadedness, or feeling faint, sit or lie down immediately and consult your doctor."
        )

    if hr > 120.0:
        red_flags.append(
            f"High resting heart rate detected ({int(hr)} bpm). Rest in a seated position; if rapid heart rate persists with dizziness or palpitations, contact a physician."
        )
        is_emergency = True
    elif hr < 45.0:
        red_flags.append(
            f"Low resting heart rate detected ({int(hr)} bpm). Consult your clinician if accompanied by fatigue, weakness, or lightheadedness."
        )

    return {
        "diet": diet,
        "activity": activity,
        "monitoring": monitoring,
        "red_flags": red_flags,
        "is_emergency": is_emergency,
    }


def _clinician_summary(state: State, theta: Dict[str, Any],
                       pressure: Dict[str, Any], dynamics: Dict[str, Any],
                       clinical: Dict[str, Any]) -> Dict[str, Any]:
    """Dense, technical assessment for healthcare providers."""
    r, c, hr, sv = theta["R"], theta["C"], theta["HR"], theta["SV"]
    sbp = pressure["SBP"]["value"]
    dbp = pressure["DBP"]["value"]
    map_val = pressure["MAP"]["value"]
    pp = pressure["PP"]["value"]

    c_val = c["value"]
    r_val = r["value"]

    stiffness_flag = "normal"
    if c_val < 0.8:
        stiffness_flag = "stiffened_compliance_low"
    elif c_val > 1.8:
        stiffness_flag = "elevated_compliance"

    resistance_flag = "normal"
    if r_val > 1.5:
        resistance_flag = "elevated_resistance"
    elif r_val < 0.8:
        resistance_flag = "low_resistance"

    active = dynamics.get("active_dynamic_state")
    med_effect = dynamics.get("med_effect", {}).get("value", 0.0)

    notes = [
        f"Simulated hemodynamics at {iso_from_ts(state.last_updated)}: SBP {sbp:.1f} mmHg, DBP {dbp:.1f} mmHg, MAP {map_val:.1f} mmHg, PP {pp:.1f} mmHg.",
        f"Vascular estimates: Systemic vascular resistance R = {r_val:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] mmHg*s/mL ({resistance_flag}); Arterial compliance C = {c_val:.2f} [{c['lo']:.2f}, {c['hi']:.2f}] mL/mmHg ({stiffness_flag}).",
        f"Stroke volume SV = {sv['value']:.1f} mL, HR = {hr['value']:.0f} bpm (measured error +/- 10.6 mmHg patient RMSE).",
    ]
    if stiffness_flag == "stiffened_compliance_low":
        notes.append("Reduced arterial compliance indicated: consistent with increased vascular stiffness / arterial aging.")
    if active:
        notes.append(f"Dynamic state active: '{active}' with effect {med_effect:.2f}.")

    return {
        "text": " ".join(notes),
        "hemodynamic_assessment": {
            "vascular_resistance_category": resistance_flag,
            "arterial_compliance_category": stiffness_flag,
            "is_plausible": pressure["SBP"]["physiologically_plausible"],
            "model_error_rmse_mmhg": MEASURED_BP_ERROR["patient_rmse_mmhg"],
        },
        "validation_caveat": (
            "R, C, and SV are unvalidated model estimates derived via Windkessel ODE solver; "
            "interpret directionally alongside clinical cuff and lab markers."
        ),
    }


def _patient_summary(state: State, theta: Dict[str, Any],
                     pressure: Dict[str, Any], dynamics: Dict[str, Any],
                     clinical: Dict[str, Any]) -> Dict[str, Any]:
    """8th-grade reading level summary with actionable lifestyle advice for patients."""
    sbp = pressure["SBP"]["value"]
    dbp = pressure["DBP"]["value"]
    hr = theta["HR"]["value"]
    plausible = pressure["SBP"]["physiologically_plausible"]

    category = bp_category(sbp, dbp)

    status_explanations = {
        "Normal": (
            f"Your blood pressure is currently in the normal range at approximately {int(round(sbp))}/{int(round(dbp))} mmHg. "
            f"Your resting heart rate is {int(round(hr))} beats per minute. Keep up your healthy daily habits!"
        ),
        "Elevated": (
            f"Your blood pressure is slightly elevated at approximately {int(round(sbp))}/{int(round(dbp))} mmHg. "
            f"This is not high blood pressure yet, but taking steps today with diet and physical activity can prevent it from increasing."
        ),
        "Hypertension Stage 1": (
            f"Your blood pressure is in the Stage 1 range at approximately {int(round(sbp))}/{int(round(dbp))} mmHg. "
            f"Your doctor can help you with healthy lifestyle changes and monitor whether treatment is needed."
        ),
        "Hypertension Stage 2": (
            f"Your blood pressure is in the Stage 2 range at approximately {int(round(sbp))}/{int(round(dbp))} mmHg. "
            f"We recommend checking in with your healthcare team to review your blood pressure numbers and management plan."
        ),
        "Hypertensive Crisis": (
            f"Your blood pressure is severely high at approximately {int(round(sbp))}/{int(round(dbp))} mmHg. "
            f"Please take this reading seriously. If you have any unusual symptoms, seek medical care right away."
        ),
        "Unclassified": (
            f"Your estimated blood pressure is {int(round(sbp))}/{int(round(dbp))} mmHg with a resting heart rate of {int(round(hr))} bpm."
        ),
    }

    status_text = status_explanations.get(category, status_explanations["Unclassified"])
    guidance = _determine_patient_guidance(category, plausible, sbp, dbp, hr)

    return {
        "reading_level": "8th-grade",
        "bp_category": category,
        "status_text": status_text,
        "guidance": {
            "diet": guidance["diet"],
            "activity": guidance["activity"],
            "monitoring": guidance["monitoring"],
        },
        "red_flags": guidance["red_flags"],
        "has_emergency_alert": guidance["is_emergency"],
    }

