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

from typing import Any, Dict, Optional

import numpy as np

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
