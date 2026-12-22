"""Turn solved hemodynamic facts into grounded LLM explanations.

Never sends patient identifiers (name, patient_id, phone, DOB, hospital) to any
cloud LLM. Never asks a provider to compute vitals or make treatment decisions.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional

from agents.narrative import (
    SCENARIO_SYSTEM,
    SPECIALIST_SYSTEM,
    SUMMARIES_SYSTEM,
    synthesize,
)
from app.security.rbac import has_active_consent
from deployment.config import settings
from deployment.hosted import api_client, enabled

log = logging.getLogger(__name__)
URGENT = {"emergency_symptoms", "urgent_cuff_review", "low_cuff_review"}


def explain_status(status, origin=None, reason=None):
    """Keep writer diagnostics outside the stored report and numerical results."""
    if status is None:
        return
    status["explanation_source"] = (origin or {}).get("source") or "deterministic_rules"
    if origin and origin.get("model"):
        status["explanation_model"] = origin["model"]
    if reason:
        status["explanation_skip_reason"] = reason


def _run_writer(patient, *, system: str, facts: Dict[str, Any], keys,
                direction_guards=None, extra_allowed_numbers=None):
    """Run the configured hosted LLM writer with consent and switch checks."""
    if patient is None:
        return None, "no_patient_context"
    if not enabled("CARDIOSYNX_AI_NARRATIVES", True):
        return None, "narratives_disabled"
    if not enabled("LLM_API_ENABLED", settings.llm_api_enabled):
        return None, "llm_api_disabled"
    client = api_client()
    if client is None:
        return None, "no_llm_provider_configured"
    if not has_active_consent(patient):
        log.info("Skipping hosted LLM narrative: patient consent not granted/expired.")
        return None, "consent_required"
    try:
        paragraphs, origin = synthesize(
            client,
            system=system,
            facts=facts,
            keys=keys,
            direction_guards=direction_guards,
            extra_allowed_numbers=extra_allowed_numbers,
        )
        return (paragraphs, origin), None
    except Exception as exc:
        # Never log API keys, provider payloads, or patient data.
        log.warning("Grounded narrative unavailable (%s). Keeping deterministic text.",
                    type(exc).__name__)
        return None, f"provider_error:{type(exc).__name__}"


def summaries(patient, report, plan, recorded_line, *, status=None):
    """Generate grounded patient and clinician summaries from solved visit facts."""
    summary = report["patient_summary"]
    clinician = report.get("clinician_summary")
    p = report.get("pressure") or {}
    theta = report.get("theta") or {}
    hr = theta.get("HR") or {}
    sv = theta.get("SV") or {}
    r_est = theta.get("R") or {}
    c_est = theta.get("C") or {}
    quantities = [hr, *(p.get(key) for key in ("SBP", "DBP", "MAP", "PP"))]
    if plan["review"] in URGENT or summary.get("has_emergency_alert") or summary.get("red_flags"):
        explain_status(status, reason="urgent_review")
        return None
    if (report.get("estimate_provenance") or {}).get("historical"):
        explain_status(status, reason="historical_estimate")
        return None
    if (not clinician or not summary.get("status_text")
            or not all(isinstance(q, dict) and isinstance(q.get("value"), (float, int))
                       and math.isfinite(q["value"]) for q in quantities)
            or not p["SBP"].get("physiologically_plausible")):
        explain_status(status, reason="estimate_unavailable_or_implausible")
        return None

    hr_v = round(float(hr["value"]), 1)
    sv_v = round(float(sv["value"]), 1) if isinstance(sv.get("value"), (int, float)) else None
    co_v = round((hr_v * sv_v) / 1000.0, 2) if sv_v is not None else None

    facts: Dict[str, Any] = {
        "estimated_pressures_mmhg": {
            "SBP": round(float(p["SBP"]["value"]), 1),
            "DBP": round(float(p["DBP"]["value"]), 1),
            "MAP": round(float(p["MAP"]["value"]), 1),
            "PP": round(float(p["PP"]["value"]), 1),
        },
        "estimated_hemodynamics": {
            "heart_rate_bpm": hr_v,
            "stroke_volume_ml": sv_v,
            "cardiac_output_l_per_min": co_v,
            "vascular_resistance_R_mmhg_s_per_ml": (
                round(float(r_est["value"]), 2)
                if isinstance(r_est.get("value"), (int, float)) else None
            ),
            "arterial_compliance_C_ml_per_mmhg": (
                round(float(c_est["value"]), 2)
                if isinstance(c_est.get("value"), (int, float)) else None
            ),
        },
        "recorded_cuff": recorded_line,
        "care_review_status": plan.get("review"),
        "model_caveat": (
            "R, C, and SV are unvalidated Windkessel model intermediates. "
            "Confirm blood pressure with a validated upper-arm cuff."
        ),
    }

    result, reason = _run_writer(
        patient,
        system=SUMMARIES_SYSTEM,
        facts=facts,
        keys=("patient", "clinician"),
    )
    explain_status(status, result[1] if result else None, reason)
    if result is None:
        return None
    paragraphs, origin = result
    base_status = summary["status_text"]
    patient_text = paragraphs["patient"]
    if base_status and base_status not in patient_text:
        patient_text = f"{patient_text} {base_status}".strip()
    summary.update(origin, text=patient_text, status_text=patient_text)
    clinician.update(origin, text=paragraphs["clinician"])
    return True


def specialist(patient, hemo, plan, *, status=None):
    """Generate a grounded cardiology opening from filtered longitudinal hemodynamics."""
    if plan["review"] in URGENT:
        explain_status(status, reason="urgent_review")
        return None
    p = hemo["pressures"]
    recorded = plan.get("latest_recorded_bp")
    recorded_cuff = None
    if recorded:
        recorded_cuff = {
            "SBP": round(float(recorded["sbp"]), 1),
            "DBP": round(float(recorded["dbp"]), 1),
            "source": recorded.get("bp_source") or "unspecified",
        }
    facts: Dict[str, Any] = {
        "filtered_pressures_mmhg": {
            "SBP": round(float(p["SBP"]), 1),
            "DBP": round(float(p["DBP"]), 1),
            "MAP": round(float(p["MAP"]), 1),
            "PP": round(float(p["PP"]), 1),
        },
        "filtered_hemodynamics": {
            "heart_rate_bpm": round(float(hemo["heart_rate_bpm"]), 1),
            "stroke_volume_ml": round(float(hemo["stroke_volume_ml"]), 1),
            "cardiac_output_l_per_min": round(float(hemo["cardiac_output_l_per_min"]), 2),
            "resistance_R_mmhg_s_per_ml": round(float(hemo.get("R_systemic_resistance", hemo.get("resistance_R_mmhg_s_per_ml", 0.0))), 2),
            "compliance_C_ml_per_mmhg": round(float(hemo.get("C_arterial_compliance", hemo.get("compliance_C_ml_per_mmhg", 0.0))), 2),
        },
        "recorded_cuff": recorded_cuff,
        "care_review_status": plan.get("review"),
        "model_caveat": (
            "R, C, and SV are unvalidated longitudinal Windkessel model parameters. "
            "Confirm blood pressure clinically with a validated cuff."
        ),
    }
    result, reason = _run_writer(
        patient,
        system=SPECIALIST_SYSTEM,
        facts=facts,
        keys=("specialist",),
    )
    explain_status(status, result[1] if result else None, reason)
    return result


def scenario(patient, result) -> Optional[Dict[str, Any]]:
    """Generate an expanded, physiology-grounded explanation of a what-if simulation."""
    if not result.get("plausible"):
        result["_narrative_skip_reason"] = "implausible_scenario"
        return None

    base_p = result["baseline"]["pressures"]
    scen_p = result["scenario"]["pressures"]
    base_th = result["baseline"]["theta_mean"]
    scen_th = result["scenario"]["theta_mean"]
    base_co = round((float(base_th[2]) * float(base_th[3])) / 1000.0, 2)
    scen_co = round((float(scen_th[2]) * float(scen_th[3])) / 1000.0, 2)

    deltas = {
        key: round(float(result["pressure_delta_mmhg"][key]), 1)
        for key in ("SBP", "DBP", "MAP", "PP")
        if key in result["pressure_delta_mmhg"]
    }
    direction = {
        key: ("rose" if val > 0.5 else ("fell" if val < -0.5 else "unchanged"))
        for key, val in deltas.items()
    }
    applied = [
        {
            "parameter": item["parameter"],
            "old": round(float(item["old"]), 2 if item["parameter"] in ("R", "C") else 1),
            "new": round(float(item["new"]), 2 if item["parameter"] in ("R", "C") else 1),
            "delta": round(float(item["new"]) - float(item["old"]),
                           2 if item["parameter"] in ("R", "C") else 1),
            "unit": item["unit"],
        }
        for item in (result.get("applied_changes") or [])
        if abs(float(item["new"]) - float(item["old"])) > 1e-4
    ]

    facts: Dict[str, Any] = {
        "simulation_mode": result["simulation_mode"],
        "baseline": {
            "SBP": round(float(base_p["SBP"]), 1),
            "DBP": round(float(base_p["DBP"]), 1),
            "MAP": round(float(base_p["MAP"]), 1),
            "PP": round(float(base_p["PP"]), 1),
            "HR": round(float(base_th[2]), 1),
            "SV": round(float(base_th[3]), 1),
            "CO_L_per_min": base_co,
            "R": round(float(base_th[0]), 2),
            "C": round(float(base_th[1]), 2),
        },
        "scenario": {
            "SBP": round(float(scen_p["SBP"]), 1),
            "DBP": round(float(scen_p["DBP"]), 1),
            "MAP": round(float(scen_p["MAP"]), 1),
            "PP": round(float(scen_p["PP"]), 1),
            "HR": round(float(scen_th[2]), 1),
            "SV": round(float(scen_th[3]), 1),
            "CO_L_per_min": scen_co,
            "R": round(float(scen_th[0]), 2),
            "C": round(float(scen_th[1]), 2),
        },
        "pressure_delta_mmhg": deltas,
        "direction": direction,
        "cardiac_output_delta_l_per_min": round(scen_co - base_co, 2),
        "applied_changes": applied,
        "requested_targets": {
            k: round(float(v), 2)
            for k, v in (result.get("requested_targets") or {}).items()
        },
        "assumptions": (result.get("warnings") or [""])[0],
    }

    written, reason = _run_writer(
        patient,
        system=SCENARIO_SYSTEM,
        facts=facts,
        keys=("scenario",),
        direction_guards={"SBP": deltas.get("SBP", 0.0), "DBP": deltas.get("DBP", 0.0)},
    )
    if written is None:
        if reason:
            result["_narrative_skip_reason"] = reason
        return None
    paragraphs, origin = written
    # Keep the deterministic numerical summary + explicit assumptions & warnings,
    # placing the expanded grounded physiology explanation directly below the header.
    heading, _, rest = result["explanation"].partition("\n")
    result["explanation"] = "\n".join([heading, paragraphs["scenario"], rest])
    result["narrative"] = origin
    return origin
