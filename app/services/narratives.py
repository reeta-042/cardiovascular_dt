"""Turn solved facts into a language task. Never ask a provider to solve the twin."""

from __future__ import annotations

import logging
import math

from agents.narrative import compose
from app.security.rbac import has_active_consent
from deployment.hosted import api_client, enabled

log = logging.getLogger(__name__)
URGENT = {"emergency_symptoms", "urgent_cuff_review", "low_cuff_review"}


def _write(patient, groups, values):
    if patient is None or not enabled("CARDIOSYNX_AI_NARRATIVES", True):
        return None
    try:
        client = api_client()
        if client is not None and has_active_consent(patient):
            return compose(client, groups, values)
    except Exception as exc:
        # Avoid logging provider payloads, tokens, or patient data on errors.
        log.warning("Narrative unavailable (%s). Keeping verified text.", type(exc).__name__)
    return None


def summaries(patient, report, plan, recorded_line):
    """Verbalize a display copy. Keep consent, alerts and advice under local control."""
    summary = report["patient_summary"]
    clinician = report.get("clinician_summary")
    p = report.get("pressure") or {}
    hr = (report.get("theta") or {}).get("HR") or {}
    quantities = [hr, *(p.get(key) for key in ("SBP", "DBP", "MAP", "PP"))]
    if (not clinician or not summary.get("status_text")
            or not all(isinstance(q, dict) and isinstance(q.get("value"), (float, int))
                       and math.isfinite(q["value"]) for q in quantities)
            or not p["SBP"].get("physiologically_plausible")
            or summary.get("has_emergency_alert") or summary.get("red_flags")
            or plan["review"] in URGENT
            or (report.get("estimate_provenance") or {}).get("historical")):
        return
    groups = {
        "patient": [
            ["the model estimates your blood pressure at {bp}", "your estimated blood pressure is {bp}"],
            ["your estimated heart rate is {hr}", "the model estimates your heart rate at {hr}"],
        ],
        "clinician": [
            ["the model estimates BP at {bp}", "estimated BP is {bp}"],
            ["estimated heart rate is {hr}", "the model estimates HR at {hr}"],
            ["the model gives a mean arterial pressure of {map} and pulse pressure of {pp}",
             "estimated MAP is {map} and estimated pulse pressure is {pp}"],
        ],
    }
    if recorded_line:
        for clauses in groups.values():
            clauses.append(["the latest recorded entry was {recorded}", "the chart also records {recorded}"])
    values = {"bp": f"{p['SBP']['value']:.0f}/{p['DBP']['value']:.0f} mmHg",
              "hr": f"{hr['value']:.0f} bpm", "recorded": recorded_line,
              "map": f"{p['MAP']['value']:.1f} mmHg", "pp": f"{p['PP']['value']:.1f} mmHg"}
    result = _write(patient, groups, values)
    if result is None:
        return
    paragraphs, origin = result
    text = paragraphs["patient"] + " " + summary["status_text"]
    summary.update(origin, text=text, status_text=text)
    clinician.update(origin, text=(
        paragraphs["clinician"] + " R, C and stroke volume are model parameters. "
        "Vascular disease cannot be inferred from these values. Confirm pressure with a validated cuff."
    ))
    return True


def specialist(patient, hemo, plan):
    """Compose only the opening findings. EHR context and impressions stay local."""
    if plan["review"] in URGENT:
        return None
    p = hemo["pressures"]
    clauses = [
        ["the longitudinal filter estimates BP at {bp}", "the filtered BP estimate is {bp}"],
        ["estimated MAP is {map} and pulse pressure is {pp}", "the model gives MAP {map} and PP {pp}"],
        ["modelled HR is {hr}, SV {sv} and CO {co}", "the model estimates HR {hr}, SV {sv} and CO {co}"],
    ]
    return _write(patient, {"specialist": clauses}, {
        "bp": f"{p['SBP']:.1f}/{p['DBP']:.1f} mmHg", "map": f"{p['MAP']:.1f} mmHg",
        "pp": f"{p['PP']:.1f} mmHg", "hr": f"{hemo['heart_rate_bpm']:.1f} bpm",
        "sv": f"{hemo['stroke_volume_ml']:.1f} mL", "co": f"{hemo['cardiac_output_l_per_min']:.2f} L/min",
    })


def scenario(patient, result):
    """Describe verified deltas, preserving the solver output and all caveats."""
    if not result["plausible"]:
        return None
    target = result["simulation_mode"] == "inverse_target"
    groups = [[
        "the solver fitted the supplied BP target" if target else "the solver computed BP from the changed inputs",
        "BP was supplied as a target" if target else "BP was calculated from the selected model inputs",
    ]]
    values = {}
    for key, name in (("SBP", "systolic pressure"), ("DBP", "diastolic pressure")):
        delta = round(result["pressure_delta_mmhg"][key], 1)
        slot = "{" + key + "}"
        values[key] = f"{abs(delta):.1f} mmHg"
        if delta:
            direction, verb = ("higher", "rose") if delta > 0 else ("lower", "fell")
            groups.append([f"{name} was {slot} {direction} than baseline", f"{name} {verb} by {slot}"])
        else:
            groups.append([f"{name} stayed at baseline to the precision shown",
                           f"{name} was unchanged at the displayed precision"])
    written = _write(patient, {"scenario": groups}, values)
    if written is None:
        return None
    paragraphs, origin = written
    # Keep the numerical comparison, explicit assumptions and treatment warning.
    heading, _, rest = result["explanation"].partition("\n")
    result["explanation"] = "\n".join([heading, paragraphs["scenario"], rest])
    result["narrative"] = origin
    return origin
