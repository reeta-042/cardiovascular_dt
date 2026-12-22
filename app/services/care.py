"""Build a current care view from a patient-scoped history."""

import time
from copy import deepcopy

from app.services import narratives
from app.store import store
from twin.care import RED_FLAGS, care_plan, day


def care_for(patient_id):
    # Include older answers even when a later visit updates just one goal.
    records = []
    while True:
        batch = store.list_records(patient_id, limit=100, offset=len(records))
        records.extend(batch)
        if len(batch) < 100:
            break
    return care_plan(records, store.list_observations(patient_id, limit=50), time.time())


def with_care(report, plan, *, patient=None, status=None):
    """Refresh advice without rewriting a historical model report."""
    if not report or not report.get("patient_summary"):
        narratives.explain_status(status, reason="no_report")
        return report
    report = deepcopy(report)
    summary = report["patient_summary"]
    urgent = plan["review"] in ("emergency_symptoms", "urgent_cuff_review")
    if not summary.get("has_emergency_alert") or urgent:
        summary["guidance"] = deepcopy(plan["guidance"])
    if urgent:
        summary["has_emergency_alert"] = True
        summary["status_text"] = plan["next_action"]
        summary["red_flags"] = [plan["next_action"]]
    elif not summary.get("has_emergency_alert"):
        # Older stored reports put the universal safety notice in the alert list.
        summary["red_flags"] = [msg for msg in summary.get("red_flags", []) if msg != RED_FLAGS]
    summary["safety_advice"] = RED_FLAGS
    monitoring = summary.setdefault("guidance", {}).setdefault("monitoring", [])
    if not any(RED_FLAGS in msg for msg in monitoring):
        monitoring.append(RED_FLAGS)

    clinician = report.get("clinician_summary") or {}
    summary["source"] = clinician["source"] = "deterministic_rules"
    recorded = plan.get("latest_recorded_bp")
    historical = (report.get("estimate_provenance") or {}).get("historical")
    recorded_line = None
    if recorded and not historical:
        label = {"clinic_cuff": "Clinic cuff", "home_cuff": "Home cuff"}.get(
            recorded.get("bp_source"), "Recorded BP (source unspecified)")
        recorded_line = (f"{recorded['sbp']:g}/{recorded['dbp']:g} mmHg "
                         f"({label}, {day(recorded['measurement_timestamp'])})")
    if patient is None:
        narratives.explain_status(status, reason="ai_disabled_for_request")
    elif narratives.summaries(patient, report, plan, recorded_line, status=status):
        return report
    if recorded_line:
        line = (f"{label} on {day(recorded['measurement_timestamp'])} "
                f"was {recorded['sbp']:g}/{recorded['dbp']:g} mmHg.")
        clinician["text"] = f"{line} {clinician.get('text', '')}".strip()
        if not summary.get("has_emergency_alert"):
            summary["status_text"] = f"{line} {summary.get('status_text', '')}".strip()
    summary["text"] = summary.get("status_text", "")
    p = report.get("pressure") or {}
    if p.get("SBP") and p.get("DBP") and not summary.get("has_emergency_alert"):
        summary["text"] = (f"Estimated BP {p['SBP']['value']:.0f}/{p['DBP']['value']:.0f} mmHg. "
                           + summary["text"])
    return report
