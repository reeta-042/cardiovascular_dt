"""Build a current care view from a patient-scoped history."""

import time
from copy import deepcopy

from app.store import store
from twin.care import care_plan


def care_for(patient_id):
    # Include older answers even when a later visit updates just one goal.
    records = []
    while True:
        batch = store.list_records(patient_id, limit=100, offset=len(records))
        records.extend(batch)
        if len(batch) < 100:
            break
    return care_plan(records, store.list_observations(patient_id, limit=50), time.time())


def with_care(report, plan):
    """Refresh advice without rewriting a historical model report."""
    if not report or not report.get("patient_summary"):
        return report
    report = deepcopy(report)
    summary = report["patient_summary"]
    urgent = plan["review"] in ("emergency_symptoms", "urgent_cuff_review")
    if not summary.get("has_emergency_alert") or urgent:
        summary["guidance"] = plan["guidance"]
    if urgent:
        summary["has_emergency_alert"] = True
        summary["status_text"] = plan["next_action"]
    return report
