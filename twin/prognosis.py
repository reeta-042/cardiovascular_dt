"""Twin-history prognosis adapter for next-visit hypertension progression.

This module adapts ordered twin events into the feature contract used by the
existing hypertension trajectory model. It is research-only and returns an
explicit not-ready result when the trained artifact is unavailable.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd

from ehr.clinical_scores import bp_category
from training.features import build_longitudinal_features
from twin.state_schema import EHRUpdateEvent, Event

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DEFAULT_MODEL_PATH = os.path.join(
    _ROOT, "data", "hypertension_trajectory_model.joblib")
MODEL_PATH = os.environ.get("CARDIOTWIN_PROGNOSIS_MODEL") or (
    os.path.join(os.environ["CARDIOTWIN_MODEL_DIR"],
                 "hypertension_trajectory_model.joblib")
    if os.environ.get("CARDIOTWIN_MODEL_DIR") else _DEFAULT_MODEL_PATH)
MIN_HISTORY_VISITS = 3


def _result(status: str, confidence: str, reason: str,
            **extra: Any) -> Dict[str, Any]:
    """Build a status-carrying prognosis response."""
    out = {
        "status": status,
        "confidence": confidence,
        "target": "next_visit_hypertension_progression",
        "validation_status": "research_only",
        "reason": reason,
    }
    out.update(extra)
    return out


def _history_rows(events: Iterable[Event]) -> List[Dict[str, Any]]:
    """Use recorded BP pairs only. Sensor estimates cannot become outcome labels."""
    rows: List[Dict[str, Any]] = []
    for event in events:
        if not isinstance(event, EHRUpdateEvent):
            continue
        static = event.static
        if any(static.get(name) is None for name in ("sbp", "dbp", "heart_rate")):
            continue
        row = {
            "patient_id": event.patient_id,
            "visit_date": pd.to_datetime(event.timestamp, unit="s", utc=True),
            "sbp": float(static["sbp"]),
            "dbp": float(static["dbp"]),
            "heart_rate": float(static["heart_rate"]),
            "total_chol": float(static.get("total_chol", 0.0) or 0.0),
            "hdl": float(static.get("hdl", 0.0) or 0.0),
            "ldl": float(static.get("ldl", 0.0) or 0.0),
            "glucose": float(static.get("glucose", 0.0) or 0.0),
            "creatinine": float(static.get("creatinine", 0.0) or 0.0),
            "bmi": float(static.get("bmi", 0.0) or 0.0),
            "age": float(static.get("age", 0.0) or 0.0),
            "sex": static.get("sex", "U"),
            "smoker": int(bool(static.get("smoker", False))),
            "diabetes": int(bool(static.get("diabetes", False))),
        }
        row["bp_category"] = bp_category(row["sbp"], row["dbp"])
        rows.append(row)
    return rows


def _model_features(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build and align model inputs without using future events."""
    features = build_longitudinal_features(pd.DataFrame(rows)).copy()
    features = features.drop(columns=["patient_id"], errors="ignore")
    if "sex" in features:
        features["sex_male"] = (features["sex"] == "M").astype(int)
        features = features.drop(columns=["sex"])
    return features.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def assess(events: Iterable[Event], model_path: str = MODEL_PATH
           ) -> Dict[str, Any]:
    """Estimate next-visit progression from the patient's current twin history."""
    rows = _history_rows(events)
    if not rows:
        return _result("not_ready", "low", "no EHR visits are available")
    confidence = "low"
    history_note = None
    if len(rows) < MIN_HISTORY_VISITS:
        history_note = (
            f"only {len(rows)} prior visit(s) available; at least "
            f"{MIN_HISTORY_VISITS} were used by the training contract")
        return _result("not_ready", confidence, "insufficient recorded visits",
                       visits_used=len(rows), history_caveat=history_note)
    if len({row["visit_date"].date() for row in rows[-MIN_HISTORY_VISITS:]}) < MIN_HISTORY_VISITS:
        return _result("not_ready", confidence, "repeat readings on the same day",
                       visits_used=len(rows))
    rows = rows[-MIN_HISTORY_VISITS:]
    if not os.path.exists(model_path):
        return _result("not_ready", confidence,
                       "trajectory model artifact is unavailable",
                       visits_used=len(rows), history_caveat=history_note)
    try:
        import joblib
        model = joblib.load(model_path)
    except (OSError, ValueError, ImportError) as exc:
        return _result("not_ready", confidence,
                       f"trajectory model could not be loaded: {exc}",
                       visits_used=len(rows), history_caveat=history_note)
    features = _model_features(rows)
    expected = getattr(model, "feature_names_in_", None)
    if expected is not None:
        features = features.reindex(columns=list(expected), fill_value=0.0)
    try:
        probability = float(model.predict_proba(features)[0, 1])
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        return _result("not_ready", confidence,
                       f"trajectory model input is incompatible: {exc}",
                       visits_used=len(rows), history_caveat=history_note)
    return _result(
        "ready", confidence,
        "prediction uses only events through the current analysis timestamp",
        visits_used=len(rows), progression_probability=probability,
        history_caveat=history_note,
    )


__all__ = ["MODEL_PATH", "MIN_HISTORY_VISITS", "assess"]
