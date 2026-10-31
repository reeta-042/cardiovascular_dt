"""Field-level clinical validation for OCR-extracted EHR values.

Two independent things live here and must not be confused:

  * plausibility ranges (is this number even possible for a human?), and
  * two-engine agreement tolerances (do the engines disagree enough that a
    human must look?).

An out-of-range value invalidates the field. A within-range but
engine-disagreeing value is a conflict, which downgrades the record to
needs_review rather than being averaged away.
"""

from __future__ import annotations

from typing import Optional, Tuple

VALID_RANGES = {
    "sbp": (60.0, 260.0),
    "dbp": (30.0, 180.0),
    "heart_rate": (30.0, 220.0),
    "age": (0.0, 120.0),
    "height_cm": (30.0, 250.0),
    "weight_kg": (2.0, 300.0),
    "creatinine": (0.1, 15.0),
    "total_chol": (50.0, 500.0),
    "hdl": (10.0, 150.0),
    "ldl": (10.0, 400.0),
    "triglycerides": (20.0, 2000.0),
    "glucose": (30.0, 600.0),
    "hba1c": (3.0, 20.0),
    "sodium": (110.0, 170.0),
    "potassium": (2.0, 8.0),
    "crp": (0.0, 500.0),
    "spo2": (50.0, 100.0),
}

# Absolute tolerances (units are implicit in the field).
ABSOLUTE_TOLERANCES = {
    "age": 0.0,
    "sbp": 2.0,
    "dbp": 2.0,
    "heart_rate": 2.0,
    "creatinine": 0.1,
    "hba1c": 0.2,
    "height_cm": None,   # None -> relative
    "weight_kg": None,
    "sodium": 2.0,
    "potassium": 2.0,
    "spo2": 1.0,
    "total_chol": None,
    "hdl": None,
    "ldl": None,
    "triglycerides": None,
    "glucose": None,
    "crp": None,
}

# Relative tolerances, used when ABSOLUTE_TOLERANCES is None.
RELATIVE_TOLERANCES = {
    "height_cm": 0.01,
    "weight_kg": 0.01,
    "total_chol": 0.05,
    "hdl": 0.05,
    "ldl": 0.05,
    "triglycerides": 0.05,
    "glucose": 0.05,
    "crp": 0.05,
}

# A conflict on any of these blocks an automatic "validated" status.
CRITICAL_FIELDS = ("sbp", "dbp", "heart_rate", "creatinine", "age")

# Fields needed to build a *usable* hypertension prior.
REQUIRED_FOR_PRIOR = ("sbp", "dbp", "heart_rate", "age", "sex")


def validate_value(field_name: str, value: float) -> Tuple[bool, Optional[str]]:
    """Return (is_valid, reason_if_not)."""
    if not isinstance(value, (int, float)) or value != value:  # NaN check
        return False, f"{field_name}: non-numeric value"
    if field_name not in VALID_RANGES:
        return True, None
    lo, hi = VALID_RANGES[field_name]
    if value < lo or value > hi:
        return False, f"{field_name}={value} outside plausible range [{lo}, {hi}]"
    return True, None


def tolerance(field_name: str, reference: float) -> float:
    """Agreement tolerance for a field, anchored to the first engine's value."""
    abs_tol = ABSOLUTE_TOLERANCES.get(field_name)
    if abs_tol is not None:
        return abs_tol
    rel = RELATIVE_TOLERANCES.get(field_name, 0.02)
    return max(rel * abs(reference), 0.5)


def engines_agree(field_name: str, a: float, b: float) -> bool:
    return abs(a - b) <= tolerance(field_name, a)


def is_critical(field_name: str) -> bool:
    return field_name in CRITICAL_FIELDS
