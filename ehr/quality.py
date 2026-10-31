"""Record quality scoring and the review-status contract.

Replaces the non-existent `PatientRecord.needs_review()` the revised
pipeline called. Status is computed once, explicitly, from evidence:

    rejected       -- no usable blood pressure (nothing to build a prior on)
    needs_review   -- critical conflict, missing required field, or low quality
    validated      -- enough agreeing, plausible, in-range data
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ehr.schemas import (
    STATUS_NEEDS_REVIEW,
    STATUS_REJECTED,
    STATUS_VALIDATED,
)
from ehr.validation import REQUIRED_FOR_PRIOR

VALIDATED_QUALITY_FLOOR = 0.60


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def record_quality(ocr_confidence: float,
                   conflicts: List[Dict[str, Any]],
                   missing_fields: List[str],
                   low_confidence_fields: List[str]) -> float:
    q = _clamp(ocr_confidence)
    q -= 0.25 * sum(1 for c in conflicts if c.get("critical"))
    q -= 0.10 * sum(1 for c in conflicts if not c.get("critical"))
    q -= 0.05 * len(missing_fields)
    q -= 0.03 * len(low_confidence_fields)
    return round(_clamp(q), 4)


def missing_required(static: Dict[str, Any],
                     required: Tuple[str, ...] = REQUIRED_FOR_PRIOR) -> List[str]:
    return [f for f in required if f not in static or static[f] in (None, "")]


def assess_status(static: Dict[str, Any],
                  conflicts: List[Dict[str, Any]],
                  missing_fields: List[str],
                  quality: float,
                  ocr_mode: str = "dual_engine") -> str:
    if ocr_mode == "single_engine":
        # Cross-engine agreement could not be verified, so the record can
        # never be claimed as validated (build plan section 6).
        return STATUS_NEEDS_REVIEW

    critical_conflict = any(c.get("critical") for c in conflicts)
    if critical_conflict:
        # Conflicted (not absent) values must reach a human: keep the partial
        # record but never let it pass as validated (build plan section 6).
        return STATUS_NEEDS_REVIEW

    has_bp = ("sbp" in static and "dbp" in static) or \
        any(c["field"] in ("sbp", "dbp") for c in conflicts)
    if not has_bp:
        return STATUS_REJECTED

    if missing_fields or quality < VALIDATED_QUALITY_FLOOR:
        return STATUS_NEEDS_REVIEW
    return STATUS_VALIDATED
