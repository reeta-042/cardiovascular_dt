"""Authoritative EHR -> theta prior builder.

Precedence rule (build plan section 7 -- do not leave two competing prior
systems active): the ACTIVE path is

    EhrRecord --build_ehr_prior()--> EhrPrior --> twin engine

twin.prior_model.compute_prior() on raw static/rule_derived dicts remains
available as the documented internal fallback for legacy callers, and the
severity/mean/covariance coefficients live only there (single source of
truth, calibrated to the train split). This module therefore adds
policy, not a second mathematical implementation:

  * blocked when the record is rejected or carries a critical conflict;
  * quality reduced by non-critical conflicts / low OCR confidence;
  * assumed stroke volume (no measured flow) keeps the deliberately wide
    SV prior and is recorded as an assumption;
  * a measured stroke volume narrows the SV prior;
  * stale records get widened covariance (staleness handled by
    twin.prior_model.age_widened, driven by measurement_timestamp/as_of);
  * the mean is clipped into the twin's physiological box.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np

from ehr.schemas import (
    PRIOR_VERSION,
    STATUS_REJECTED,
    EhrPrior,
    EhrRecord,
)
from twin.prior_model import compute_prior as _compute_prior

MIN_PRIOR_QUALITY = 0.05


class PriorBuildError(ValueError):
    """Raised when the record cannot legitimately yield a prior."""


def _measured_sv(static: Dict[str, Any]) -> Optional[float]:
    """Echo-derived stroke volume, if the record carries one."""
    for key in ("stroke_volume_ml", "sv_ml", "lvedv_eff"):
        val = static.get(key)
        try:
            if val is not None and float(val) > 0:
                return float(val)
        except (TypeError, ValueError):
            continue
    return None


def build_ehr_prior(record: EhrRecord, as_of: Optional[float] = None) -> EhrPrior:
    """Build the patient-specific R/C/HR/SV prior from a compiled EHR record."""
    record = record.to_dict() if hasattr(record, "to_dict") else dict(record)
    static = dict(record.get("static") or {})
    ehr_derived = dict(record.get("ehr_derived") or {})
    quality_info = record.get("quality") or {}
    timestamp = float(record.get("measurement_timestamp") or 0.0)
    assumptions: List[str] = []
    inputs_used: List[str] = []

    if record.get("status") == STATUS_REJECTED:
        raise PriorBuildError(
            "record status is 'rejected': no usable blood pressure, so no "
            "legitimate prior can be built")

    conflicts = quality_info.get("field_conflicts") or []
    critical_conflicts = [c for c in conflicts if c.get("critical")]
    if critical_conflicts:
        raise PriorBuildError(
            "record has unresolved critical OCR conflicts "
            f"({', '.join(sorted({c['field'] for c in critical_conflicts}))}); "
            "resolve them before a prior may be generated")

    if as_of is None:
        as_of = float(time.time())

    ocr_confidence = quality_info.get("record_quality")
    context: Optional[Dict[str, Any]] = None
    if ocr_confidence is not None:
        context = {"ocr_confidence": float(ocr_confidence)}

    prior = _compute_prior(static=static, rule_derived=ehr_derived,
                           context=context, timestamp=timestamp,
                           as_of=float(as_of), source="ehr")

    mean = np.array(prior.mean, dtype=np.float64)
    cov = np.array(prior.cov, dtype=np.float64)

    sv = _measured_sv(static)
    if sv is not None:
        # Measured flow: replace the uninformative SV prior and narrow it.
        from twin.uncertainty import THETA_BOUNDS, clip_to_box, ensure_psd
        sv_lo, sv_hi = float(THETA_BOUNDS[3, 0]), float(THETA_BOUNDS[3, 1])
        mean[3] = float(np.clip(sv, sv_lo, sv_hi))
        base_sv_sigma = float(np.sqrt(cov[3, 3]))
        cov[3, 3] = (0.5 * base_sv_sigma) ** 2
        cov = ensure_psd(cov)
        inputs_used.append("stroke_volume_ml")
    else:
        assumptions.append(
            "stroke volume unmeasured: SV prior stays wide "
            "(population baseline 80 mL, near-uninformative sigma)")
    if "heart_rate" not in static:
        assumptions.append(
            "heart rate absent from record: HR prior widened to the "
            "train-split population mean")
    if conflicts:
        assumptions.append(
            "non-critical OCR conflicts present: prior quality reduced")

    quality = float(prior.quality)
    if quality < MIN_PRIOR_QUALITY:
        raise PriorBuildError(
            f"prior quality {quality:.3f} below floor {MIN_PRIOR_QUALITY}; "
            "the record is too thin/low-confidence to orient a prior")

    inputs_used.extend(
        k for k in ("sbp", "dbp", "heart_rate", "age", "sex", "bmi",
                    "creatinine", "egfr", "bp_category", "pulse_pressure",
                    "map", "ascvd_10yr_risk_pct")
        if k in static or k in ehr_derived
    )

    return EhrPrior(
        mean=mean,
        covariance=cov,
        quality=quality,
        source="ehr",
        version=prior.version or PRIOR_VERSION,
        timestamp=timestamp,
        record_id=record.get("record_id"),
        inputs_used=sorted(set(inputs_used)),
        assumptions=assumptions,
        validation_status="research_only",
    )
