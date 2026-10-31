"""Typed, versioned data contracts for the EHR intake path.

These dataclasses are the single definition of what an OCR result, an EHR
record, and an EHR prior look like. Every layer (OCR adapters,
reconciliation, validation, quality, prior builder, API) talks in these
types so contracts cannot drift.

No final CardioTwin prediction belongs on an EHR record. A record only
reports provenance, quality, and review status.

Validation status vocabulary (Gate 10):
    deterministic          -- pure arithmetic on measured values
    research_only          -- model/prototype output, not clinically validated
    not_clinically_validated
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

SCHEMA_VERSION = "ehr-record-v1"
PRIOR_VERSION = "ehr-prior-v1"

# Review contract -- the only legal record statuses.
STATUS_VALIDATED = "validated"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_REJECTED = "rejected"
VALID_STATUSES = (STATUS_VALIDATED, STATUS_NEEDS_REVIEW, STATUS_REJECTED)

THETA_NAMES = ("R", "C", "HR", "SV")


@dataclass
class FieldCandidate:
    """One field value as seen by one engine, before/after validation."""

    value: Any
    unit: Optional[str]
    raw_text: str
    confidence: float
    source_engine: str
    valid: bool = True
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "unit": self.unit,
            "raw_text": self.raw_text,
            "confidence": float(self.confidence),
            "source_engine": self.source_engine,
            "valid": bool(self.valid),
            "reason": self.reason,
        }


@dataclass
class OcrResult:
    """Engine-normalized OCR output."""

    engine: str
    text: str
    confidence: float
    fields: Dict[str, FieldCandidate] = field(default_factory=dict)
    page_count: int = 1
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "text": self.text,
            "confidence": float(self.confidence),
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "page_count": self.page_count,
            "error": self.error,
        }


@dataclass
class EhrQuality:
    record_quality: float
    field_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    low_confidence_fields: List[str] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    ocr_mode: str = "dual_engine"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_quality": float(self.record_quality),
            "field_conflicts": list(self.field_conflicts),
            "low_confidence_fields": list(self.low_confidence_fields),
            "missing_fields": list(self.missing_fields),
            "assumptions": list(self.assumptions),
            "ocr_mode": self.ocr_mode,
        }


@dataclass
class EhrRecord:
    patient_id: str
    record_id: str
    measurement_timestamp: float
    source: str
    static: Dict[str, Any] = field(default_factory=dict)
    fields: Dict[str, FieldCandidate] = field(default_factory=dict)
    ehr_derived: Dict[str, Any] = field(default_factory=dict)
    quality: Optional[EhrQuality] = None
    status: str = STATUS_NEEDS_REVIEW
    schema_version: str = SCHEMA_VERSION
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "record_id": self.record_id,
            "measurement_timestamp": float(self.measurement_timestamp),
            "source": self.source,
            "static": dict(self.static),
            "ehr_derived": dict(self.ehr_derived),
            "quality": self.quality.to_dict() if self.quality else None,
            "status": self.status,
            "schema_version": self.schema_version,
            "provenance": dict(self.provenance),
        }


@dataclass
class EhrPrior:
    """theta = [R, C, HR, SV] prior distribution from the EHR path."""

    mean: np.ndarray
    covariance: np.ndarray
    quality: float
    source: str = "ehr"
    version: str = PRIOR_VERSION
    timestamp: float = 0.0
    record_id: Optional[str] = None
    inputs_used: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    validation_status: str = "research_only"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "theta_names": list(THETA_NAMES),
            "record_id": self.record_id,
            "mean": [float(x) for x in np.asarray(self.mean).ravel()],
            "covariance": [
                [float(x) for x in row]
                for row in np.asarray(self.covariance)
            ],
            "quality": float(self.quality),
            "source": self.source,
            "version": self.version,
            "timestamp": float(self.timestamp),
            "inputs_used": list(self.inputs_used),
            "assumptions": list(self.assumptions),
            "validation_status": self.validation_status,
        }
