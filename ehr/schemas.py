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
    source: str # Where is source gotten from
    static: Dict[str, Any] = field(default_factory=dict)
    fields: Dict[str, FieldCandidate] = field(default_factory=dict)
    ehr_derived: Dict[str, Any] = field(default_factory=dict)
    quality: Optional[EhrQuality] = None
    # A safe default only: the pipeline's assess_status() is authoritative.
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

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EhrRecord":
        """Validate a compiled record supplied by a client.

        Closes the raw-record bypass: a client cannot hand the prior builder
        an arbitrary dict with `status: "validated"`. The status is always
        recomputed from the supplied evidence, and a mismatched schema or
        missing identity fields is rejected outright.
        """
        if not isinstance(data, dict):
            raise ValueError("EHR record must be a JSON object")
        required = ("patient_id", "record_id", "measurement_timestamp", "static")
        absent = [k for k in required if data.get(k) in (None, "")]
        if absent:
            raise ValueError(
                f"EHR record missing required fields: {', '.join(absent)}")
        version = data.get("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported EHR schema_version {version!r}; "
                f"expected {SCHEMA_VERSION!r}")
        static = data.get("static")
        if not isinstance(static, dict):
            raise ValueError("EHR record 'static' must be an object")
        ehr_derived = data.get("ehr_derived") or {}
        if not isinstance(ehr_derived, dict):
            raise ValueError("EHR record 'ehr_derived' must be an object")
        raw_quality = data.get("quality") or {}
        if not isinstance(raw_quality, dict):
            raise ValueError("EHR record 'quality' must be an object")
        conflicts = list(raw_quality.get("field_conflicts") or [])
        missing_fields = list(raw_quality.get("missing_fields") or [])
        try:
            quality_value = float(raw_quality.get("record_quality") or 0.0)
            timestamp = float(data["measurement_timestamp"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid numeric field in EHR record: {exc}") from exc
        ocr_mode = str(raw_quality.get("ocr_mode") or "dual_engine")

        from ehr.quality import assess_status
        recomputed = assess_status(static, conflicts, missing_fields,
                                   quality_value, ocr_mode=ocr_mode)
        provenance = dict(data.get("provenance") or {})
        claimed = data.get("status")
        if claimed is not None and claimed not in VALID_STATUSES:
            raise ValueError(f"invalid EHR record status {claimed!r}")
        if claimed is not None and claimed != recomputed:
            provenance["status_recomputed_on_intake"] = {
                "claimed": claimed, "recomputed": recomputed}

        return cls(
            patient_id=str(data["patient_id"]),
            record_id=str(data["record_id"]),
            measurement_timestamp=timestamp,
            source=str(data.get("source") or "client_supplied"),
            static=dict(static),
            ehr_derived=dict(ehr_derived),
            quality=EhrQuality(
                record_quality=quality_value,
                field_conflicts=conflicts,
                low_confidence_fields=list(
                    raw_quality.get("low_confidence_fields") or []),
                missing_fields=missing_fields,
                assumptions=list(raw_quality.get("assumptions") or []),
                ocr_mode=ocr_mode,
            ),
            status=recomputed,
            schema_version=SCHEMA_VERSION,
            provenance=provenance,
        )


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
    inputs_used: List[str] = field(default_factory=list) # where will it's values be gotten from
    assumptions: List[str] = field(default_factory=list) # same comment as above 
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
