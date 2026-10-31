"""EHR intake orchestration.

Compiles one visit into a versioned EhrRecord: OCR (dual engine, single
engine, or none for structured uploads) -> extraction -> reconciliation ->
validation -> rule-derived values -> quality -> review status.

This endpoint/stage NEVER produces a CardioTwin prediction; it stops at the
compiled record. Downstream stages: ehr.prior_builder, then fusion.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from ehr.derived import compute_rule_derived_parameters
from ehr.extraction import extract_candidates
from ehr.ocr.reconciliation import (
    ReconcileResult,
    reconcile_candidates,
    single_engine_result,
)
from ehr.ocr.easyocr_engine import EasyOcrEngine
from ehr.ocr.tesseract_engine import TesseractEngine
from ehr.quality import assess_status, missing_required, record_quality
from ehr.schemas import (
    FieldCandidate,
    OcrResult,
    SCHEMA_VERSION,
    EhrQuality,
    EhrRecord,
    STATUS_REJECTED,
)
from ehr.validation import validate_value

ENGINE_NAMES = ("tesseract", "easyocr")


def _candidate_from_value(name: str, value: Any, engine: str,
                          confidence: float) -> Optional[FieldCandidate]:
    if isinstance(value, str) and value.strip().upper() in ("M", "F", "MALE", "FEMALE"):
        sex = "F" if value.strip().upper().startswith("F") else "M"
        return FieldCandidate(value=sex, unit=None, raw_text=str(value),
                              confidence=confidence, source_engine=engine,
                              valid=True, reason=None)
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    ok, reason = validate_value(name, num)
    return FieldCandidate(value=num, unit=None, raw_text=str(value),
                          confidence=confidence, source_engine=engine,
                          valid=ok, reason=reason)


def _structured_candidates(static: Dict[str, Any],
                           engine: str = "manual") -> Dict[str, FieldCandidate]:
    out: Dict[str, FieldCandidate] = {}
    for name, value in (static or {}).items():
        cand = _candidate_from_value(name, value, engine, 1.0)
        if cand is not None:
            out[name] = cand
    return out


def _ocr_pair(tesseract: Optional[OcrResult],
              easyocr: Optional[OcrResult],
              ocr_mode: str) -> ReconcileResult:
    t_fields = tesseract.fields if (tesseract and tesseract.ok) else {}
    e_fields = easyocr.fields if (easyocr and easyocr.ok) else {}
    if t_fields and e_fields:
        return reconcile_candidates(t_fields, e_fields)
    if (t_fields or e_fields) and ocr_mode == "dual_engine":
        # one engine returned nothing usable on a document we asked both to read
        engine = "tesseract" if t_fields else "easyocr"
        note = ("only one OCR engine produced usable output; no cross-engine "
                "agreement could be verified for this record")
        return single_engine_result(t_fields or e_fields, engine, note)
    if t_fields or e_fields:
        return single_engine_result(t_fields or e_fields,
                                    "tesseract" if t_fields else "easyocr")
    raise ValueError("no OCR engine produced extractable text")


def _ocr_pair_from_texts(tesseract_text: Optional[str],
                         tesseract_conf: Optional[float],
                         easyocr_text: Optional[str],
                         easyocr_conf: Optional[float]) -> ReconcileResult:
    t_fields = (extract_candidates(tesseract_text, "tesseract",
                                   float(tesseract_conf or 0.0))
                if tesseract_text else {})
    e_fields = (extract_candidates(easyocr_text, "easyocr",
                                   float(easyocr_conf or 0.0))
                if easyocr_text else {})
    if t_fields and e_fields:
        return reconcile_candidates(t_fields, e_fields)
    if t_fields or e_fields:
        engine = "tesseract" if t_fields else "easyocr"
        return single_engine_result(
            t_fields or e_fields, engine,
            "single-engine intake: no cross-engine agreement verified")
    raise ValueError("no OCR text provided")


def compile_ehr_record(
    *,
    patient_id: str,
    record_id: Optional[str] = None,
    measurement_timestamp: Optional[float] = None,
    document: Optional[bytes] = None,
    tesseract_text: Optional[str] = None,
    tesseract_conf: Optional[float] = None,
    easyocr_text: Optional[str] = None,
    easyocr_conf: Optional[float] = None,
    structured_static: Optional[Dict[str, Any]] = None,
    context: Optional[Dict[str, Any]] = None,
    source: str = "ehr_endpoint",
) -> EhrRecord:
    """Compile one visit from OCR text(s), an uploaded document, or a
    structured JSON upload (testing/manual path).

    Exactly one input mode must be supplied. `context` carries record-level
    facts not extracted from the document itself: sex, race, smoker,
    diabetes, bp_treated.
    """
    modes = sum(bool(m) for m in (document, (tesseract_text or easyocr_text),
                                  structured_static is not None))
    if modes != 1:
        raise ValueError(
            "supply exactly one of: document, ocr text(s), structured_static")

    context = dict(context or {})
    engines_meta: Dict[str, Any] = {}
    ocr_mode = "structured"

    if document is not None:
        tess_engine, easy_engine = TesseractEngine(), EasyOcrEngine()
        tesseract = (tess_engine.extract(document) if tess_engine.available()
                     else OcrResult(engine="tesseract", text="", confidence=0.0,
                                    error="tesseract binary unavailable"))
        easyocr = (easy_engine.extract(document) if easy_engine.available()
                   else OcrResult(engine="easyocr", text="", confidence=0.0,
                                  error="easyocr unavailable"))
        engines_meta = {
            "tesseract": {"available": tess_engine.available(),
                          "confidence": tesseract.confidence,
                          "error": tesseract.error},
            "easyocr": {"available": easy_engine.available(),
                        "confidence": easyocr.confidence,
                        "error": easyocr.error},
        }
        usable = [e for e in (tesseract, easyocr) if e.ok]
        ocr_mode = ("dual_engine" if len(usable) == 2 else
                    ("single_engine" if len(usable) == 1 else "none"))
        reconciled = _ocr_pair(tesseract, easyocr, ocr_mode)
        for res in (tesseract, easyocr):
            if not res.ok and res.error:
                reconciled.invalid.append({"field": "*", "engine": res.engine,
                                           "reason": res.error, "value": None})
    elif structured_static is not None:
        reconciled = ReconcileResult(
            static=_structured_candidates(structured_static),
            ocr_mode="structured")
        engines_meta = {"structured": True}
    else:
        ocr_mode = ("dual_engine" if (tesseract_text and easyocr_text)
                    else "single_engine")
        reconciled = _ocr_pair_from_texts(tesseract_text, tesseract_conf,
                                          easyocr_text, easyocr_conf)

    static = {name: cand.value for name, cand in reconciled.static.items()}

    # Quality inputs
    ocr_conf = 1.0
    if ocr_mode == "dual_engine":
        ocr_conf = _mean_engine_conf(reconciled)
    elif ocr_mode == "single_engine":
        vals = [c.confidence for c in reconciled.static.values()]
        ocr_conf = sum(vals) / len(vals) if vals else 0.0
    if ocr_mode == "structured":
        ocr_conf = 1.0

    # Carry invalid candidates into the record for traceability
    invalid_fields: Dict[str, FieldCandidate] = {}
    for bad in reconciled.invalid:
        if bad.get("field") in ("*", None) or bad.get("value") is None:
            continue
        invalid_fields[f"{bad['field']}_FLAGGED"] = FieldCandidate(
            value=bad.get("value"), unit=None, raw_text=str(bad.get("value")),
            confidence=0.0, source_engine=bad.get("engine") or "unknown",
            valid=False, reason=bad.get("reason"))

    missing = missing_required(static)
    low_conf = sorted(
        name for name, cand in reconciled.static.items()
        if cand.confidence is not None and cand.confidence < 0.70
    )
    quality_val = record_quality(ocr_conf, reconciled.conflicts, missing, low_conf)
    status = assess_status(static, reconciled.conflicts, missing, quality_val,
                           ocr_mode=ocr_mode)

    ehr_derived, skipped = ({}, {})
    if status != STATUS_REJECTED:
        ehr_derived, skipped = compute_rule_derived_parameters(
            static,
            sex=context.get("sex") or static.get("sex") or "",
            race=context.get("race", "white"),
            smoker=bool(context.get("smoker", False)),
            diabetes=bool(context.get("diabetes", False)),
            bp_treated=bool(context.get("bp_treated", False)),
        )

    assumptions: List[str] = []
    if ocr_mode == "single_engine":
        assumptions.append(
            "single OCR engine: cross-engine agreement could not be verified")
    if ocr_mode == "structured":
        assumptions.append("structured upload: values taken as provided")

    quality = EhrQuality(
        record_quality=quality_val,
        field_conflicts=reconciled.conflicts,
        low_confidence_fields=low_conf,
        missing_fields=missing,
        assumptions=assumptions,
        ocr_mode=ocr_mode,
    )

    now = time.time()
    return EhrRecord(
        patient_id=patient_id,
        record_id=record_id or f"ehr-{uuid.uuid4().hex[:12]}",
        measurement_timestamp=float(measurement_timestamp or now),
        source=source,
        static=static,
        fields={**reconciled.static, **invalid_fields},
        ehr_derived=ehr_derived,
        quality=quality,
        status=status,
        schema_version=SCHEMA_VERSION,
        provenance={
            "engines": engines_meta,
            "rule_derived_skipped": skipped,
            "invalid_fields": {k: v.to_dict() for k, v in invalid_fields.items()},
            "ocr_mode": ocr_mode,
        },
    )


def _mean_engine_conf(reconciled: ReconcileResult) -> float:
    """Dual-engine mean of each engine's own mean confidence."""
    per_engine: Dict[str, List[float]] = {}
    for cand in reconciled.static.values():
        engine = "reconciled" if cand.source_engine == "reconciled" else cand.source_engine
        per_engine.setdefault(engine, []).append(float(cand.confidence))
    confs = [sum(v) / len(v) for v in per_engine.values() if v]
    return sum(confs) / len(confs) if confs else 0.0
