"""Regex field extraction from OCR text.

Bridges raw OCR text (Tesseract or EasyOCR) to typed field candidates. This
is deliberately a small, auditable, unit-aware regex layer over a known
field set, not a general NLP solution. Reconciliation between engines lives
in ehr/ocr/reconciliation.py; plausibility ranges and agreement tolerances
live in ehr/validation.py.

Backward-compatible helpers (PatientRecord, ExtractedField,
reconcile_dual_ocr) are retained for the derived/ML steps that consume a
flat dict.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Optional

from ehr.schemas import FieldCandidate
from ehr.validation import VALID_RANGES, validate_value  # re-exported

# ---------------------------------------------------------------------
# Regex patterns for common fields in health records / lab reports.
# Each pattern captures the numeric value; units are validated separately.
# Extend this dict as you encounter more report templates.
# ---------------------------------------------------------------------
PATTERNS = {
    "bp": re.compile(r"(?:BP|Blood\s*Pressure)\s*[:\-]?\s*(\d{2,3})\s*/\s*(\d{2,3})", re.IGNORECASE),
    "heart_rate": re.compile(r"(?:HR|Heart\s*Rate|Pulse)\s*[:\-]?\s*(\d{2,3})\s*(?:bpm)?", re.IGNORECASE),
    "total_chol": re.compile(r"(?:Total\s*Chol(?:esterol)?)\s*[:\-]?\s*(\d{2,3}(?:\.\d+)?)", re.IGNORECASE),
    "hdl": re.compile(r"HDL(?:\s*Chol(?:esterol)?)?\s*[:\-]?\s*(\d{2,3}(?:\.\d+)?)", re.IGNORECASE),
    "ldl": re.compile(r"LDL(?:\s*Chol(?:esterol)?)?\s*[:\-]?\s*(\d{2,3}(?:\.\d+)?)", re.IGNORECASE),
    "triglycerides": re.compile(r"Triglyceride[s]?\s*[:\-]?\s*(\d{2,4}(?:\.\d+)?)", re.IGNORECASE),
    "glucose": re.compile(r"(?:Fasting\s*)?Glucose\s*[:\-]?\s*(\d{2,3}(?:\.\d+)?)", re.IGNORECASE),
    "hba1c": re.compile(r"HbA1c\s*[:\-]?\s*(\d{1,2}(?:\.\d+)?)\s*%?", re.IGNORECASE),
    "creatinine": re.compile(r"Creatinine\s*[:\-]?\s*(\d(?:\.\d+)?)", re.IGNORECASE),
    "sodium": re.compile(r"Sodium\s*[:\-]?\s*(\d{3}(?:\.\d+)?)", re.IGNORECASE),
    "potassium": re.compile(r"Potassium\s*[:\-]?\s*(\d(?:\.\d+)?)", re.IGNORECASE),
    "crp": re.compile(r"CRP\s*[:\-]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    "weight_kg": re.compile(r"Weight\s*[:\-]?\s*(\d{2,3}(?:\.\d+)?)\s*kg", re.IGNORECASE),
    "height_cm": re.compile(r"Height\s*[:\-]?\s*(\d{2,3}(?:\.\d+)?)\s*cm", re.IGNORECASE),
    "age": re.compile(r"Age\s*[:\-]?\s*(\d{1,3})", re.IGNORECASE),
    "spo2": re.compile(r"(?:SpO2|Oxygen\s*Sat(?:uration)?)\s*[:\-]?\s*(\d{2,3})\s*%?", re.IGNORECASE),
}

SEX_PATTERN = re.compile(r"(?:Sex|Gender)\s*[:\-]?\s*(Male|Female|M|F)\b", re.IGNORECASE)

FIELD_UNITS = {
    "sbp": "mmHg",
    "dbp": "mmHg",
    "heart_rate": "bpm",
    "hba1c": "%",
    "creatinine": "mg/dL",
    "weight_kg": "kg",
    "height_cm": "cm",
    "age": "years",
    "spo2": "%",
}


def _numeric_candidate(name: str, value: float, raw: str, engine: str,
                       confidence: float) -> FieldCandidate:
    ok, reason = validate_value(name, value)
    return FieldCandidate(value=value, unit=FIELD_UNITS.get(name), raw_text=raw,
                          confidence=confidence, source_engine=engine,
                          valid=ok, reason=reason)


def extract_candidates(text: str, source_engine: str = "unknown",
                       confidence: float = 1.0) -> Dict[str, FieldCandidate]:
    """All field candidates from one engine's text, validity tagged."""
    out: Dict[str, FieldCandidate] = {}
    if not text:
        return out

    for field_name, pattern in PATTERNS.items():
        match = pattern.search(text)
        if not match:
            continue
        if field_name == "bp":
            sbp, dbp = float(match.group(1)), float(match.group(2))
            out["sbp"] = _numeric_candidate("sbp", sbp, match.group(0),
                                            source_engine, confidence)
            out["dbp"] = _numeric_candidate("dbp", dbp, match.group(0),
                                            source_engine, confidence)
        else:
            val = float(match.group(1))
            out[field_name] = _numeric_candidate(field_name, val, match.group(0),
                                                 source_engine, confidence)

    sex_match = SEX_PATTERN.search(text)
    if sex_match:
        raw = sex_match.group(1).upper()
        sex = "F" if raw in ("F", "FEMALE") else "M"
        out["sex"] = FieldCandidate(value=sex, unit=None, raw_text=sex_match.group(0),
                                    confidence=confidence, source_engine=source_engine,
                                    valid=True, reason=None)
    return out


# ---------------------------------------------------------------------
# Backward-compatible flat-dict path (derived.py / ml_derived.py)
# ---------------------------------------------------------------------
@dataclass
class ExtractedField:
    value: float | str
    unit: Optional[str]
    raw_text: str
    confidence: float
    source_engine: str


@dataclass
class PatientRecord:
    fields: Dict[str, ExtractedField] = field(default_factory=dict)

    def add(self, key: str, extracted: ExtractedField):
        self.fields[key] = extracted

    def to_flat_dict(self) -> dict:
        return {k: v.value for k, v in self.fields.items()}

    def low_confidence_fields(self, threshold: float = 0.6) -> list:
        return [k for k, v in self.fields.items() if v.confidence < threshold]


def extract_fields_from_text(text: str, source_engine: str = "unknown",
                             confidence: float = 1.0) -> PatientRecord:
    """Flat-dict view of extraction; invalid values kept as `<field>_FLAGGED`."""
    record = PatientRecord()
    for name, cand in extract_candidates(text, source_engine, confidence).items():
        if cand.valid:
            record.add(name, ExtractedField(cand.value, cand.unit, cand.raw_text,
                                            cand.confidence, source_engine))
        else:
            record.add(f"{name}_FLAGGED", ExtractedField(cand.value, cand.unit,
                                                         cand.raw_text,
                                                         cand.confidence,
                                                         source_engine))
    return record


def reconcile_dual_ocr(tesseract_text: str, tesseract_conf: float,
                       easyocr_text: str, easyocr_conf: float) -> PatientRecord:
    """Backward-compatible wrapper over ehr.ocr.reconciliation."""
    from ehr.ocr.reconciliation import reconcile_candidates
    result = reconcile_candidates(
        extract_candidates(tesseract_text, "tesseract", tesseract_conf),
        extract_candidates(easyocr_text, "easyocr", easyocr_conf),
    )
    record = PatientRecord()
    for name, cand in result.static.items():
        record.add(name, ExtractedField(cand.value, cand.unit, cand.raw_text,
                                        cand.confidence, cand.source_engine))
    return record


if __name__ == "__main__":
    sample = """
    Patient Report
    Age: 58
    Sex: Male
    BP: 148/94 mmHg
    Heart Rate: 82 bpm
    Total Cholesterol: 215
    Creatinine: 1.2
    Weight: 88 kg
    Height: 172 cm
    """
    record = extract_fields_from_text(sample, "demo", 0.9)
    print("Flat dict:", record.to_flat_dict())
