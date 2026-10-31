"""Two-engine reconciliation.

Contract:
  * compare fields by name;
  * apply field-specific numeric tolerances (ehr.validation);
  * select an agreed value only when justified;
  * preserve BOTH values on disagreement;
  * never average clinically important values;
  * mark unresolved conflicts for human review.

The output `static` dict only contains values the engines support. Fields
whose engines disagree appear in `conflicts`, not in `static`, so no
downstream layer can accidentally consume an unresolved value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from ehr.schemas import FieldCandidate
from ehr.validation import engines_agree, is_critical

OCR_MODE_DUAL = "dual_engine"


@dataclass
class ReconcileResult:
    static: Dict[str, FieldCandidate] = field(default_factory=dict)
    conflicts: List[Dict[str, Any]] = field(default_factory=list)
    invalid: List[Dict[str, Any]] = field(default_factory=list)
    engine_agreement: Dict[str, bool] = field(default_factory=dict)
    ocr_mode: str = OCR_MODE_DUAL

    @property
    def conflict_fields(self) -> List[str]:
        return [c["field"] for c in self.conflicts]

    @property
    def has_critical_conflict(self) -> bool:
        return any(c.get("critical") for c in self.conflicts)


def _resolved(candidate: FieldCandidate, value: Any, raw_text: str,
              confidence: float, engine: str) -> FieldCandidate:
    return FieldCandidate(value=value, unit=candidate.unit, raw_text=raw_text,
                          confidence=confidence, source_engine=engine,
                          valid=True, reason=None)


def reconcile_candidates(
    tesseract: Dict[str, FieldCandidate],
    easyocr: Dict[str, FieldCandidate],
) -> ReconcileResult:
    result = ReconcileResult()
    for name in sorted(set(tesseract) | set(easyocr)):
        t = tesseract.get(name)
        e = easyocr.get(name)
        t_ok = t is not None and t.valid
        e_ok = e is not None and e.valid

        if t is not None and not t_ok:
            result.invalid.append({"field": name, "engine": t.source_engine,
                                   "reason": t.reason, "value": t.value})
        if e is not None and not e_ok:
            result.invalid.append({"field": name, "engine": e.source_engine,
                                   "reason": e.reason, "value": e.value})

        if t_ok and not e_ok:
            result.static[name] = _resolved(t, t.value, t.raw_text, t.confidence,
                                            "tesseract")
            result.engine_agreement[name] = True
        elif e_ok and not t_ok:
            result.static[name] = _resolved(e, e.value, e.raw_text, e.confidence,
                                            "easyocr")
            result.engine_agreement[name] = True
        elif t_ok and e_ok:
            if _values_agree(name, t.value, e.value):
                best = t if t.confidence >= e.confidence else e
                result.static[name] = _resolved(
                    best, best.value,
                    f"{t.raw_text} | {e.raw_text}", max(t.confidence, e.confidence),
                    "reconciled")
                result.engine_agreement[name] = True
            else:
                result.engine_agreement[name] = False
                result.conflicts.append({
                    "field": name,
                    "critical": is_critical(name),
                    "tesseract": {"value": t.value, "confidence": t.confidence,
                                  "raw_text": t.raw_text},
                    "easyocr": {"value": e.value, "confidence": e.confidence,
                                "raw_text": e.raw_text},
                    "resolution": "unresolved_keep_both",
                })
        # neither valid: omitted entirely
    return result


def _values_agree(name: str, a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return engines_agree(name, float(a), float(b))
    return str(a).strip().upper() == str(b).strip().upper()


def single_engine_result(candidates: Dict[str, FieldCandidate],
                         engine: str, note: str = "") -> ReconcileResult:
    """When only one engine is available: no agreement claim is made.

    `note` is advisory only (surfaced as an assumption by the caller); it is
    deliberately NOT a field conflict, because nothing disagreed.
    """
    result = ReconcileResult(ocr_mode="single_engine")
    for name, cand in candidates.items():
        if cand.valid:
            result.static[name] = _resolved(cand, cand.value, cand.raw_text,
                                            cand.confidence, engine)
        else:
            result.invalid.append({"field": name, "engine": cand.source_engine,
                                   "reason": cand.reason, "value": cand.value})
    return result
