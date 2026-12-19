"""Verify that SLM explanation prose does not invent numeric claims."""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Tuple

_NUMBER_RE = re.compile(
    r"(?<![\w])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w])")
_ORDINAL_RE = re.compile(r"\b(?:8th|9th|10th)\b", re.IGNORECASE)


def _numbers(value: Any, out: List[float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return
        if number == number and abs(number) != float("inf"):
            out.append(number)
        return
    if isinstance(value, dict):
        for item in value.values():
            _numbers(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _numbers(item, out)


_FACT_TEXT_NUMBER_RE = re.compile(
    r"(?<![\w])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?=(?:h|hr|hrs|m2|yr)?(?![\w]))"
)


def fact_numbers_from_text(text: str) -> List[float]:
    """Extract numeric tokens already present in deterministic reference text."""
    out: List[float] = []
    for match in _FACT_TEXT_NUMBER_RE.finditer(str(text or "")):
        try:
            number = float(match.group(0))
        except ValueError:
            continue
        if number == number and abs(number) != float("inf"):
            out.append(number)
    return out


def fact_numbers(fact_sheet: Any) -> List[float]:
    """Flatten numeric leaves from a JSON-like fact sheet."""
    out: List[float] = []
    _numbers(fact_sheet, out)
    return out


def _matches(value: float, allowed: Iterable[float]) -> bool:
    for candidate in allowed:
        tolerance = max(0.11, abs(candidate) * 0.001)
        if abs(value - candidate) <= tolerance:
            return True
    return False


def verify_numeric_claims(text: str, fact_sheet: Any) -> Tuple[bool, List[str]]:
    """Return ``(ok, violations)`` for numeric claims in ``text``.

    The fact sheet is the only source of truth for numbers. The verifier fails
    closed: an unexplained numeric token causes the caller to use the
    deterministic explanation instead of model prose.
    """
    if not isinstance(text, str) or not text.strip():
        return False, ["empty explanation"]
    allowed = fact_numbers(fact_sheet)
    violations: List[str] = []
    for match in _NUMBER_RE.finditer(text):
        token = match.group(0)
        try:
            value = float(token)
        except ValueError:  # pragma: no cover - regex guarantees parse
            continue
        if _matches(value, allowed):
            continue
        if _ORDINAL_RE.search(text[max(0, match.start() - 4):match.end() + 4]):
            continue
        violations.append(token)
    return not violations, violations
