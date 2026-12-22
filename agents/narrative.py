"""Grounded clinical narrative synthesis.

The LLM receives ONLY de-identified physiological numbers and a strict clinical
system prompt — never patient names, IDs, dates of birth, phones, or clinic
identifiers. Every completion passes post-hoc verification for:
  1. JSON schema & key integrity
  2. Numeric grounding against the computed hemodynamic fact sheet
  3. Directional consistency (e.g. never saying systolic fell when it rose)
  4. Zero medication-prescribing or dose-change directives

Any violation fails closed so FallbackLLMClient tries the next provider
(e.g. Gemini 4 Hydrogen -> SubQ Savant 1.4 -> Groq) before falling back to
deterministic local text.
"""

from __future__ import annotations

import json
import logging
import re
import time
from functools import lru_cache
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlparse

from agents.agent_two import FallbackLLMClient, LLMUnavailable
from app.services.claim_verifier import verify_numeric_claims

log = logging.getLogger(__name__)

SCENARIO_SYSTEM = """You are a cardiovascular physiology communication assistant for CardioSynX.
You receive an anonymized JSON fact sheet from a 2-element Windkessel what-if simulation (no patient identity is included).
Return a JSON object with a single key "scenario" containing 3 to 4 concise, clear sentences that make sense of the simulated numbers:
1. State clearly whether this was a forward fixed-input sensitivity run (holding other parameters constant) or an inverse target fit (solving R and C to match a supplied blood pressure target).
2. Summarize the baseline-to-scenario shift in blood pressure (SBP/DBP), mean arterial pressure (MAP), pulse pressure (PP), and cardiac output (CO) using ONLY exact numbers or clean rounded forms from the provided JSON facts.
3. Explain the physiological mechanism in plain clinical terms (for example: higher heart rate shortens diastolic runoff and raises cardiac output while resistance R and compliance C remain fixed; or reaching a lower BP target required lower systemic resistance R and/or higher arterial compliance C, affecting pulse pressure).
4. Close with one brief reminder that this is a hypothetical model exploration only, cannot predict medication or treatment response, and clinical decisions require a validated upper-arm cuff.

Strict rules:
- Use ONLY numbers present in the JSON facts (never invent statistics, percentages, lab values, or medication dosages).
- Never flip the direction of pressure changes (check pressure_delta_mmhg and direction carefully).
- Never prescribe, recommend, start, stop, or adjust any medication or treatment.
- Do not include markdown, bullet lists, or extra JSON keys."""

SUMMARIES_SYSTEM = """You are a cardiovascular communication assistant for CardioSynX in primary care.
You receive an anonymized JSON fact sheet containing a patient's estimated hemodynamic state and any recorded clinic/home cuff readings (no patient identity is included).
Return a JSON object with exactly two keys: "patient" and "clinician".
- "patient": 3 to 4 warm, plain-language sentences (around an 8th-grade reading level) explaining what the estimated blood pressure and heart rate mean, comparing gently with any recorded cuff reading if present, explaining pulse pressure or heart rate simply, and reminding the patient to confirm blood pressure with a validated clinic cuff and discuss results with their health worker.
- "clinician": 3 to 4 concise clinical triage sentences interpreting the estimated SBP/DBP, MAP, pulse pressure (PP), heart rate, cardiac output (CO), and directional Windkessel model parameters (explicitly noting that R, C, and SV are unvalidated model intermediates rather than invasive vascular measurements), contrasting with any recorded cuff reading and care review status.

Strict rules:
- Use ONLY numbers present in the JSON facts (never invent measurements, percentages, risk scores, or dosages).
- Never diagnose a disease or prescribe, start, stop, or change any medication.
- Do not include markdown, bullet lists, or extra JSON keys."""

SPECIALIST_SYSTEM = """You are a cardiovascular specialist reporting assistant for CardioSynX.
You receive an anonymized JSON fact sheet summarizing a patient's filtered longitudinal hemodynamic state (no patient identity is included).
Return a JSON object with a single key "specialist" containing 3 to 4 concise, cardiology-grade opening sentences synthesizing filtered SBP/DBP, MAP, pulse pressure (PP), heart rate, stroke volume (SV), cardiac output (CO), directional vascular intermediates (R and C, explicitly noted as unvalidated model estimates rather than invasive measurements), and pulse arrival delay or recorded cuff comparison when provided.

Strict rules:
- Use ONLY numbers present in the JSON facts (never invent scores, CKD stages, nocturnal dipping conclusions, or dosages).
- Never prescribe or recommend medication changes; note that clinical confirmation requires a validated cuff.
- Do not include markdown, bullet lists, or extra JSON keys."""

# Safe structural numbers that are model descriptors, not clinical measurements.
_BENIGN_STRUCTURAL_RE = re.compile(
    r"\b(?:two|2)[- ]element\b|\b8th[- ]grade\b",
    re.IGNORECASE,
)

# Block actionable medication/prescription directives while allowing safety
# disclaimers such as "never change medication" or "do not change your medicine".
_UNSAFE_ADVICE_RE = re.compile(
    r"(?<!never\s)(?<!not\s)(?<!don't\s)(?<!do not\s)(?<!cannot\s)"
    r"\b(?:start taking|stop taking|discontinue your|increase your dose|"
    r"decrease your dose|lower your dose|adjust your dose|change your medicine|"
    r"change your medication|prescribe|i recommend taking|you should take)\b",
    re.IGNORECASE,
)

_UP_WORDS = re.compile(
    r"\b(?:rose|rises|rising|increased|increases|increasing|higher|elevated|climbed|went up)\b",
    re.IGNORECASE,
)
_DOWN_WORDS = re.compile(
    r"\b(?:fell|falls|falling|dropped|drops|dropping|decreased|decreases|decreasing|"
    r"lowered|reduced|lower than baseline|went down)\b",
    re.IGNORECASE,
)


def _strip_fences(raw: str) -> str:
    cleaned = str(raw or "").strip()
    fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return fence.group(1).strip() if fence else cleaned


def _provider_label(client) -> str:
    source = str(getattr(client, "provider_name", "llm_api") or "llm_api")
    endpoint = str(getattr(client, "endpoint", "") or "")
    host = (urlparse(endpoint).hostname or "").lower()
    if source == "llm_api":
        if host == "api.groq.com":
            return "groq"
        if host.endswith("subq.ai"):
            return "subq"
    return source


def _expand_allowed_numbers(facts: Any, extra: Optional[Iterable[float]] = None) -> list:
    """Include exact facts plus rounded 1-decimal, integer, and absolute values."""
    allowed: list[float] = []

    def walk(val: Any) -> None:
        if isinstance(val, bool) or val is None:
            return
        if isinstance(val, (int, float)):
            f = float(val)
            if f == f and abs(f) != float("inf"):
                allowed.extend([f, abs(f), round(f, 1), abs(round(f, 1)),
                                float(round(f)), float(abs(round(f)))])
        elif isinstance(val, str):
            for match in re.finditer(r"(?<![\w])[-+]?\d+(?:\.\d+)?(?![\w])", val):
                try:
                    f = float(match.group(0))
                    allowed.extend([f, abs(f), float(round(f))])
                except ValueError:
                    pass
        elif isinstance(val, dict):
            for item in val.values():
                walk(item)
        elif isinstance(val, (list, tuple)):
            for item in val:
                walk(item)

    walk(facts)
    if extra:
        for num in extra:
            walk(num)
    return allowed


def _check_direction(text: str, direction_guards: Mapping[str, float]) -> None:
    """Reject text that states the opposite direction for SBP or DBP shifts."""
    clauses = re.split(r"[.;\n]+|\bwhile\b|\bwhereas\b|\bbut\b", text, flags=re.IGNORECASE)
    targets = (
        ("SBP", re.compile(r"\b(?:systolic(?:\s+blood)?(?:\s+pressure)?|sbp)\b", re.IGNORECASE)),
        ("DBP", re.compile(r"\b(?:diastolic(?:\s+blood)?(?:\s+pressure)?|dbp)\b", re.IGNORECASE)),
    )
    for key, label_re in targets:
        if key not in direction_guards:
            continue
        delta = float(direction_guards[key])
        if abs(delta) <= 0.5:
            continue
        for clause in clauses:
            if not label_re.search(clause):
                continue
            # Skip clauses that only discuss both pressures together with mixed signs
            # or clauses primarily explaining resistance R / compliance C / HR changes.
            if re.search(r"\b(?:resistance|compliance|runoff|heart rate|stroke volume)\b", clause, re.IGNORECASE):
                # Only evaluate the substring starting at the SBP/DBP mention
                match = label_re.search(clause)
                segment = clause[match.start():] if match else clause
            else:
                segment = clause
            has_up = bool(_UP_WORDS.search(segment))
            has_down = bool(_DOWN_WORDS.search(segment))
            if delta > 0.5 and has_down and not has_up:
                raise LLMUnavailable(f"Contradicted {key} direction (expected increase)")
            if delta < -0.5 and has_up and not has_down:
                raise LLMUnavailable(f"Contradicted {key} direction (expected decrease)")


def _verify_grounded(
    text: str,
    allowed_numbers: list[float],
    direction_guards: Optional[Mapping[str, float]] = None,
) -> str:
    if not isinstance(text, str) or not text.strip():
        raise LLMUnavailable("Empty narrative paragraph")
    cleaned = " ".join(text.split()).strip()
    if len(cleaned) < 20 or len(cleaned) > 1800:
        raise LLMUnavailable("Narrative paragraph out of length bounds")
    if "{" in cleaned or "}" in cleaned:
        raise LLMUnavailable("Unresolved placeholder brace in narrative")
    if _UNSAFE_ADVICE_RE.search(cleaned):
        raise LLMUnavailable("Unsafe medication or dosing advice detected")

    numeric_check_text = _BENIGN_STRUCTURAL_RE.sub("", cleaned)
    ok, violations = verify_numeric_claims(numeric_check_text, allowed_numbers)
    if not ok:
        raise LLMUnavailable(f"Ungrounded numeric tokens: {violations[:5]}")
    if direction_guards:
        _check_direction(cleaned, direction_guards)
    return cleaned


@lru_cache(maxsize=64)
def _cached_synthesize(
    client,
    system: str,
    facts_json: str,
    keys: Tuple[str, ...],
    direction_items: Tuple[Tuple[str, float], ...],
    extra_numbers: Tuple[float, ...],
    window: int,
):
    del window  # 5-minute cache bucket key
    facts = json.loads(facts_json)
    allowed_numbers = _expand_allowed_numbers(facts, extra_numbers)
    direction_guards = dict(direction_items) if direction_items else None

    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": list(keys),
        "properties": {name: {"type": "string"} for name in keys},
    }

    def validate(raw: str) -> Dict[str, str]:
        try:
            obj = json.loads(_strip_fences(raw))
        except (TypeError, ValueError) as exc:
            raise LLMUnavailable("Invalid narrative JSON") from exc
        if not isinstance(obj, dict) or set(obj.keys()) != set(keys):
            raise LLMUnavailable("Unexpected narrative JSON keys")
        return {
            key: _verify_grounded(obj[key], allowed_numbers, direction_guards)
            for key in keys
        }

    messages = [{"role": "user", "content": facts_json}]
    if isinstance(client, FallbackLLMClient):
        paragraphs, writer = client.checked_json(system, messages, schema, validate)
    else:
        paragraphs, writer = validate(client.complete_json(system, messages, schema)), client

    origin = {
        "source": _provider_label(writer),
        "model": getattr(writer, "model", None),
        "mode": "grounded_synthesis",
    }
    return paragraphs, origin


def synthesize(
    client,
    *,
    system: str,
    facts: Dict[str, Any],
    keys: Iterable[str],
    direction_guards: Optional[Mapping[str, float]] = None,
    extra_allowed_numbers: Optional[Iterable[float]] = None,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Run grounded LLM narrative synthesis with schema, numeric, direction & safety verification."""
    key_tuple = tuple(keys)
    facts_json = json.dumps(facts, sort_keys=True, separators=(",", ":"))
    dir_tuple = tuple(sorted((k, round(float(v), 2)) for k, v in (direction_guards or {}).items()))
    extra_tuple = tuple(round(float(x), 3) for x in (extra_allowed_numbers or ()))
    return _cached_synthesize(
        client,
        system,
        facts_json,
        key_tuple,
        dir_tuple,
        extra_tuple,
        int(time.monotonic() // 300),
    )


# Expose cache clearing helper for tests
synthesize.cache_clear = _cached_synthesize.cache_clear  # type: ignore[attr-defined]
_write = _cached_synthesize
