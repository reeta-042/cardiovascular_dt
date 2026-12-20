"""Language only. The writer never receives a patient record or executes actions."""

from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from urllib.parse import urlparse

from agents.agent_two import FallbackLLMClient, LLMUnavailable

SYSTEM = """Compose one short paragraph per requested audience, as a JSON object.
Each audience has groups of interchangeable, already verified clauses. Use ONE
clause from EVERY group exactly once. Choose wording and order for readability.
Use plain language for patients and concise technical language for clinicians.
Keep each clause intact, including the {placeholders}. You may capitalize its
first letter. Join clauses with ". ", " and ", or ", and ". End with a period.
Never fill placeholders, add claims, make decisions or include commentary.
Example input: {"reader":[["value is {x}","estimate is {x}"],["rate is {y}"]]}
Example output: {"reader":"Estimate is {x}. Rate is {y}."}"""


def _verify(paragraph, groups):
    """Parse complete clauses, not a bag of numbers or a list of banned words."""
    if not isinstance(paragraph, str) or len(paragraph) > 1200:
        raise LLMUnavailable("Invalid paragraph")
    rest = paragraph.strip()
    remaining = list(groups)
    while remaining:
        matched = next(((group, phrase) for group in remaining for phrase in group
                        if rest.startswith((phrase, phrase[0].upper() + phrase[1:]))), None)
        if not matched:
            raise LLMUnavailable("Ungrounded or missing clause")
        group, phrase = matched
        remaining.remove(group)
        rest = rest[len(phrase):]
        if remaining:
            join = re.match(r"(?:\. | and |, and )", rest)
            if not join:
                raise LLMUnavailable("Invalid clause boundary")
            rest = rest[join.end():]
    if rest != ".":
        raise LLMUnavailable("Unexpected text in completion")
    return re.sub(r"(^|\. )([a-z])", lambda match: match.group().upper(), paragraph.strip())


@lru_cache(maxsize=64)
def _write(client, request: str, window: int):
    # Only cache validated layouts. Patient-specific values are inserted later.
    groups = json.loads(request)
    schema = {"type": "object", "additionalProperties": False,
              "required": list(groups), "properties": {name: {"type": "string"} for name in groups}}

    def validate(raw):
        try:
            obj = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise LLMUnavailable("Invalid narrative JSON") from exc
        if not isinstance(obj, dict) or obj.keys() != groups.keys():
            raise LLMUnavailable("Unexpected narrative sections")
        return {key: _verify(obj[key], options) for key, options in groups.items()}

    messages = [{"role": "user", "content": request}]
    if isinstance(client, FallbackLLMClient):
        paragraphs, writer = client.checked_json(SYSTEM, messages, schema, validate)
    else:
        paragraphs, writer = validate(client.complete_json(SYSTEM, messages, schema)), client
    source = writer.provider_name
    if source == "llm_api" and urlparse(writer.endpoint).hostname == "api.groq.com":
        source = "groq"
    return paragraphs, {"source": source, "model": writer.model, "mode": "constrained_composition"}


def compose(client, groups: dict, values: dict):
    """Insert the local solver's strings only after validating the entire reply."""
    layouts, origin = _write(client, json.dumps(groups), int(time.monotonic() // 300))
    return {key: text.format_map(values) for key, text in layouts.items()}, origin
