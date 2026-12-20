"""Opt-in live check for every configured narrative writer. No patient or database access."""

import re

from agents.narrative import compose
from deployment.config import settings
from deployment.hosted import enabled, hosted_models, request_timeout


def main():
    chain = hosted_models()
    if (not chain or not enabled("LLM_API_ENABLED", settings.llm_api_enabled)
            or not enabled("CARDIOSYNX_AI_NARRATIVES", True)):
        print("Skipped. Enable hosted narratives and configure a provider key.")
        return 2
    groups = {
        "patient": [
            ["your estimated blood pressure is {bp}", "the model estimates your blood pressure at {bp}"],
            ["your estimated heart rate is {hr}", "the model estimates your heart rate at {hr}"],
        ],
        "clinician": [["estimated BP is {bp}"], ["estimated heart rate is {hr}"]],
    }
    failed = False
    for entry in chain:
        try:
            client = entry.client(request_timeout(len(chain)))
            compose(client, groups, {"bp": "120/80 mmHg", "hr": "72 bpm"})
            status = "validated"
        except Exception as exc:
            # Never print a provider response or exception message, which may contain a key.
            code = re.search(r"\b[45]\d\d\b", str(exc))
            status = "failed " + (f"HTTP {code.group()}" if code else type(exc).__name__)
            failed = True
        print(entry.provider, entry.model, status)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
