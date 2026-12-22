"""Opt-in live check for every configured narrative writer. No patient or database access."""

import re

from agents.narrative import SCENARIO_SYSTEM, synthesize
from deployment.config import settings
from deployment.hosted import enabled, hosted_models, request_timeout


def main():
    chain = hosted_models()
    if (not chain or not enabled("LLM_API_ENABLED", settings.llm_api_enabled)
            or not enabled("CARDIOSYNX_AI_NARRATIVES", True)):
        print("Skipped. Enable hosted narratives and configure a provider key.")
        return 2
    facts = {
        "simulation_mode": "forward",
        "baseline": {"SBP": 120.0, "DBP": 80.0, "MAP": 93.3, "PP": 40.0,
                     "HR": 72.0, "SV": 80.0, "CO_L_per_min": 5.76, "R": 0.97, "C": 1.35},
        "scenario": {"SBP": 128.5, "DBP": 88.2, "MAP": 101.6, "PP": 40.3,
                     "HR": 77.0, "SV": 80.0, "CO_L_per_min": 6.16, "R": 0.97, "C": 1.35},
        "pressure_delta_mmhg": {"SBP": 8.5, "DBP": 8.2, "MAP": 8.3, "PP": 0.3},
        "direction": {"SBP": "rose", "DBP": "rose", "MAP": "rose", "PP": "unchanged"},
        "cardiac_output_delta_l_per_min": 0.4,
        "applied_changes": [{"parameter": "HR", "old": 72.0, "new": 77.0, "delta": 5.0, "unit": "bpm"}],
        "assumptions": "Only the requested parameters change. All other parameters stay fixed.",
    }
    failed = False
    for entry in chain:
        try:
            client = entry.client(request_timeout(len(chain)))
            synthesize(
                client,
                system=SCENARIO_SYSTEM,
                facts=facts,
                keys=("scenario",),
                direction_guards={"SBP": 8.5, "DBP": 8.2},
            )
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
