"""Gate G: predeclared ablation criteria for the prior-aware path.

The criteria below are fixed in this file; the report records measured values
and pass/fail. A pass is evidence that the architecture behaves as intended on
the synthetic cohort, NOT clinical validation.

Criteria (all required for `gate_pass`):
  G1  sensor retraining is required: the untouched MIMIC backbone is worse
      than the cohort-retrained backbone (documents domain shift).
  G2  fusion helps: Bayesian fusion mean BP RMSE is at least 1 mmHg better
      than the retrained sensor alone.
  G3  fusion is not worse than the prior alone (+1 mmHg tolerance).
  G4  learned prior-aware model beats both sensor-only and prior-only.
  G5  all reported metrics are finite.
  G6  every artifact is labelled synthetic_only.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any, Dict

REQUIRED_ARMS = ("sensor_mimic_only", "sensor_only", "prior_only",
                 "bayesian_fusion", "prior_aware_net")
FUSION_MARGIN_MMHG = 1.0
PRIOR_TOLERANCE_MMHG = 1.0


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def evaluate_gate(metrics: Dict[str, Any]) -> Dict[str, Any]:
    arms = metrics.get("arms") or {}
    missing = [name for name in REQUIRED_ARMS if name not in arms]
    if missing:
        return {
            "gate_pass": False,
            "verdict": "missing_arms",
            "missing": missing,
            "criteria": {},
            "validation_status": metrics.get("validation_status"),
        }

    def mean(name: str) -> float:
        return float(arms[name]["mean_rmse"])

    criteria = {
        "G1_sensor_retraining_required": {
            "pass": mean("sensor_mimic_only") > mean("sensor_only"),
            "detail": (f"MIMIC {mean('sensor_mimic_only'):.2f} vs cohort "
                       f"{mean('sensor_only'):.2f} mmHg mean RMSE"),
        },
        "G2_fusion_beats_sensor": {
            "pass": mean("bayesian_fusion") <= (
                mean("sensor_only") - FUSION_MARGIN_MMHG),
            "detail": (f"fusion {mean('bayesian_fusion'):.2f} vs sensor "
                       f"{mean('sensor_only'):.2f} mmHg"),
        },
        "G3_fusion_not_worse_than_prior": {
            "pass": mean("bayesian_fusion") <= (
                mean("prior_only") + PRIOR_TOLERANCE_MMHG),
            "detail": (f"fusion {mean('bayesian_fusion'):.2f} vs prior "
                       f"{mean('prior_only'):.2f} mmHg"),
        },
        "G4_learned_beats_both": {
            "pass": mean("prior_aware_net") < min(mean("sensor_only"),
                                                  mean("prior_only")),
            "detail": (f"learned {mean('prior_aware_net'):.2f} vs best "
                       f"single source "
                       f"{min(mean('sensor_only'), mean('prior_only')):.2f}"),
        },
        "G5_all_metrics_finite": {
            "pass": all(
                _finite(arms[name].get(key))
                for name in REQUIRED_ARMS
                for key in ("mean_rmse", "sbp_rmse", "dbp_rmse", "hr_rmse")),
            "detail": "no NaN/Inf in required metrics",
        },
        "G6_synthetic_only_labelling": {
            "pass": metrics.get("validation_status") == "synthetic_only",
            "detail": f"validation_status={metrics.get('validation_status')!r}",
        },
    }
    gate_pass = all(item["pass"] for item in criteria.values())
    return {
        "gate_pass": gate_pass,
        "verdict": "pass_synthetic_only" if gate_pass else "fail",
        "criteria": criteria,
        "measured_mean_rmse": {name: mean(name) for name in REQUIRED_ARMS},
        "validation_status": metrics.get("validation_status"),
        "clinical_validation": False,
        "notes": [
            "A pass is synthetic architecture evidence, not clinical validity.",
            "R/C/SV remain research-only; SBP/DBP here are not held-out real",
            "patient measurements.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Gate G criteria.")
    parser.add_argument("--metrics", default="prior_aware_cohort_metrics.json")
    parser.add_argument("--out", default="gate_g_report.json")
    args = parser.parse_args()

    with open(args.metrics, encoding="utf-8") as fh:
        metrics = json.load(fh)
    report = evaluate_gate(metrics)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if report["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
