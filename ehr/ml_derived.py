"""Optional ML-derived EHR values (hypertension trajectory).

Research-only: if no trained model artifact is present the value is skipped
with an explicit reason. No stroke or other non-hypertension target is
computed here.
"""

from __future__ import annotations

import os

import joblib
import pandas as pd

HYPERTENSION_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data",
    "hypertension_trajectory_model.joblib")


def compute_ml_derived_parameters(static: dict, rule_derived: dict, sex: str,
                                    smoker: bool = False, diabetes: bool = False,
                                    longitudinal_features: dict | None = None) -> tuple[dict, dict]:
    """
    Returns (ml_derived, skipped)
    """
    ml: dict = {}
    skipped: dict = {}

    # Hypertension trajectory (needs longitudinal, multi-visit data)
    if not os.path.exists(HYPERTENSION_MODEL_PATH):
        skipped["hypertension_progression_proba"] = (
            f"model not found at {HYPERTENSION_MODEL_PATH} -- run "
            f"train_hypertension_trajectory.py first"
        )
    elif longitudinal_features is None:
        skipped["hypertension_progression_proba"] = (
            "this model needs multiple visits aggregated via "
            "feature_engineering.build_longitudinal_features() -- a single "
            "document's static/rule-derived values can't substitute for a "
            "trend, so this is skipped until longitudinal_features is provided"
        )
    else:
        try:
            traj_model = joblib.load(HYPERTENSION_MODEL_PATH)
            expected_cols = getattr(traj_model, "feature_names_in_", None)
            row = pd.DataFrame([{c: longitudinal_features.get(c, 0) for c in expected_cols}])
            proba = traj_model.predict_proba(row)[0, 1]
            ml["hypertension_progression_proba"] = round(float(proba), 4)
        except Exception as e:
            skipped["hypertension_progression_proba"] = f"inference error: {e}"

    return ml, skipped


if __name__ == "__main__":
    # Collect the full chain live: step 3 -> step 4 -> step 5, on the
    # same messy sample used throughout (creatinine conflict, glucose
    # misread) so you see ML-derived slot in right where rule-derived left
    # off, using the SAME static dict -- no re-typing of patient data.
    from ehr.extraction import extract_fields_from_text
    from ehr.derived import compute_rule_derived_parameters

    reconciled = extract_fields_from_text(
        "Age: 58\nBP: 148/95 mmHg\nCreatinine: 1.2\n"
        "Weight: 88 kg\nHeight: 172 cm",
        source_engine="demo", confidence=1.0,
    ).to_flat_dict()
    rd, _ = compute_rule_derived_parameters(reconciled, sex="M")

    ml_derived, ml_skipped = compute_ml_derived_parameters(
        reconciled, rd, sex="M", smoker=True, diabetes=False
    )

    print("=== Static (step 3) ===")
    print(reconciled)
    print("\n=== Rule-derived (step 4) ===")
    print(rd)
    print("\n=== ML-derived (step 5) ===")
    print(ml_derived)
    print("\n=== ML-derived skipped/caveats ===")
    for k, v in ml_skipped.items():
        print(f"{k:32s} : {v}")
