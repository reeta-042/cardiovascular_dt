"""
rule_based.py
=============
Step 4 of the pipeline: turns the cleaned static parameters (the output
of ehr.extraction.PatientRecord.to_flat_dict(), step 3) into rule-based
derived parameters, using the validated clinical formulas in
ehr.clinical_scores.py.

Deliberately NOT one big try/except. Each derived parameter is computed
independently:
  - checks its own required inputs are present in `static`
  - computes it
  - on either a missing input or a calculation error, records WHY in
    `skipped` rather than silently dropping it or (worse) letting one
    missing field take out every calculation after it ( #this is giving missing modality)

Returns two dicts: (rule_derived, skipped). pipeline.py wires these into
the final digital twin record alongside static and ml_derived.
"""

from __future__ import annotations

from ehr.clinical_scores import (
    ascvd_10yr_risk,
    bmi,
    bp_category,
    egfr_ckd_epi_2021,
    mean_arterial_pressure,
    pulse_pressure,
)


def compute_rule_derived_parameters(static: dict, sex: str, race: str = "white",
                                      smoker: bool = False, diabetes: bool = False,
                                      bp_treated: bool = False) -> tuple[dict, dict]:
    """
    static: the cleaned flat dict from PatientRecord.to_flat_dict()
    sex, race, smoker, diabetes, bp_treated: patient context needed by
        the clinical formulas but not itself extracted from a single
        document (e.g. smoking status might come from patient history,
        not this lab report)

    Returns (rule_derived, skipped):
      rule_derived -- dict of successfully computed values
      skipped      -- dict of {parameter_name: reason} for anything that
                       couldn't be computed
    """
    rd: dict = {}
    skipped: dict = {}

    def need(*keys):
        return [k for k in keys if k not in static]

    # ---- BMI ----
    missing = need("weight_kg", "height_cm")
    if not missing:
        try:
            rd["bmi"] = bmi(static["weight_kg"], static["height_cm"] / 100)
        except (ZeroDivisionError, ValueError) as e:
            skipped["bmi"] = f"calculation error: {e}"
    else:
        skipped["bmi"] = f"missing input(s): {missing}"

    # ---- MAP / pulse pressure / BP category ----
    missing = need("sbp", "dbp")
    if not missing:
        try:
            rd["map"] = mean_arterial_pressure(static["sbp"], static["dbp"])
            rd["pulse_pressure"] = pulse_pressure(static["sbp"], static["dbp"])
            rd["bp_category"] = bp_category(static["sbp"], static["dbp"])
        except (ValueError, TypeError) as e:
            skipped["map/pulse_pressure/bp_category"] = f"calculation error: {e}"
    else:
        skipped["map/pulse_pressure/bp_category"] = f"missing input(s): {missing}"

    # ---- eGFR (CKD-EPI 2021) ----
    missing = need("creatinine", "age")
    if not missing:
        try:
            rd["egfr"] = egfr_ckd_epi_2021(static["creatinine"], int(static["age"]), sex)
        except (ValueError, ZeroDivisionError) as e:
            skipped["egfr"] = f"calculation error: {e}"
    else:
        skipped["egfr"] = f"missing input(s): {missing}"

    # ---- ASCVD 10-year risk (Pooled Cohort Equations) ----
    missing = need("age", "total_chol", "hdl", "sbp")
    if not missing:
        try:
            rd["ascvd_10yr_risk_pct"] = ascvd_10yr_risk(
                age=int(static["age"]), sex=sex, race=race,
                total_chol=static["total_chol"], hdl=static["hdl"],
                sbp=static["sbp"], bp_treated=bp_treated,
                smoker=smoker, diabetes=diabetes,
            )
        except (ValueError, KeyError) as e:
            skipped["ascvd_10yr_risk_pct"] = f"calculation error: {e}"
    else:
        skipped["ascvd_10yr_risk_pct"] = f"missing input(s): {missing}"

    return rd, skipped


if __name__ == "__main__":
    # # Case A: complete static dict -- everything should compute
    # complete_static = {
    #     "sbp": 148.0, "dbp": 95.0, "age": 58.0, "heart_rate": 82.0,
    #     "total_chol": 215.0, "hdl": 42.0, "ldl": 138.0, "glucose": 118.0,
    #     "weight_kg": 88.0, "height_cm": 172.0, "creatinine": 1.2,
    # }
    # rd, skipped = compute_rule_derived_parameters(
    #     complete_static, sex="M", race="white", smoker=True, diabetes=False
    # )
    # print("=== Case A: complete static dict ===")
    # print("rule_derived:", rd)
    # print("skipped:", skipped)

    # # Case B: same as step 3/4's messy demo -- creatinine held back by
    # # OCR reconciliation (engines disagreed), so eGFR should skip with a
    # # clear reason while everything else still computes normally
    # incomplete_static = {k: v for k, v in complete_static.items() if k != "creatinine"}
    # rd2, skipped2 = compute_rule_derived_parameters(
    #     incomplete_static, sex="M", race="white", smoker=True, diabetes=False
    # )
    # print("\n=== Case B: creatinine missing (e.g. OCR conflict) ===")
    # print("rule_derived:", rd2)
    # print("skipped:", skipped2)
    pass
