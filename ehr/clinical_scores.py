"""
Hypertension-scope clinical calculations only.

Includes:
  - BMI, Pulse Pressure, Mean Arterial Pressure (MAP)
  - AHA/ACC Blood Pressure category
  - 2013 ACC/AHA Pooled Cohort Equations (10-year ASCVD risk)
  - CKD-EPI 2021 eGFR (kidney function, race-free version)

Stroke-specific scoring (CHA2DS2-VASc and its annual stroke-risk table) is
deliberately out of scope for this product. The historical implementation is
preserved under archive/stroke_scope_v0/ and must not be imported by active
code.
"""

import math



# Basic vitals-derived values

def bmi(weight_kg: float, height_m: float) -> float:
    return round(weight_kg / (height_m ** 2), 1)


def pulse_pressure(sbp: float, dbp: float) -> float:
    return sbp - dbp


def mean_arterial_pressure(sbp: float, dbp: float) -> float:
    return round(dbp + (sbp - dbp) / 3, 1)


def bp_category(sbp: float, dbp: float) -> str:
    """2017 ACC/AHA guideline categories."""
    # Crisis check MUST come first: it was previously last in an elif
    # chain, making it unreachable -- Stage 2 (>=140/90) always matched
    # and returned before Crisis (>=180/120) was ever checked, even
    # though every crisis reading is also >=140/90.
    if sbp >= 180 or dbp >= 120:
        return "Hypertensive Crisis"
    elif sbp < 120 and dbp < 80:
        return "Normal"
    elif sbp < 130 and dbp < 80:
        return "Elevated"
    elif 130 <= sbp < 140 or 80 <= dbp < 90:
        return "Hypertension Stage 1"
    elif sbp >= 140 or dbp >= 90:
        return "Hypertension Stage 2"
    return "Unclassified"


# ---------------------------------------------------------------------
# CKD-EPI 2021 (race-free) eGFR -- kidney function, closely tied to
# hypertension management and cardiovascular risk
# ---------------------------------------------------------------------
def egfr_ckd_epi_2021(creatinine_mgdl: float, age: int, sex: str) -> float:
    """
    sex: 'M' or 'F'
    creatinine_mgdl: serum creatinine in mg/dL
    """
    is_female = sex.upper().startswith("F")
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0

    scr_k = creatinine_mgdl / kappa
    min_term = min(scr_k, 1) ** alpha
    max_term = max(scr_k, 1) ** -1.200
    egfr = 142 * min_term * max_term * (0.9938 ** age) * sex_factor
    return round(egfr, 1)


# ---------------------------------------------------------------------
# 2013 ACC/AHA Pooled Cohort Equations -- 10-year ASCVD risk
# (Simplified faithful implementation; coefficients from Goff et al. 2013)
# Valid for ages 40-79, non-diabetic OR diabetic (flag included),
# with/without statin -- this version omits statin/aspirin therapy terms
# for simplicity; extend as needed.
# ---------------------------------------------------------------------
_PCE_COEFFICIENTS = {
    ("white", "F"): dict(
        ln_age=-29.799, ln_age_sq=4.884, ln_tc=13.540, ln_age_ln_tc=-3.114,
        ln_hdl=-13.578, ln_age_ln_hdl=3.149, ln_sbp_treated=2.019,
        ln_sbp_untreated=1.957, smoker=7.574, ln_age_smoker=-1.665,
        diabetes=0.661, mean=-29.18, s0=0.9665,
    ),
    ("white", "M"): dict(
        ln_age=12.344, ln_tc=11.853, ln_age_ln_tc=-2.664, ln_hdl=-7.990,
        ln_age_ln_hdl=1.769, ln_sbp_treated=1.797, ln_sbp_untreated=1.764,
        smoker=7.837, ln_age_smoker=-1.795, diabetes=0.658,
        mean=61.18, s0=0.9144,
    ),
    ("black", "F"): dict(
        ln_age=17.114, ln_tc=0.940, ln_hdl=-18.920, ln_age_ln_hdl=4.475,
        ln_sbp_treated=29.291, ln_age_ln_sbp_treated=-6.432,
        ln_sbp_untreated=27.820, ln_age_ln_sbp_untreated=-6.087,
        smoker=0.691, diabetes=0.874, mean=86.61, s0=0.9533,
    ),
    ("black", "M"): dict(
        ln_age=2.469, ln_tc=0.302, ln_hdl=-0.307, ln_sbp_treated=1.916,
        ln_sbp_untreated=1.809, smoker=0.549, diabetes=0.645,
        mean=19.54, s0=0.8954,
    ),
}


def ascvd_10yr_risk(age: int, sex: str, race: str, total_chol: float,
                     hdl: float, sbp: float, bp_treated: bool,
                     smoker: bool, diabetes: bool) -> float:
    """
    Returns 10-year ASCVD risk as a percentage (0-100).
    race: 'white' or 'black' (Pooled Cohort Equations only validated
          for these two groups; for other groups the White equation is
          typically used as the closest available approximation --
          note this is a known limitation of the PCE, be transparent
          about it in your app).
    sex: 'M' or 'F'
    """
    sex = sex.upper()[0]
    race = race.lower()
    if race not in ("white", "black"):
        race = "white"  # documented approximation, not a claim of accuracy

    c = _PCE_COEFFICIENTS[(race, "F" if sex == "F" else "M")]
    ln_age = math.log(age)
    ln_tc = math.log(total_chol)
    ln_hdl = math.log(hdl)
    ln_sbp = math.log(sbp)

    total = 0.0
    total += c.get("ln_age", 0) * ln_age
    total += c.get("ln_age_sq", 0) * (ln_age ** 2)
    total += c.get("ln_tc", 0) * ln_tc
    total += c.get("ln_age_ln_tc", 0) * ln_age * ln_tc
    total += c.get("ln_hdl", 0) * ln_hdl
    total += c.get("ln_age_ln_hdl", 0) * ln_age * ln_hdl

    if bp_treated:
        total += c.get("ln_sbp_treated", 0) * ln_sbp
        total += c.get("ln_age_ln_sbp_treated", 0) * ln_age * ln_sbp
    else:
        total += c.get("ln_sbp_untreated", 0) * ln_sbp
        total += c.get("ln_age_ln_sbp_untreated", 0) * ln_age * ln_sbp

    smoker_val = 1 if smoker else 0
    total += c.get("smoker", 0) * smoker_val
    total += c.get("ln_age_smoker", 0) * ln_age * smoker_val
    total += c.get("diabetes", 0) * (1 if diabetes else 0)

    risk = 1 - c["s0"] ** math.exp(total - c["mean"])
    return round(max(0.0, min(risk, 1.0)) * 100, 2)


if __name__ == "__main__":
    # quick test
    print("BMI:", bmi(78, 1.75))
    print("MAP:", mean_arterial_pressure(150, 95))
    print("BP category:", bp_category(150, 95))
    print("eGFR:", egfr_ckd_epi_2021(1.1, 55, "M"))
    print("ASCVD 10yr risk %:", ascvd_10yr_risk(
        age=55, sex="M", race="white", total_chol=213, hdl=50,
        sbp=140, bp_treated=False, smoker=True, diabetes=False))