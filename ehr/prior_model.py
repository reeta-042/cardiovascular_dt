"""
ehr/prior_model.py -- Layer 1 math: EHR record -> R/C prior.

This is the canonical home of the prior chemistry. It sits in the EHR layer
(upstream of the twin) so `ehr.prior_builder` no longer imports from `twin`;
the only twin imports left are the shared data contracts (`Prior`) and the
shared covariance helpers. `twin.prior_model` re-exports this module for
backward compatibility.

INPUT   an EHR record:  static (raw fields) + rule_derived (ehr_scripts/
        rule_based.py output) + context (sex/race/etc.)
OUTPUT  a twin.state_schema.Prior: a wide 4-D Gaussian over theta = [R, C, HR,
        SV] whose R/C means move monotonically with clinical severity.

WHY IT IS ALLOWED TO BE HEURISTIC
Layer 1 has no ground truth in this repo (no Level-2 outcome data), so the
coefficients below are PLACEHOLDER mappings. What MUST hold is monotonicity
and boundedness (gate 2): sicker record -> higher R, lower C, always inside
the physiological box from zerod_scripts/zerod_model.py.

CUFF DECISION (clinically checked, see EVENT_TWIN_CHANGES.md)
A cuff reading is EHR data: it flows through this module (as a record
refresh) and never reaches twin/state_filter.py as an observation. The raw
number therefore cannot be counted twice, once as prior and once as data.

STALENESS
A prior computed from a record decays in confidence with time: the EKG-free
R/C guess from a three-month-old blood pressure is worse than today's.
`age_widened()` returns the SAME prior with a widened covariance, always
derived from `Prior.base_cov` so repeated ageing is idempotent.

Numpy-only, deterministic, no I/O.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ehr import clinical_scores as risk_scores
from physiology.numerical_windkessel import EJECTION_FRAC
from twin.state_schema import Prior
from twin.uncertainty import THETA_BOUNDS, clip_to_box, ensure_psd

PRIOR_MODEL_VERSION = "ehr-prior-v2-windkessel-calibrated"

# Small monotonic clinical-severity modulation applied around the exact
# cuff-inverted Windkessel (R_cuff, C_cuff) when measured (sbp, dbp) exist.
SEVERITY_MOD_R = 0.08
SEVERITY_MOD_C = 0.06

R_LO, R_HI = float(THETA_BOUNDS[0, 0]), float(THETA_BOUNDS[0, 1])
C_LO, C_HI = float(THETA_BOUNDS[1, 0]), float(THETA_BOUNDS[1, 1])
HR_LO, HR_HI = float(THETA_BOUNDS[2, 0]), float(THETA_BOUNDS[2, 1])
SV_LO, SV_HI = float(THETA_BOUNDS[3, 0]), float(THETA_BOUNDS[3, 1])

# ---------------------------------------------------------------------------
# Severity -> prior means. Monotonic, bounded, centred on a neutral
# "average patient" at severity 0.5.
#
# CALIBRATED (not placeholder): the severity-0.5 centre was fit to the
# TRAIN split of cardiotwin_population_data (train_features.npz, n=31,979;
# test split untouched) so that the no-record population prior predicts
# the population's mean blood pressure:
#   train-mean labels (112.48, 58.34) mmHg, train-mean heart rate 91.45 bpm
#   grid over (R, C) with HR=91.45, SV=80 through the frozen phi_M:
#   R=0.69, C=0.99 -> (112.63, 58.75) mmHg (0.31 mmHg from target).
# Previously R/C/HR were round-number placeholders (1.0/1.0/70.0) whose
# implied pressure (121.5/68.1) sat ~9 mmHg off the population -- gate 4
# caught the resulting fusion regression. The severity LADDER (half
# ranges, weights) is still PLACEHOLDER: only its centre moved.
# ---------------------------------------------------------------------------
R_BASELINE = 0.69          # mmHg*s/mL at severity 0.5 (train-calibrated)
R_HALF_RANGE = 0.5        # severity 0 -> 0.19 (box-clipped to 0.40),
                          # severity 1 -> 1.19
C_BASELINE = 0.99         # mL/mmHg at severity 0.5 (train-calibrated)
C_HALF_RANGE = 0.4        # severity 0 -> 1.39, severity 1 -> 0.59
HR_BASELINE = 91.45       # bpm when the record has no heart_rate
                          # (train-split mean heart rate)
SV_BASELINE = 80.0        # mL: population centre; the prior knows little
                          # about SV. NOT recalibrated: no real-data SV
                          # ground truth exists anywhere in this repo, so
                          # any other number would be unanchored.

NEUTRAL_SEVERITY = 0.5    # used when the record yields no severity component

# PLACEHOLDER: relative weight of each severity component. Sums to 1.0.
W_BP = 0.40               # blood-pressure category (the disease itself)
W_ASCVD = 0.20            # 10-year ASCVD risk
W_EGFR = 0.10             # kidney function
W_PP = 0.15               # pulse pressure (arterial stiffness)
W_AGE = 0.15              # age

# PLACEHOLDER: saturation points for the continuous components.
ASCVD_FULL_RISK_PCT = 30.0   # 30% 10-y risk counts as "fully severe"
EGFR_NORMAL = 90.0           # mL/min/1.73m2
EGFR_SEVERE = 30.0           # eGFR <= 30 counts as "fully severe"
PP_NORMAL = 40.0             # mmHg, youthful pulse pressure
PP_STIFF = 80.0              # mmHg, stiff-artery pulse pressure
AGE_START = 40.0             # age at which severity starts rising
AGE_FULL = 90.0              # age at which severity saturates

# 2017 ACC/AHA categories -> severity (guideline-ordered; the numbers are
# PLACEHOLDER spacing, not measured effect sizes).
BP_CATEGORY_SEVERITY: Dict[str, float] = {
    "Normal": 0.00,
    "Elevated": 0.25,
    "Hypertension Stage 1": 0.50,
    "Hypertension Stage 2": 0.75,
    "Hypertensive Crisis": 1.00,
}

# ---------------------------------------------------------------------------
# PLACEHOLDER: prior widths (fraction of each physiological span) and the
# severity-independent correlation between R and C.
# ---------------------------------------------------------------------------
R_SIGMA_FRAC = 0.25       # 25% of the R span at full record quality
C_SIGMA_FRAC = 0.25       # 25% of the C span
HR_SIGMA_FRESH = 6.0      # bpm, when the record states a heart rate
HR_SIGMA_UNKNOWN = 20.0   # bpm, when it does not
SV_SIGMA_FRAC = 0.35      # 35% of the SV span: deliberately near-uninformative
RHO_RC = -0.5             # higher R <-> lower C (vascular stiffening pattern)

QUALITY_WIDTH_MAX = 2.0   # sigma multiplier when record quality = 0

# PLACEHOLDER: calibration-age widening, cov *= 1 + STALE_K * age_years.
STALE_K = 1.0
MAX_AGE_YEARS = 5.0       # caps the widening factor at 1 + STALE_K * 5


# ---------------------------------------------------------------------------
# severity
# ---------------------------------------------------------------------------
def _as_float(value: Any) -> Optional[float]:
    """Best-effort float conversion; None when the value is absent/unusable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _bp_severity(rule_derived: Dict[str, Any],
                 static: Dict[str, Any]) -> Optional[float]:
    """Severity from the guideline BP category (rule_derived first, then a
    fallback computed straight from static sbp/dbp when rule_derived has no
    category -- e.g. a freshly merged cuff that has not been re-scored)."""
    cat = rule_derived.get("bp_category")
    if isinstance(cat, str) and cat in BP_CATEGORY_SEVERITY:
        return BP_CATEGORY_SEVERITY[cat]
    sbp, dbp = _as_float(static.get("sbp")), _as_float(static.get("dbp"))
    if sbp is None or dbp is None:
        return None
    try:
        cat = risk_scores.bp_category(sbp, dbp)
    except (ValueError, TypeError):
        return None
    return BP_CATEGORY_SEVERITY.get(cat)


def _ascvd_severity(rule_derived: Dict[str, Any]) -> Optional[float]:
    risk = _as_float(rule_derived.get("ascvd_10yr_risk_pct"))
    if risk is None:
        return None
    return float(np.clip(risk / ASCVD_FULL_RISK_PCT, 0.0, 1.0))


def _egfr_severity(rule_derived: Dict[str, Any]) -> Optional[float]:
    egfr = _as_float(rule_derived.get("egfr"))
    if egfr is None:
        return None
    return float(np.clip((EGFR_NORMAL - egfr) / (EGFR_NORMAL - EGFR_SEVERE),
                         0.0, 1.0))


def _pp_severity(rule_derived: Dict[str, Any],
                 static: Dict[str, Any]) -> Optional[float]:
    pp = _as_float(rule_derived.get("pulse_pressure"))
    if pp is None:
        sbp, dbp = _as_float(static.get("sbp")), _as_float(static.get("dbp"))
        if sbp is None or dbp is None:
            return None
        pp = sbp - dbp
    return float(np.clip((pp - PP_NORMAL) / (PP_STIFF - PP_NORMAL), 0.0, 1.0))


def _age_severity(static: Dict[str, Any]) -> Optional[float]:
    age = _as_float(static.get("age"))
    if age is None:
        return None
    return float(np.clip((age - AGE_START) / (AGE_FULL - AGE_START), 0.0, 1.0))


def severity_score(static: Dict[str, Any],
                   rule_derived: Dict[str, Any]) -> Tuple[float, float,
                                                           Dict[str, float]]:
    """Weighted clinical severity in [0, 1] plus record coverage in [0, 1].

    Missing components are dropped and the remaining weights renormalised, so
    a thin record still produces a severity (from what it does have) while its
    coverage -- and therefore its prior width -- reflects what is missing.
    A record with no usable component returns NEUTRAL_SEVERITY and coverage 0.
    """
    static = static or {}
    rule_derived = rule_derived or {}
    parts: Dict[str, float] = {
        "bp": _bp_severity(rule_derived, static),
        "ascvd": _ascvd_severity(rule_derived),
        "egfr": _egfr_severity(rule_derived),
        "pp": _pp_severity(rule_derived, static),
        "age": _age_severity(static),
    }
    weights = {"bp": W_BP, "ascvd": W_ASCVD, "egfr": W_EGFR,
               "pp": W_PP, "age": W_AGE}
    total = sum(weights.values())
    num, den = 0.0, 0.0
    for key, sev in parts.items():
        if sev is None:
            continue
        num += weights[key] * sev
        den += weights[key]
    if den <= 0.0:
        return NEUTRAL_SEVERITY, 0.0, {}
    return num / den, den / total, {k: v for k, v in parts.items()
                                    if v is not None}


def prior_quality(static: Dict[str, Any], rule_derived: Dict[str, Any],
                  context: Optional[Dict[str, Any]] = None) -> float:
    """Record quality in [0, 1] = severity coverage x stated confidence."""
    _, coverage, _ = severity_score(static, rule_derived)
    confidence = _as_float((context or {}).get("ocr_confidence"))
    if confidence is None:
        confidence = 1.0
    return float(np.clip(coverage * np.clip(confidence, 0.0, 1.0), 0.0, 1.0))


# ---------------------------------------------------------------------------
# prior construction
# ---------------------------------------------------------------------------
def _invert_windkessel_rc(
    sbp: float,
    dbp: float,
    hr: float,
    sv: float = SV_BASELINE,
) -> Tuple[float, float]:
    """Closed-form steady-state 2-element Windkessel inverse: (SBP, DBP, HR, SV) -> (R, C).

    At fixed time constant tau = R * C, the periodic pressure waveform scales
    linearly with R, so SBP / DBP depends strictly monotonically on tau alone.
    A 28-step bisection on tau followed by closed-form R = DBP / P_min(tau; R=1)
    and C = tau / R reproduces numerical_windkessel pressures within < 1 mmHg
    in pure NumPy without external solvers.
    """
    period = 60.0 / float(hr)
    ts = float(EJECTION_FRAC) * period
    td = period - ts
    omega = math.pi / ts
    q0 = float(sv) * math.pi / (2.0 * ts)
    grid = np.linspace(0.0, ts, 40)
    sin_g = np.sin(omega * grid)
    cos_g = np.cos(omega * grid)
    target_ratio = float(sbp) / float(dbp)

    def _unit_extremes(tau: float) -> Tuple[float, float]:
        wt = omega * tau
        e_ts = math.exp(-ts / tau)
        e_td = math.exp(-td / tau)
        e_t = e_ts * e_td
        amp = q0 / (1.0 + wt * wt)
        p0 = amp * wt * (1.0 + e_ts) * e_td / max(1.0 - e_t, 1e-12)
        et = np.exp(-grid / tau)
        pt = p0 * et + amp * (sin_g - wt * cos_g + wt * et)
        return float(np.max(pt)), float(p0)

    lo, hi = 0.08, 12.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        pmx, pmn = _unit_extremes(mid)
        if pmx / max(pmn, 1e-12) > target_ratio:
            lo = mid
        else:
            hi = mid

    tau = 0.5 * (lo + hi)
    _, pmn = _unit_extremes(tau)
    r_val = float(dbp) / max(pmn, 1e-12)
    c_val = tau / max(r_val, 1e-12)
    return float(np.clip(r_val, R_LO, R_HI)), float(np.clip(c_val, C_LO, C_HI))


def prior_mean(static: Dict[str, Any],
               rule_derived: Dict[str, Any]) -> np.ndarray:
    """theta = [R, C, HR, SV] mean.

    When measured cuff (sbp, dbp) are present, anchors (R, C) via the exact
    steady-state 2-element Windkessel inverse and applies a small bounded
    monotonic clinical-severity modulation (so worsening eGFR/ASCVD/age/PP/BP
    always raises R and lowers C while eliminating the old -25 mmHg bias).
    When no cuff BP is present, falls back to the train-calibrated neutral
    severity ladder centered on (R_BASELINE=0.69, C_BASELINE=0.99).
    """
    static = static or {}
    rule_derived = rule_derived or {}
    severity, _, _ = severity_score(static, rule_derived)

    hr = _as_float(static.get("heart_rate"))
    if hr is None or not (HR_LO <= hr <= HR_HI):
        hr = HR_BASELINE
    else:
        hr = float(np.clip(hr, HR_LO, HR_HI))

    sv = float(np.clip(SV_BASELINE, SV_LO, SV_HI))

    sbp = _as_float(static.get("sbp"))
    dbp = _as_float(static.get("dbp"))
    if (
        sbp is not None
        and dbp is not None
        and 30.0 <= dbp < sbp <= 260.0
        and (sbp - dbp) >= 5.0
    ):
        r_cuff, c_cuff = _invert_windkessel_rc(sbp, dbp, hr, sv)
        shift = severity - NEUTRAL_SEVERITY
        r_mean = r_cuff + SEVERITY_MOD_R * shift
        c_mean = c_cuff - SEVERITY_MOD_C * shift
    else:
        r_mean = R_BASELINE + R_HALF_RANGE * (2.0 * severity - 1.0)
        c_mean = C_BASELINE - C_HALF_RANGE * (2.0 * severity - 1.0)

    return clip_to_box(np.array([r_mean, c_mean, hr, sv], dtype=np.float64))


def prior_base_cov(static: Dict[str, Any], rule_derived: Dict[str, Any],
                   context: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Fresh (age-free) prior covariance: wide, R/C anti-correlated, and
    wider still when the record is thin or low-confidence."""
    static = static or {}
    rule_derived = rule_derived or {}
    quality = prior_quality(static, rule_derived, context)
    width = float(np.clip(QUALITY_WIDTH_MAX - quality, 1.0, QUALITY_WIDTH_MAX))

    sigma_r = R_SIGMA_FRAC * (R_HI - R_LO) * width
    sigma_c = C_SIGMA_FRAC * (C_HI - C_LO) * width
    hr_is_known = _as_float(static.get("heart_rate")) is not None
    sigma_hr = (HR_SIGMA_FRESH if hr_is_known else HR_SIGMA_UNKNOWN) * width
    sigma_sv = SV_SIGMA_FRAC * (SV_HI - SV_LO) * width

    cov = np.diag(np.square([sigma_r, sigma_c, sigma_hr, sigma_sv]))
    cov[0, 1] = cov[1, 0] = RHO_RC * sigma_r * sigma_c
    return ensure_psd(cov)


def age_years(prior: Prior, as_of: float) -> float:
    """Years between the record time and `as_of`, never negative."""
    return max(0.0, (float(as_of) - float(prior.timestamp)) / 31_557_600.0)


def age_widened(prior: Prior, as_of: float) -> Prior:
    """Same prior, covariance inflated for time since the record was taken.

    Always derived from `prior.base_cov`, so calling it twice for the same
    moment (or ageing an already-aged copy) cannot compound: asking for t=now
    twice gives the identical covariance. Returns the input unchanged when
    there is nothing to widen.
    """
    age = age_years(prior, as_of)
    if age <= 0.0:
        return prior
    factor = 1.0 + STALE_K * min(age, MAX_AGE_YEARS)
    if factor <= 1.0 + 1e-12:
        return prior
    return Prior(
        mean=np.array(prior.mean, dtype=np.float64, copy=True),
        cov=ensure_psd(np.asarray(prior.base_cov, dtype=np.float64) * factor),
        base_cov=np.array(prior.base_cov, dtype=np.float64, copy=True),
        quality=prior.quality,
        version=prior.version,
        timestamp=prior.timestamp,
        source=prior.source,
    )


def compute_prior(static: Dict[str, Any],
                  rule_derived: Optional[Dict[str, Any]] = None,
                  context: Optional[Dict[str, Any]] = None,
                  timestamp: float = 0.0,
                  as_of: Optional[float] = None,
                  source: str = "ehr_prior") -> Prior:
    """Build the Layer-1 prior from an EHR record.

    `timestamp` is when the underlying measurements were taken; `as_of` is
    when the prior is being evaluated (defaults to `timestamp`). The
    difference ages the covariance via age_widened() without touching the
    means -- old records are not wrong, they are just less certain.
    """
    static = dict(static or {})
    rule_derived = dict(rule_derived or {})
    context = dict(context or {})
    if as_of is None:
        as_of = timestamp

    mean = prior_mean(static, rule_derived)
    base_cov = prior_base_cov(static, rule_derived, context)
    quality = prior_quality(static, rule_derived, context)

    fresh = Prior(
        mean=mean,
        cov=base_cov,
        base_cov=base_cov,
        quality=quality,
        version=PRIOR_MODEL_VERSION,
        timestamp=float(timestamp),
        source=source,
    )
    return age_widened(fresh, float(as_of))


# ---------------------------------------------------------------------------
# cuff -> record merge (Layer 1 is the only home of cuff data)
# ---------------------------------------------------------------------------
def refresh_bp_derived(static: Dict[str, Any],
                       rule_derived: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute the BP-derived scores (map / pulse_pressure / bp_category)
    from `static` so a merged cuff reading is not shadowed by a stale
    category from an earlier record. Other scores are left untouched: eGFR
    and ASCVD do not depend on the current blood pressure.

    Single source of truth for the numbers: ehr/clinical_scores.py.
    """
    out = dict(rule_derived or {})
    sbp, dbp = _as_float((static or {}).get("sbp")), _as_float((static or {}).get("dbp"))
    if sbp is None or dbp is None:
        return out
    try:
        out["map"] = risk_scores.mean_arterial_pressure(sbp, dbp)
        out["pulse_pressure"] = risk_scores.pulse_pressure(sbp, dbp)
        out["bp_category"] = risk_scores.bp_category(sbp, dbp)
    except (ValueError, TypeError):
        out.pop("map", None)
        out.pop("pulse_pressure", None)
        out.pop("bp_category", None)
    return out


def merge_cuff(static: Dict[str, Any], rule_derived: Dict[str, Any],
               cuff_sbp: float, cuff_dbp: float
               ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fold a cuff measurement into a copy of the patient's EHR record.

    The cuff becomes the record's current blood pressure (newest wins), and
    the BP-derived scores are refreshed. Everything else -- labs, other
    scores, context -- is carried over unchanged.
    """
    merged_static = dict(static or {})
    merged_static["sbp"] = float(cuff_sbp)
    merged_static["dbp"] = float(cuff_dbp)
    merged = refresh_bp_derived(merged_static, rule_derived)
    return merged_static, merged
