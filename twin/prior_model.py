"""Backward-compatible alias for `ehr.prior_model`.

The canonical prior math now lives in `ehr.prior_model` so the EHR layer does
not depend on the twin package (the historical `ehr/prior_builder.py ->
twin/prior_model.py` inversion). This module keeps the historical import path
`from twin.prior_model import ...` working, including the engine's patch
point `prior_model.compute_prior`.

Do not add new math here; change `ehr/prior_model.py` and let this re-export
it.
"""

from __future__ import annotations

from ehr.prior_model import (  # noqa: F401
    AGE_FULL,
    AGE_START,
    ASCVD_FULL_RISK_PCT,
    BP_CATEGORY_SEVERITY,
    C_BASELINE,
    C_HALF_RANGE,
    C_HI,
    C_LO,
    C_SIGMA_FRAC,
    EGFR_NORMAL,
    EGFR_SEVERE,
    HR_BASELINE,
    HR_HI,
    HR_LO,
    HR_SIGMA_FRESH,
    HR_SIGMA_UNKNOWN,
    MAX_AGE_YEARS,
    NEUTRAL_SEVERITY,
    PP_NORMAL,
    PP_STIFF,
    PRIOR_MODEL_VERSION,
    QUALITY_WIDTH_MAX,
    R_BASELINE,
    R_HALF_RANGE,
    R_HI,
    R_LO,
    R_SIGMA_FRAC,
    RHO_RC,
    STALE_K,
    SV_BASELINE,
    SV_HI,
    SV_LO,
    SV_SIGMA_FRAC,
    W_AGE,
    W_ASCVD,
    W_BP,
    W_EGFR,
    W_PP,
    age_widened,
    age_years,
    compute_prior,
    merge_cuff,
    prior_base_cov,
    prior_mean,
    prior_quality,
    refresh_bp_derived,
    severity_score,
)
from ehr.prior_model import *  # noqa: F401,F403  (keeps any future public name)
