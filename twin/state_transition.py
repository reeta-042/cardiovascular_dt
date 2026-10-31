"""
twin/state_transition.py -- process model for Layer 3 (build README Stage 5).

Given the state at `last_updated` and a step of `dt` seconds, produce the
predicted mean/covariance. Pure functions: no State mutation, no I/O, so the
filter and the tests can call them directly.

BASELINE DYNAMICS
theta is modelled as a random walk: the mean does not move on its own (the
filter has no evidence that R or C is trending in any particular direction),
and the covariance grows linearly with elapsed time. That growth is what
stops a patient's state from becoming permanently over-confident between
measurements -- with no new data, the twin must become less sure, not more.

OPTIONAL DYNAMIC STATE -- "medication"  (all constants PLACEHOLDER)
    dE/dt = -E/tau          (exact solution used: E <- E * exp(-dt/tau))
    dose events add to E    (add_dose(), called by twin/engine.py)
    R_effective = R_base * (1 - alpha_R * E)
The state stores R_effective, so the transition rescales it by
(1 - alpha_R * E_after) / (1 - alpha_R * E_before) as E decays; this is
algebraically identical to holding R_base fixed and re-applying the link,
without needing a fifth state variable.

"vascular_tone" and "disease_progression" are STUBS: the constructor
accepts them (a record round-trip must not lose data) but
State.set_dynamic_state() refuses to activate them, and this module
implements NO dynamics for them either. They are listed here so an unknown
name can never be silently treated as "no dynamics" -- a typo must raise,
not pass.

Level-0 check only (new_architecture_readme.md section 6): these equations
are structural placeholders. Nothing in this repo validates tau, alpha_R or
the process-noise scale against real patients.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from twin.state_schema import DYNAMIC_STATES, STUB_DYNAMIC_STATES
from twin.uncertainty import THETA_BOUNDS, ensure_psd, symmetrize

# --- PLACEHOLDER: medication constants, NOT clinically derived ----------
TAU_MEDICATION_HOURS = 6.0      # effect time constant (h)
ALPHA_R = 0.25                  # max fractional R reduction at E = 1
MAX_MED_EFFECT = 3.0            # cap on E, keeps (1 - alpha_R*E) >= 0.25

# --- PLACEHOLDER: random-walk intensity, NOT clinically derived ---------
# Per-axis sigma of the process noise over ONE day, as a fraction of that
# axis' physiological span. Grows with sqrt(dt) through the Q(dt) formula.
PROCESS_SIGMA_PER_DAY_FRAC = 0.03
DAY_SECONDS = 86_400.0

_SPANS = THETA_BOUNDS[:, 1] - THETA_BOUNDS[:, 0]


# ---------------------------------------------------------------------------
# process noise
# ---------------------------------------------------------------------------
def process_covariance(dt: float) -> np.ndarray:
    """Random-walk process noise accumulated over `dt` seconds (diagonal,
    PSD, proportional to elapsed time)."""
    dt = float(dt)
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError(f"dt must be finite and >= 0, got {dt!r}")
    sigma = PROCESS_SIGMA_PER_DAY_FRAC * _SPANS * math.sqrt(dt / DAY_SECONDS)
    return np.diag(np.square(sigma))


# ---------------------------------------------------------------------------
# medication effect variable
# ---------------------------------------------------------------------------
def decay_medication_effect(effect: float, dt: float) -> float:
    """Exact solution of dE/dt = -E/tau over `dt` seconds: E * exp(-dt/tau).

    Non-negative in, non-negative out; E = 0 is a fixed point.
    """
    e = float(effect)
    dt = float(dt)
    if not math.isfinite(e) or e < 0.0:
        raise ValueError(f"effect must be finite and >= 0, got {effect!r}")
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError(f"dt must be finite and >= 0, got {dt!r}")
    if e == 0.0:
        return 0.0
    return e * math.exp(-dt / (TAU_MEDICATION_HOURS * 3600.0))


def add_dose(effect: float, dose: float) -> float:
    """Dose events add to E, capped at MAX_MED_EFFECT so the R link
    (1 - alpha_R * E) can never invert the sign of R."""
    e, d = float(effect), float(dose)
    if not math.isfinite(e) or e < 0.0:
        raise ValueError(f"effect must be finite and >= 0, got {effect!r}")
    if not math.isfinite(d) or d <= 0.0:
        raise ValueError(f"dose must be finite and > 0, got {dose!r}")
    return float(min(e + d, MAX_MED_EFFECT))


def r_scale_from_effect(effect: float) -> float:
    """Multiplier mapping R_base -> R_effective for a given E."""
    e = float(effect)
    if not math.isfinite(e) or e < 0.0:
        raise ValueError(f"effect must be finite and >= 0, got {effect!r}")
    return 1.0 - ALPHA_R * e


def medication_r_rescale(effect_before: float, effect_after: float) -> float:
    """Multiplier that carries an R_effective stored in the state from one
    effect level to another, keeping the implied R_base fixed."""
    before = r_scale_from_effect(effect_before)
    after = r_scale_from_effect(effect_after)
    if before <= 0.0:
        raise ValueError(
            f"medication effect too large for alpha_R: "
            f"1 - {ALPHA_R}*{effect_before} <= 0")
    return after / before


# ---------------------------------------------------------------------------
# the transition
# ---------------------------------------------------------------------------
def predict(theta_mean: np.ndarray, theta_cov: np.ndarray, dt: float,
            active_dynamic_state: Optional[str] = None,
            med_effect: float = 0.0
            ) -> Tuple[np.ndarray, np.ndarray, float]:
    """One prediction step.

    Returns (mean, cov, med_effect) -- a new triple; the inputs are never
    mutated (twin/state_filter.py owns the State).

    Guardrails enforced here, not by convention:
      * an unknown dynamic-state name raises (a typo must never be read as
        "no dynamics");
      * the medication effect is only carried when "medication" is the
        active state -- the schema guarantees no other state can hold one.
    """
    if active_dynamic_state is not None \
            and active_dynamic_state not in DYNAMIC_STATES:
        raise ValueError(
            f"unknown dynamic state {active_dynamic_state!r}; "
            f"expected one of None/{list(DYNAMIC_STATES)}")
    if active_dynamic_state in STUB_DYNAMIC_STATES:
        # STUB: vascular_tone / disease_progression are accepted but carry
        # no dynamics yet -- baseline random walk only. Deliberate: adding a
        # half-implemented disease model would be indistinguishable from a
        # validated one in the analysis report.
        pass

    mean = np.asarray(theta_mean, dtype=np.float64).ravel().copy()
    cov = symmetrize(np.asarray(theta_cov, dtype=np.float64))
    if mean.shape != (4,) or cov.shape != (4, 4):
        raise ValueError(
            f"theta_mean must be (4,) and theta_cov (4, 4), got "
            f"{mean.shape} / {cov.shape}")
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))):
        raise ValueError("theta_mean/cov contain NaN/Inf")

    effect = float(med_effect)
    if active_dynamic_state == "medication":
        effect_after = decay_medication_effect(effect, dt)
        if effect_after != effect:
            mean[0] = mean[0] * medication_r_rescale(effect, effect_after)
        effect = effect_after
    else:
        effect = 0.0    # schema already forbids a non-zero E when unarmed

    cov = ensure_psd(cov + process_covariance(dt))
    return mean, cov, effect
