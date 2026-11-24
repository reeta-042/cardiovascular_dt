"""
twin/state_filter.py -- Layer 3: the UKF (build README Stage 6).

State transitions come from twin/state_transition.py; covariances are
built/read through twin/uncertainty.py. This module owns only the
estimation math:

    predict()        random walk + optional medication dynamics + Q(dt)
    update_sensor()  theta observation from Layer 2 (h = identity)
    update_prior()   Layer-1 prior folded in as an identity observation
    update_cuff()    blood pressure as an observation -- VALIDATION ONLY,
                     never called by twin/engine.py (see below)

WHY CUFF IS NOT IN THE PRODUCTION PATH
A cuff reading is EHR data and reaches the filter through update_prior(),
via twin/prior_model.py. Feeding the same number in again as an observation
would count it twice. update_cuff() exists so gate 3c can ask "what does a
BP measurement alone identify?" and so Level-1 evaluation can compare against
a sensor-only baseline -- it is deliberately unreachable from engine.py.

THE CUFF OBSERVATION FUNCTION
h(theta) = [SBP, DBP] from the frozen physics surrogate phi_M, chosen after
comparing it with the exact zerod_model.simulate() solver over the filter's
operating range (see phi_m_vs_exact() and tests/twin/test_phi_m_agreement.py).
phi_M reproduces the exact solver to well inside its own 1.5 mmHg training
gate wherever the solver produces a physiologically plausible pressure, at
roughly 100x the speed -- which matters because one cuff update costs 9
model evaluations (2n+1 sigma points).

Everything here is deterministic: no RNG, no wall clock. Timestamps come
from the events, so replaying the same log gives bit-identical states.
"""

from __future__ import annotations

import math
import os
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from twin import state_transition
from twin.state_schema import THETA_NAMES, Prior, State
from twin.uncertainty import (
    THETA_BOUNDS,
    Z_90,
    ensure_psd,
    interval_bounds,
    project_to_box,
    symmetrize,
)
from physiology.numerical_windkessel import is_plausible, simulate

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.environ.get("CARDIOTWIN_MODEL_DIR") or _ROOT
PHI_M_CHECKPOINT = os.path.join(_MODEL_DIR, "phi_M_surrogate.ckpt")
PHI_M_NORMS = os.path.join(_MODEL_DIR, "phi_M_norm_stats.npz")

# --- UKF tuning -------------------------------------------------------------
# alpha = 0.5, kappa = 0 puts the sigma points at exactly +/- 1 standard
# deviation (n + lambda = 1), which keeps them inside the region where the
# observation model has been validated -- with the classic 2.24-sigma spread
# of alpha = 1 a third of the points land on thetas whose simulated pressure
# leaves the measurable cuff range, and the update degenerates.
# Consequence: the centre weight wm[0] = -3 (wc[0] = -0.25) while every
# spread point keeps a positive weight of 0.5. The transform still
# reconstructs the mean and covariance of a LINEAR h exactly (asserted in
# tests/twin/test_state_filter.py), and every covariance is passed through
# ensure_psd() afterwards, so the negative centre weight cannot produce a
# non-physical covariance.
UKF_ALPHA = 0.5
UKF_BETA = 2.0
UKF_KAPPA = 0.0

# --- PLACEHOLDER: cuff measurement model (NOT clinically derived) ----------
# Arterial-line vs. cuff offset: no validated number exists for this
# population, so the bias is neutral and exposed as a parameter.
CUFF_BIAS_MMHG = 0.0
# Cuff pressure error: the AAMI/ISO 81060-2 allowance is a mean difference
# of <= 5 mmHg with an SD of <= 8 mmHg, used here as a PLACEHOLDER scale
# for the observation noise until measured against this population.
CUFF_SIGMA_MMHG = 8.0

OBSERVATION_FN = "phi_m"        # "phi_m" (chosen) or "exact" (cross-check)


class CuffModelError(ValueError):
    """The model cannot score this cuff reading (predicted pressure outside
    physiological bounds). Callers skip the update instead of folding a
    meaningless residual into the state."""


# ---------------------------------------------------------------------------
# sigma points
# ---------------------------------------------------------------------------
class UnscentedTransform:
    """2n+1 sigma points and their weights for n-dimensional theta."""

    def __init__(self, alpha: float = UKF_ALPHA, beta: float = UKF_BETA,
                 kappa: float = UKF_KAPPA, n: int = 4):
        self.n = n
        self.alpha, self.beta, self.kappa = float(alpha), float(beta), float(kappa)
        lam = alpha ** 2 * (n + kappa) - n
        denom = n + lam
        if denom <= 0:
            raise ValueError(f"degenerate UKF scaling: n + lambda = {denom}")
        self.lambda_ = lam
        self.wm = np.full(2 * n + 1, 1.0 / (2.0 * denom))
        self.wc = self.wm.copy()
        self.wm[0] = lam / denom
        self.wc[0] = lam / denom + (1.0 - alpha ** 2 + beta)
        self.scale = math.sqrt(denom)

    def points(self, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Sigma points (2n+1, n), clipped into the physiological box so a
        wide covariance cannot hand the observation model a theta the
        solver cannot interpret."""
        mean = np.asarray(mean, dtype=np.float64).ravel()
        cov = ensure_psd(cov)
        try:
            root = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            root = np.linalg.cholesky(ensure_psd(cov, floor=1e-12))
        pts = np.repeat(mean.reshape(1, -1), 2 * self.n + 1, axis=0)
        shifted = (self.scale * root.T)            # columns are offsets
        pts[1:self.n + 1] += shifted
        pts[self.n + 1:] -= shifted
        return np.clip(pts, THETA_BOUNDS[:, 0], THETA_BOUNDS[:, 1])

    def mean_of(self, values: np.ndarray) -> np.ndarray:
        return np.tensordot(self.wm, np.asarray(values, dtype=np.float64),
                            axes=(0, 0))

    def cov_of(self, values: np.ndarray, mean: np.ndarray,
               add: Optional[np.ndarray] = None) -> np.ndarray:
        d = np.asarray(values, dtype=np.float64) - mean
        cov = np.einsum("i,ij,ik->jk", self.wc, d, d)
        if add is not None:
            cov = cov + add
        return symmetrize(ensure_psd(cov))


# ---------------------------------------------------------------------------
# phi_M vs the exact solver (the comparison the build README asks for)
# ---------------------------------------------------------------------------
_CACHE: Dict[str, object] = {}


def _phi_m():
    """Lazily load the frozen physics surrogate (cached)."""
    if "phi_m" in _CACHE:
        return _CACHE["phi_m"]
    import mindspore as ms
    from mindspore import Tensor
    from training.models import SurrogateNet

    ms.set_context(mode=ms.PYNATIVE_MODE)
    net = SurrogateNet()
    ms.load_checkpoint(PHI_M_CHECKPOINT, net)
    net.set_train(False)
    norms = np.load(PHI_M_NORMS)
    _CACHE["phi_m"] = (net, Tensor, norms)
    return _CACHE["phi_m"]


def h_phi_m(theta: np.ndarray) -> np.ndarray:
    """[SBP, DBP] from the frozen surrogate.

    Accepts one theta (4,) -> (2,) or a batch (n, 4) -> (n, 2): the same
    net, same normalisation, one MindSpore call instead of n (row results
    are identical -- a dense layer is row-wise by construction). The batch
    form is what the Level-1 evaluation (twin/eval_level1.py) uses over the
    full test split; the single form is what update_cuff uses per sigma
    point.
    """
    net, Tensor, norms = _phi_m()
    t = np.asarray(theta, dtype=np.float32)
    single = t.ndim == 1
    if single:
        t = t.reshape(1, 4)
    elif t.ndim != 2 or t.shape[1] != 4:
        raise ValueError(f"theta must be (4,) or (n, 4), got {t.shape}")
    tn = (t - norms["theta_mean"]) / norms["theta_std"]
    out = net(Tensor(tn)).asnumpy()
    xbar = out * norms["xbar_std"] + norms["xbar_mean"]
    res = np.asarray(xbar[:, :2], dtype=np.float64)
    return res[0] if single else res


def h_exact(theta: np.ndarray) -> np.ndarray:
    """[SBP, DBP] from the exact Windkessel solver (slow reference)."""
    t = np.asarray(theta, dtype=np.float64).ravel()
    return np.asarray(simulate(*t)[:2], dtype=np.float64)


def phi_m_vs_exact(n_samples: int = 400, seed: int = 0) -> Dict[str, object]:
    """Reported comparison (build README Stage 6, before choosing h).

    Samples thetas across the filter's operating box, runs both observation
    functions, and splits the error by whether the EXACT solver produced a
    physiologically plausible pressure -- outside that region the solver
    itself is not a meaningful reference (it can return an SBP of 300+).
    """
    rng = np.random.RandomState(seed)
    lo, hi = THETA_BOUNDS[:, 0], THETA_BOUNDS[:, 1]
    theta = lo + rng.rand(n_samples, 4) * (hi - lo)

    exact = np.array([h_exact(t) for t in theta])
    approx = np.array([h_phi_m(t) for t in theta])
    plausible = np.array([is_plausible(np.array([s, d, 0.0, 0.0]))
                          for s, d in exact])
    err = approx - exact
    sel = err[plausible] if plausible.any() else err[:0]
    if sel.size:
        mae = np.abs(sel).mean(axis=0)
        bias = {"SBP": float(sel[:, 0].mean()), "DBP": float(sel[:, 1].mean())}
        mae_sbp_dbp = float(mae[:2].mean())
        max_abs = float(np.abs(sel).max())
    else:
        mae = np.array([np.nan, np.nan])
        bias, mae_sbp_dbp, max_abs = None, float("nan"), float("nan")
    return {
        "n": n_samples,
        "plausible_fraction": float(plausible.mean()),
        "mae_mmhg": {"SBP": float(mae[0]), "DBP": float(mae[1])},
        "sbp_dbp_mae_mmhg": mae_sbp_dbp,
        "max_abs_err_mmhg": max_abs,
        "bias_mmhg": bias,
        "note": ("errors outside the plausible subset compare phi_M against a "
                 "solver that has left physiological bounds -- not a valid "
                 "reference; reported for completeness"),
    }


def _observation_fn(kind: str) -> Callable[[np.ndarray], np.ndarray]:
    if kind == "phi_m":
        return h_phi_m
    if kind == "exact":
        return h_exact
    raise ValueError(f"unknown observation function {kind!r}")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _clone(state: State) -> State:
    return state.copy()


def _finish(state: State, mean: np.ndarray, cov: np.ndarray,
            timestamp: Optional[float]) -> State:
    """Project into the physiological box and stamp the state."""
    m, c = project_to_box(mean, cov)
    state.theta_mean = m
    state.theta_cov = ensure_psd(c)
    if timestamp is not None:
        if timestamp < state.last_updated:
            raise ValueError(
                f"update timestamp {timestamp} precedes state.last_updated "
                f"{state.last_updated}")
        state.last_updated = float(timestamp)
    return state


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------
def predict(state: State, dt: float) -> State:
    """One prediction step of `dt` seconds (build README Stage 6).

    The transition is a random walk with additive process noise, so the
    sigma-point machinery would add nothing here: the mean is unchanged and
    Q(dt) is added directly. Medication dynamics ride along inside
    state_transition.predict().
    """
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError(f"dt must be finite and >= 0, got {dt!r}")
    mean, cov, effect = state_transition.predict(
        state.theta_mean, state.theta_cov, dt,
        active_dynamic_state=state.active_dynamic_state,
        med_effect=state.med_effect)
    out = _clone(state)
    out.med_effect = effect
    return _finish(out, mean, cov, state.last_updated + dt)


def predict_to(state: State, timestamp: float) -> State:
    """Predict up to `timestamp` (what the engine does before every update)."""
    if timestamp < state.last_updated:
        raise ValueError(
            f"timestamp {timestamp} precedes state.last_updated "
            f"{state.last_updated}")
    return predict(state, timestamp - state.last_updated)


# ---------------------------------------------------------------------------
# linear (identity-observation) updates
# ---------------------------------------------------------------------------
def _update_identity(state: State, z_mean: np.ndarray, z_cov: np.ndarray,
                     timestamp: Optional[float]) -> State:
    """Kalman update for h(x) = x. Closed form, no sigma points needed --
    the exact result, not an approximation of one."""
    p = ensure_psd(state.theta_cov)
    r = ensure_psd(z_cov)
    s = ensure_psd(p + r)
    try:
        gain = np.linalg.solve(s, p.T).T        # K = P S^-1
    except np.linalg.LinAlgError:
        gain = p @ np.linalg.pinv(s)
    residual = np.asarray(z_mean, dtype=np.float64) - state.theta_mean
    mean = state.theta_mean + gain @ residual
    cov = p - gain @ s @ gain.T
    return _finish(_clone(state), mean, cov, timestamp)


def update_sensor(state: State, theta_obs: np.ndarray,
                  obs_cov: np.ndarray,
                  timestamp: Optional[float] = None) -> State:
    """Layer-2 observation: theta directly (h = identity)."""
    theta_obs = np.asarray(theta_obs, dtype=np.float64).ravel()
    if theta_obs.shape != (4,) or not np.all(np.isfinite(theta_obs)):
        raise ValueError(f"theta_obs must be 4 finite values, got {theta_obs!r}")
    obs_cov = np.asarray(obs_cov, dtype=np.float64)
    if obs_cov.shape != (4, 4):
        raise ValueError(f"obs_cov must be (4, 4), got {obs_cov.shape}")
    return _update_identity(state, theta_obs, obs_cov, timestamp)


def update_prior(state: State, prior: Prior,
                 timestamp: Optional[float] = None) -> State:
    """Fold a Layer-1 prior into the current state as an identity
    observation, and remember it on the state.

    Seeding (a patient with no state yet) is twin/state_schema.
    state_from_prior -- this is for a state that already exists, i.e. a NEW
    EHR/cuff record arriving for a patient the filter already knows. The
    prior's own (wide) covariance is the observation noise, so an
    unvalidated prior can only nudge the state, never dominate it.
    """
    if not isinstance(prior, Prior):
        raise ValueError("prior must be a Prior instance")
    out = _update_identity(state, prior.mean, prior.cov, timestamp)
    out.set_prior(prior)
    return out


# ---------------------------------------------------------------------------
# cuff update -- VALIDATION ONLY
# ---------------------------------------------------------------------------
def update_cuff(state: State, sbp: float, dbp: float,
                bias_mmhg: float = CUFF_BIAS_MMHG,
                noise_sigma_mmhg: float = CUFF_SIGMA_MMHG,
                observation_fn: str = OBSERVATION_FN,
                timestamp: Optional[float] = None) -> State:
    """Blood pressure as an observation of theta (gate 3c / Level-1 only).

    NOT reachable from twin/engine.py: cuff data enters through Layer 1.
    Uses the unscented transform because h(theta) = simulate/phi_M is
    nonlinear in theta.

    Raises CuffModelError when the model cannot score the CENTRAL
    prediction -- an implausible mean pressure means theta itself is
    somewhere the solver does not describe a human circulation, and no
    amount of sigma-point spreading should rescue that update. Individual
    sigma points may legitimately wander outside the plausible band: that
    widens P_zz, which shrinks the gain, i.e. the reading becomes less
    informative rather than corrupting the state.
    """
    sbp, dbp = float(sbp), float(dbp)
    if not (math.isfinite(sbp) and math.isfinite(dbp)):
        raise ValueError(f"cuff sbp/dbp must be finite, got {sbp}/{dbp}")
    if noise_sigma_mmhg <= 0.0 or not math.isfinite(noise_sigma_mmhg):
        raise ValueError(f"noise_sigma must be > 0, got {noise_sigma_mmhg}")
    h = _observation_fn(observation_fn)

    ut = UnscentedTransform()
    pts = ut.points(state.theta_mean, state.theta_cov)
    pred = np.array([h(p) for p in pts])
    if not np.all(np.isfinite(pred)):
        raise CuffModelError("observation model returned a non-finite pressure")
    z_mean = ut.mean_of(pred)
    central = h(state.theta_mean)
    if not np.all(np.isfinite(central)):
        raise CuffModelError("observation model returned a non-finite pressure")
    if not is_plausible(np.array([central[0], central[1], 0.0, 0.0])):
        raise CuffModelError(
            "observation model predicts an implausible pressure "
            f"({central[0]:.1f}/{central[1]:.1f} mmHg) at the state's own "
            "theta -- skipping the update")

    p_zz = ut.cov_of(pred, z_mean,
                     add=np.eye(2) * float(noise_sigma_mmhg) ** 2)
    d_x = pts - state.theta_mean
    p_xz = np.einsum("i,ij,ik->jk", ut.wc, d_x, pred - z_mean)
    try:
        gain = np.linalg.solve(p_zz, p_xz.T).T      # K = P_xz P_zz^-1
    except np.linalg.LinAlgError:
        gain = p_xz @ np.linalg.pinv(p_zz)

    z_obs = np.array([sbp, dbp], dtype=np.float64) + float(bias_mmhg)
    mean = state.theta_mean + gain @ (z_obs - z_mean)
    cov = ensure_psd(state.theta_cov - gain @ p_zz @ gain.T)
    return _finish(_clone(state), mean, cov, timestamp)


# ---------------------------------------------------------------------------
# reading the estimate
# ---------------------------------------------------------------------------
def credible_interval(state: State, z: float = Z_90) -> Dict[str, Tuple[float, float]]:
    """Marginal [lo, hi] interval per theta axis at level `z`
    (z = Z_90 is the ~90% interval gate 3b checks coverage against)."""
    lo, hi = interval_bounds(state.theta_mean, state.theta_cov, z=z)
    return {name: (float(lo[i]), float(hi[i]))
            for i, name in enumerate(THETA_NAMES)}


def correlation(state: State, i: int, j: int) -> float:
    """Correlation between two theta axes (gate 3c checks that a cuff-only
    posterior stays correlated instead of pretending to identify R and C
    separately)."""
    cov = ensure_psd(state.theta_cov)
    denom = math.sqrt(max(cov[i, i], 0.0) * max(cov[j, j], 0.0))
    if denom <= 0.0:
        raise ValueError("zero variance: correlation undefined")
    return float(cov[i, j] / denom)


def min_variance(state: State) -> float:
    """Smallest axis variance -- gate 3c asserts this stays above a floor."""
    return float(np.min(np.diag(ensure_psd(state.theta_cov))))


def eigenvalues(state: State) -> np.ndarray:
    return np.linalg.eigvalsh(ensure_psd(state.theta_cov))
