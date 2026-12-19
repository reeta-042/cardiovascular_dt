"""
twin/sensor_observation.py -- Layer 2: ECG+PPG window -> theta observation.

    window -> zerod_scripts/extract_features.py (12 features)
           -> deploy_feature_stats.npz normalisation
           -> zerod_scripts/train_with_features.FeatureBackbone
           -> theta_obs = [R, C, HR, SV] + observation covariance

ONE implementation, used unmodified by the cloud (Layer 2 into Layer 3) and
by the edge fast path (Layer 5). It is never forked or re-implemented --
if the edge needs a different model, it gets a different checkpoint, not a
different code path.

OBSERVATION COVARIANCE (build README Stage 4)
Fixed diagonal, calibrated once from residuals on data already in the repo:
  * HR   -- residual against the *measured* R-peak heart rate on the real
            validation split (real data, real ground truth).
  * R, C, SV -- residual against `theta_true` on synthetic_wave_features.npz.
            These three have NO ground truth anywhere in this repo, so the
            numbers are PLACEHOLDER-quality: they say how wrong the backbone
            is on simulated patients, not on real ones. Recomputing them on
            Level-1/2 data is listed as future work in EVENT_TWIN_CHANGES.md.
Widened at call time by PTT strength via twin.uncertainty.weak_signal_scale,
so a window with no detectable pulse transit is trusted less, not equally.

MindSpore is imported lazily (only when a forward pass actually happens) so
that importing this module -- or unit-testing its covariance math -- stays
cheap and CPU-only.
"""

from __future__ import annotations

import importlib.util
import math
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from sensor.feature_extraction import (
    FEATURE_NAMES,
    extract_features_with_quality,
)
from twin.state_schema import MIN_WINDOW_SECONDS
from twin.uncertainty import THETA_BOUNDS, ensure_psd, weak_signal_scale

DEFAULT_FS = 125.0
PTT_STRENGTH_INDEX = FEATURE_NAMES.index("PTT_strength")
N_FEATURES = len(FEATURE_NAMES)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.environ.get("CARDIOTWIN_MODEL_DIR") or _ROOT
_DATA_DIR = os.environ.get("CARDIOTWIN_DATA_DIR") or _ROOT
CHECKPOINT_PATH = os.path.join(_MODEL_DIR, "cardiosynx_sensor.ckpt")
CARDIOSYNX_CHECKPOINT_PATH = os.path.join(_MODEL_DIR, "cardiosynx.ckpt")
BACKBONE_WEIGHTS_PATH = os.path.join(_MODEL_DIR, "cardiosynx_sensor_weights.npz")
CARDIOSYNX_WEIGHTS_PATH = os.path.join(_MODEL_DIR, "cardiosynx_weights.npz")
FEATURE_STATS_PATH = os.path.join(_MODEL_DIR, "deploy_feature_stats.npz")
VAL_FEATURES_PATH = os.path.join(
    _DATA_DIR, "cardiotwin_population_data", "val_features.npz")
SYNTH_FEATURES_PATH = os.path.join(_DATA_DIR, "synthetic_wave_features.npz")

# Safety floor: a residual variance is never trusted below this fraction of
# the physiological span (a near-zero residual would make the filter believe
# the backbone is exact). The calibrated values are far above it today.
MIN_SIGMA_FRAC = 0.02

AXES = ("R", "C", "HR", "SV")
_SPANS = THETA_BOUNDS[:, 1] - THETA_BOUNDS[:, 0]

# Precomputed with calibrate() using the serving checkpoint. The source
# datasets are for offline calibration and tests, not runtime inference.
_DEPLOYED_VARIANCES = {
    "HR": 20.909024100751186,
    "R": 0.157317052449849,
    "C": 0.02943283245645013,
    "SV": 1377.8492898138882,
}

_CACHE: Dict[str, Any] = {}


class ObservationError(ValueError):
    """The window cannot produce a usable observation (bad input, no
    finite features). The engine records the window as low quality and
    skips the update rather than feeding garbage into the filter."""


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
_WEIGHT_KEYS = (
    "net.0.weight",
    "net.0.bias",
    "net.2.weight",
    "net.2.bias",
    "net.3.weight",
    "net.3.bias",
)


def _use_numpy_backend(npz_path: str) -> bool:
    """Use pure-NumPy weights when configured or when MindSpore is absent."""
    backend = os.environ.get("CARDIOTWIN_INFERENCE_BACKEND", "").strip().lower()
    if backend == "numpy":
        return True
    if backend == "mindspore":
        return False
    slim = os.environ.get("CARDIOTWIN_SLIM_MODE", "").strip().lower() in {
        "1", "true", "yes", "on"}
    if slim and os.path.exists(npz_path):
        return True
    return importlib.util.find_spec("mindspore") is None and os.path.exists(npz_path)


def _load_npz_mlp(cache_key: str, npz_path: str) -> Dict[str, np.ndarray]:
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    if not os.path.exists(npz_path):
        raise ObservationError(f"missing exported weight archive: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as archive:
        weights = {k: np.asarray(archive[k], dtype=np.float32)
                   for k in _WEIGHT_KEYS}
    _CACHE[cache_key] = weights
    return weights


def _numpy_mlp_forward(x: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    h = np.tanh(x32 @ weights["net.0.weight"].T + weights["net.0.bias"])
    h = np.tanh(h @ weights["net.2.weight"].T + weights["net.2.bias"])
    logits = np.clip(h @ weights["net.3.weight"].T + weights["net.3.bias"], -60.0, 60.0)
    raw = (1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
    return THETA_BOUNDS[:, 0] + raw * _SPANS


def _backbone():
    """Lazily import MindSpore, build FeatureBackbone, load the shipped
    checkpoint, switch to eval mode. Cached."""
    if "backbone" in _CACHE:
        return _CACHE["backbone"]
    import mindspore as ms
    from mindspore import Tensor  # noqa: F401  (kept for parity with training)
    from training.models import FeatureBackbone

    ms.set_context(mode=ms.PYNATIVE_MODE)
    backbone = FeatureBackbone(dropout=0.0)
    ms.load_checkpoint(CHECKPOINT_PATH, backbone)
    backbone.set_train(False)
    _CACHE["backbone"] = backbone
    return backbone

def _feature_stats() -> Tuple[np.ndarray, np.ndarray]:
    """Normalisation stats (train-split mean/std) used by the shipped
    checkpoint. Cached."""
    if "stats" not in _CACHE:
        stats = np.load(FEATURE_STATS_PATH)
        mean = np.asarray(stats["mean"], dtype=np.float64)
        std = np.asarray(stats["std"], dtype=np.float64)
        if mean.shape != (N_FEATURES,) or std.shape != (N_FEATURES,):
            raise ObservationError(
                f"feature stats have shape {mean.shape}/{std.shape}, "
                f"expected ({N_FEATURES},)")
        _CACHE["stats"] = (mean, std)
    return _CACHE["stats"]


def calibrate() -> Dict[str, float]:
    """Offline residual variance calculation per theta axis.

    HR uses the real validation split (measured heart rate as truth);
    R/C/SV use synthetic waveforms (the only theta ground truth available).
    This supports model-development checks; serving uses the precomputed
    `_DEPLOYED_VARIANCES` and does not load either dataset.
    """
    def theta_residuals(feature_file: str, truth_key: str) -> np.ndarray:
        data = np.load(feature_file)
        feats = np.asarray(data["features"], dtype=np.float64)
        truth = np.asarray(data[truth_key], dtype=np.float64)
        if truth.ndim == 1:
            truth = truth.reshape(-1, 1)
        return features_to_theta(feats) - truth

    # HR: real validation split against the measured R-peak heart rate.
    hr_res = theta_residuals(VAL_FEATURES_PATH, "hr")[:, 2]

    # R, C, SV: synthetic split against its known generating theta.
    theta_res = theta_residuals(SYNTH_FEATURES_PATH, "theta_true")

    variances = {
        "HR": float(np.mean(hr_res ** 2)),
        "R": float(np.mean(theta_res[:, 0] ** 2)),
        "C": float(np.mean(theta_res[:, 1] ** 2)),
        "SV": float(np.mean(theta_res[:, 3] ** 2)),
    }
    for axis, var in variances.items():
        if not math.isfinite(var) or var <= 0.0:
            raise ObservationError(
                f"degenerate calibration variance for {axis}: {var}")
        # never below MIN_SIGMA_FRAC of the axis span
        floor = (MIN_SIGMA_FRAC * _SPANS[AXES.index(axis)]) ** 2
        variances[axis] = max(var, floor)
    return dict(variances)


def calibrated_variances() -> Dict[str, float]:
    """Precomputed uncertainty variances used during runtime inference."""
    return dict(_DEPLOYED_VARIANCES)


def observation_covariance(strength: float = 1.0,
                           variances: Optional[Dict[str, float]] = None
                           ) -> np.ndarray:
    """Diagonal observation covariance, widened for weak signal quality.

    `strength` is the PTT strength in [0, 1] from the extracted features;
    it scales SIGMA (not variance), so strength 0 widens sigma by 1+K.
    Pure function -- unit-testable without waveforms or MindSpore.
    """
    var = variances or calibrated_variances()
    sigmas = np.array([math.sqrt(var[a]) for a in AXES], dtype=np.float64)
    scale = weak_signal_scale(strength)
    return ensure_psd(np.diag((sigmas * scale) ** 2))


# ---------------------------------------------------------------------------
# forward pass
# ---------------------------------------------------------------------------
def features_to_theta(features: Sequence[float]) -> np.ndarray:
    """Normalised 12-feature vector(s) -> theta = [R, C, HR, SV].

    Accepts one feature vector (returns shape (4,)) or a batch of them
    (returns shape (n, 4)). The single canonical backbone path: observe(),
    calibration and the Level-1 evaluation all go through here, so there is
    no way to evaluate a differently normalised model than the one that runs
    in production.
    """
    x = np.asarray(features, dtype=np.float64)
    single = x.ndim == 1
    if single:
        x = x.reshape(1, -1)
    if x.ndim != 2 or x.shape[1] != N_FEATURES:
        raise ObservationError(
            f"expected (n, {N_FEATURES}) features, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ObservationError("features contain NaN/Inf")
    mean, std = _feature_stats()
    xn = np.clip((x - mean) / std, -5.0, 5.0)

    if _use_numpy_backend(BACKBONE_WEIGHTS_PATH):
        weights = _load_npz_mlp("backbone_npz", BACKBONE_WEIGHTS_PATH)
        theta = _numpy_mlp_forward(xn, weights)
    else:
        import mindspore as ms
        from mindspore import Tensor

        backbone = _backbone()
        out = backbone(Tensor(xn.astype(np.float32), ms.float32))
        theta = np.asarray(out.asnumpy(), dtype=np.float64)
    if theta.shape != x.shape[:1] + (4,) or not np.all(np.isfinite(theta)):
        raise ObservationError(f"backbone returned a bad theta: {theta!r}")
    # the backbone maps through a sigmoid into the physiological ranges by
    # construction; clip only to absorb float32 round-off at the walls.
    theta = np.clip(theta, THETA_BOUNDS[:, 0], THETA_BOUNDS[:, 1])
    return theta[0] if single else theta


def _cardiosynx_backbone():
    """Load the paired ECG/PPG + EHR prior model lazily."""
    if "cardiosynx" in _CACHE:
        return _CACHE["cardiosynx"]
    import mindspore as ms
    from training.models import PriorAwareFeatureBackbone

    ms.set_context(mode=ms.PYNATIVE_MODE)
    backbone = PriorAwareFeatureBackbone(dropout=0.0)
    ms.load_checkpoint(CARDIOSYNX_CHECKPOINT_PATH, backbone)
    backbone.set_train(False)
    _CACHE["cardiosynx"] = backbone
    return backbone


def features_and_prior_to_theta(
        features: Sequence[float], prior_mean: Sequence[float],
        prior_cov: Sequence[Sequence[float]],
        prior_quality: float) -> np.ndarray:
    """Predict theta with the paired CardioSynx model.

    The model consumes normalized sensor features plus the EHR prior mean,
    marginal standard deviations, and quality. Its covariance is supplied by
    the Bayesian fusion layer because this checkpoint predicts a point theta.
    """
    x = np.asarray(features, dtype=np.float64).reshape(1, -1)
    mean = np.asarray(prior_mean, dtype=np.float64).reshape(-1)
    cov = np.asarray(prior_cov, dtype=np.float64)
    if x.shape != (1, N_FEATURES):
        raise ObservationError(
            f"expected ({N_FEATURES},) features, got shape {x.shape}")
    if mean.shape != (4,) or cov.shape != (4, 4):
        raise ObservationError("prior must contain mean (4,) and covariance (4, 4)")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(mean)) and
            np.all(np.isfinite(cov)) and math.isfinite(float(prior_quality))):
        raise ObservationError("features or prior contain NaN/Inf")

    feature_mean, feature_std = _feature_stats()
    feature_norm = np.clip((x - feature_mean) / feature_std, -5.0, 5.0)
    mean_unit = (mean - THETA_BOUNDS[:, 0]) / _SPANS
    sigma_unit = np.sqrt(np.maximum(np.diag(cov), 0.0)) / _SPANS
    prior_quality = float(np.clip(prior_quality, 0.0, 1.0))
    model_input = np.concatenate(
        [feature_norm, mean_unit.reshape(1, 4),
         sigma_unit.reshape(1, 4),
         np.array([[prior_quality]], dtype=np.float64)],
        axis=1,
    )

    if _use_numpy_backend(CARDIOSYNX_WEIGHTS_PATH):
        weights = _load_npz_mlp("cardiosynx_npz", CARDIOSYNX_WEIGHTS_PATH)
        theta = _numpy_mlp_forward(model_input, weights)
    else:
        import mindspore as ms
        from mindspore import Tensor

        theta = np.asarray(
            _cardiosynx_backbone()(Tensor(model_input.astype(np.float32),
                                          ms.float32)).asnumpy(),
            dtype=np.float64,
        )
    if theta.shape != (1, 4) or not np.all(np.isfinite(theta)):
        raise ObservationError(f"CardioSynx returned a bad theta: {theta!r}")
    return np.clip(theta[0], THETA_BOUNDS[:, 0], THETA_BOUNDS[:, 1])


def observe(ecg: np.ndarray, ppg: np.ndarray, fs: float = DEFAULT_FS,
            return_quality: bool = False
            ) -> Tuple[np.ndarray, np.ndarray]:
    """One sensor window -> (theta_obs, observation_covariance).

    `return_quality=True` additionally returns the window's bounded quality
    in [0, 1], which callers record on the event for audit. Same code path
    either way -- there is no second implementation to drift.

    Quality is the saturating PTT-SNR map combined with beat coverage and
    rhythm regularity (see sensor.feature_extraction), not the raw unbounded
    strength clipped at 1. Use `observe_details` for the fallback flags.

    Raises ObservationError when the window cannot be trusted; callers
    (twin/engine.py) record that as low window quality and skip the update.
    """
    theta, cov, info = observe_details(ecg, ppg, fs=fs)
    if return_quality:
        return theta, cov, float(info["quality"])
    return theta, cov


def observe_details(ecg: np.ndarray, ppg: np.ndarray, fs: float = DEFAULT_FS
                    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Observe plus full quality provenance (bounded quality + flags)."""
    ecg = np.asarray(ecg, dtype=np.float64).ravel()
    ppg = np.asarray(ppg, dtype=np.float64).ravel()
    if ecg.size != ppg.size:
        raise ObservationError(
            f"ecg/ppg length mismatch: {ecg.size} vs {ppg.size}")
    if not (0.0 < float(fs)):
        raise ObservationError(f"fs must be positive, got {fs!r}")
    min_samples = max(8, int(round(MIN_WINDOW_SECONDS * float(fs))))
    if ecg.size < min_samples:
        raise ObservationError(
            f"window too short: {ecg.size} samples < {min_samples}")
    if not (np.all(np.isfinite(ecg)) and np.all(np.isfinite(ppg))):
        raise ObservationError("ecg/ppg contain NaN/Inf")
    if np.ptp(ecg) == 0 or np.ptp(ppg) == 0:
        raise ObservationError("Flat ECG or PPG. Check contact and repeat the recording.")

    try:
        features, info = extract_features_with_quality(ecg, ppg, fs=float(fs))
    except Exception as exc:  # feature extraction is best-effort
        raise ObservationError(f"feature extraction failed: {exc}") from exc

    if info["hr_fallback"] or info["ptt_fallback"] or not info["quality"] > 0:
        raise ObservationError("Insufficient paired beats. Check contact and repeat the recording.")
    theta = features_to_theta(features)
    cov = observation_covariance(float(info["quality"]))
    return theta, cov, info
