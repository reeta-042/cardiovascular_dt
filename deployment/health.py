"""Dependency and artifact health reporting."""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import urllib.error
import urllib.request

from deployment.artifact_loader import ARTIFACTS
from deployment.config import settings

_REQUIRED = ("fastapi", "pydantic", "numpy", "mindspore", "pytesseract",
             "easyocr", "fitz", "pandas", "scipy", "sklearn")
_SLIM_REQUIRED = ("fastapi", "pydantic", "numpy", "pandas", "scipy", "sklearn")
_SLIM_OPTIONAL = ("mindspore", "pytesseract", "easyocr", "fitz")

# Artifacts the serving path actually needs. The exact solver remains the
# pressure bridge; CardioSynx supplies the prior-aware theta estimate.
_SERVING_ARTIFACTS = ("sensor_backbone", "cardiosynx", "feature_stats")
_SLIM_SERVING_ARTIFACTS = ("sensor_weights", "cardiosynx_weights", "feature_stats")


def _is_slim_mode() -> bool:
    env_val = os.environ.get("CARDIOTWIN_SLIM_MODE", "").strip().lower()
    if env_val in {"1", "true", "yes", "on"}:
        return True
    return bool(settings.slim_mode)


def _module_status(name: str) -> dict:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "version": getattr(mod, "__version__", "unknown")}


_ARTIFACT_CACHE: dict = {}


def _artifact_load_status(name: str, artifact) -> dict:
    """`describe()` plus a real parse, so a zero-byte/corrupt file is caught.

    Cached by (path, mtime, size): parsing a MindSpore checkpoint on every
    `/health` poll would make the liveness probe needlessly slow.
    """
    out = artifact.describe()
    if not out["present"]:
        out.update(ok=False, error="artifact missing")
        return out
    try:
        stat = artifact.path.stat()
        key = (str(artifact.path), stat.st_mtime_ns, stat.st_size)
        if key in _ARTIFACT_CACHE:
            return dict(_ARTIFACT_CACHE[key])
    except OSError:
        key = None
    try:
        if artifact.kind == "npz":
            import numpy as np
            with np.load(artifact.path, allow_pickle=False) as data:
                if not data.files:
                    raise ValueError("empty npz archive")
                out["keys"] = list(data.files)
        elif artifact.kind == "mindspore_checkpoint":
            import mindspore as ms
            params = ms.load_checkpoint(str(artifact.path))
            if not params:
                raise ValueError("empty checkpoint")
            out["parameter_count"] = len(params)
        out["ok"] = True
    except Exception as exc:  # pragma: no cover - environment dependent
        out.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    if key is not None:
        _ARTIFACT_CACHE[key] = dict(out)
    return out


def liveness_status() -> dict:
    """Return a dependency-free process liveness response."""
    return {"status": "ok", "service": "cardiotwin-api"}


def readiness_status() -> dict:
    """Return readiness plus the detailed dependency status that decided it."""
    status = component_status()
    ready = bool(status.get("ready", status["status"] == "ok"))
    return {
        "status": "ready" if ready else "not_ready",
        "ready": ready,
        "degraded": status["status"] == "degraded",
        "api": status["api"],
        "components": status["components"],
        "artifacts": status["artifacts"],
        "validation_status": status["validation_status"],
    }


def _database_status() -> dict:
    """Verify the configured database connection and migrated schema."""
    if not settings.database_url:
        return {"ok": True, "mode": "in_memory", "note": "development store"}
    try:
        from sqlalchemy import inspect, text

        from app.db import get_engine

        engine = get_engine()
        if not inspect(engine).has_table("patients"):
            return {"ok": False, "mode": "database",
                    "error": "schema missing; run alembic upgrade head"}
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"ok": True, "mode": "database"}
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"ok": False, "mode": "database",
                "error": f"{type(exc).__name__}: {exc}"}


def _ollama_status() -> dict:
    """Ollama is optional unless explicitly marked required by settings."""
    base = {
        "enabled": settings.ollama_enabled,
        "required": settings.ollama_required,
        "optional": not settings.ollama_required,
        "url": settings.ollama_url.rstrip("/"),
        "model": settings.ollama_model,
    }
    if not settings.ollama_enabled:
        return {**base, "ok": True, "mode": "disabled",
                "note": "deterministic fallback active"}
    url = base["url"]
    req = urllib.request.Request(url + "/api/tags", method="GET")
    try:
        with urllib.request.urlopen(
                req, timeout=min(5.0, settings.ollama_timeout_s)) as resp:
            payload = resp.read()
            status_code = resp.status
        import json
        data = json.loads(payload.decode("utf-8"))
        names = [str(item.get("name", "")) for item in data.get("models", [])]
        model = settings.ollama_model
        model_present = any(
            name == model or name.startswith(f"{model}:") for name in names)
        ok = 200 <= status_code < 300 and model_present
        return {
            **base,
            "ok": ok,
            "reachable": 200 <= status_code < 300,
            "model_present": model_present,
            "models": names,
        }
    except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
        return {**base, "ok": False, "reachable": False,
                "model_present": False,
                "error": f"{type(exc).__name__}: {exc}"}


def _llm_api_status() -> dict:
    """Hosted LLM API (Google Gemini Interactions API or OpenAI-compatible)."""
    provider_pref = (
        os.environ.get("LLM_PROVIDER") or settings.llm_provider or "auto"
    ).strip().lower()
    gemini_key = (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or settings.gemini_api_key
    )
    generic_key = (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("GROQ_API_KEY")
        or os.environ.get("QWEN_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or settings.llm_api_key
    )
    model_env = (os.environ.get("LLM_API_MODEL") or "").strip()
    use_gemini = (
        provider_pref == "gemini"
        or (
            provider_pref == "auto"
            and (
                bool(gemini_key and str(gemini_key).strip())
                or (
                    bool(generic_key and str(generic_key).strip())
                    and model_env.lower().startswith(("gemini-", "gemma-", "models/"))
                )
            )
        )
    )
    raw_enabled = os.environ.get("LLM_API_ENABLED")
    enabled = (
        raw_enabled.strip().lower() in ("1", "true", "yes", "on")
        if raw_enabled is not None else settings.llm_api_enabled
    )
    if use_gemini:
        key = gemini_key or generic_key
        configured = bool(key and str(key).strip())
        gemini_model = (
            os.environ.get("GEMINI_MODEL")
            or (model_env if (provider_pref == "gemini" or model_env.lower().startswith(("gemini-", "gemma-", "models/"))) else None)
            or settings.gemini_model
        )
        has_fallback = (
            provider_pref == "auto"
            and bool(generic_key and str(generic_key).strip())
            and str(generic_key).strip() != str(key or "").strip()
            and not model_env.lower().startswith(("gemini-", "gemma-", "models/"))
        )
        return {
            "ok": True,
            "provider": "gemini",
            "store": False,
            "sdk_installed": importlib.util.find_spec("google.genai") is not None,
            "enabled": bool(enabled and configured),
            "configured": configured,
            "required": False,
            "optional": True,
            "model": gemini_model,
            "fallback_provider": "openai_compatible" if has_fallback else None,
            "fallback_model": (model_env or settings.llm_api_model) if has_fallback else None,
            "note": (
                "gemini primary with openai_compatible fallback"
                if (enabled and configured and has_fallback)
                else ("active when Ollama is disabled"
                      if (enabled and configured) else "deterministic fallback active")
            ),
        }
    configured = bool(generic_key and str(generic_key).strip())
    return {
        "ok": True,
        "provider": "openai_compatible" if configured else "none",
        "enabled": bool(enabled and configured),
        "configured": configured,
        "required": False,
        "optional": True,
        "model": model_env or settings.llm_api_model,
        "base_url": (os.environ.get("LLM_API_URL") or settings.llm_api_url).rstrip("/"),
        "note": (
            "active when Ollama is disabled"
            if (enabled and configured) else "deterministic fallback active"
        ),
    }


def _notifications_status() -> dict:
    """Optional SMS/Push patient notification channel health."""
    provider = (os.environ.get("SMS_PROVIDER") or settings.sms_provider or "sandbox").strip().lower()
    sms_configured = (
        bool(os.environ.get("TWILIO_ACCOUNT_SID") or settings.twilio_account_sid)
        and bool(os.environ.get("TWILIO_AUTH_TOKEN") or settings.twilio_auth_token)
        if provider == "twilio"
        else bool(os.environ.get("SMS_API_KEY") or settings.sms_api_key)
    )
    return {
        "ok": True,
        "required": False,
        "optional": True,
        "sms_provider": provider,
        "sms_live": bool(provider != "sandbox" and sms_configured),
        "push": "expo_and_fcm" if (os.environ.get("FCM_SERVER_KEY") or settings.fcm_server_key) else "expo",
        "note": "live SMS configured" if (provider != "sandbox" and sms_configured) else "SMS running in sandbox log mode",
    }


def _object_store_status() -> dict:
    """Object storage is optional; raw retention skips when unavailable."""
    bucket = settings.object_store_bucket
    if not bucket:
        return {"ok": True, "enabled": False, "required": False,
                "note": "raw retention disabled"}
    try:
        import boto3
        from botocore.config import Config as BotoConfig

        client = boto3.client(
            "s3",
            endpoint_url=settings.object_store_endpoint,
            aws_access_key_id=settings.object_store_access_key,
            aws_secret_access_key=settings.object_store_secret_key,
            region_name=settings.object_store_region,
            config=BotoConfig(signature_version="s3v4",
                              s3={"addressing_style": "path"}),
            verify=settings.object_store_use_ssl,
        )
        client.head_bucket(Bucket=bucket)
        return {"ok": True, "enabled": True, "required": False,
                "bucket": bucket}
    except Exception as exc:  # noqa: BLE001 - health boundary
        return {"ok": False, "enabled": True, "required": False,
                "bucket": bucket,
                "error": f"{type(exc).__name__}: {exc}"}


def component_status() -> dict:
    slim = _is_slim_mode()
    if slim:
        components = {}
        for name in _SLIM_REQUIRED:
            components[name] = {**_module_status(name), "required": True}
        for name in _SLIM_OPTIONAL:
            spec_found = importlib.util.find_spec(name) is not None
            components[name] = {
                "ok": spec_found,
                "required": False,
                "optional": True,
                "note": "checked via find_spec without importing in slim mode",
            }
    else:
        components = {name: _module_status(name) for name in _REQUIRED}
    components["database"] = _database_status()
    components["ollama"] = _ollama_status()
    components["llm_api"] = _llm_api_status()
    components["notifications"] = _notifications_status()
    components["object_store"] = _object_store_status()
    tesseract = shutil.which("tesseract")
    components["tesseract_binary"] = {
        "ok": bool(tesseract), "path": tesseract, "required": not slim}
    try:
        import numpy as np

        if slim:
            components["easyocr_reader"] = {
                "ok": importlib.util.find_spec("easyocr") is not None,
                "required": False,
                "note": "skipped import in slim NumPy mode"}
        else:
            from ehr.ocr.easyocr_engine import EasyOcrEngine
            components["easyocr_reader"] = {
                "ok": EasyOcrEngine().available(),
                "required": True,
                "note": "reader is loaded lazily on first document"}
        components["numpy_pin"] = {
            "ok": np.__version__.startswith("1.26") or slim,
            "version": np.__version__,
            "requirement": (
                "numpy>=1.26 (slim NumPy serving)"
                if slim else "numpy==1.26.x (mindspore 2.9 ABI)")}
    except Exception as exc:  # pragma: no cover
        components["easyocr_reader"] = {
            "ok": False, "required": not slim,
            "error": f"{type(exc).__name__}: {exc}"}

    serving_keys = _SLIM_SERVING_ARTIFACTS if slim else _SERVING_ARTIFACTS
    artifacts = {}
    for name, art in ARTIFACTS.items():
        if slim and art.kind == "mindspore_checkpoint":
            desc = art.describe()
            desc.update(ok=True, skipped=True,
                        note="skipped in slim NumPy mode")
            artifacts[name] = desc
        else:
            artifacts[name] = _artifact_load_status(name, art)
    required_ok = all(artifacts[name]["ok"] for name in serving_keys)
    required_components_ok = all(
        component.get("ok", True)
        for component in components.values()
        if component.get("required", True))
    all_components_ok = all(
        component.get("ok", True)
        for component in components.values()
        if (not slim or component.get("required", True)))
    ready = required_components_ok and required_ok
    return {
        "status": "ok" if all_components_ok and required_ok else "degraded",
        "ready": ready,
        "mode": "slim_numpy" if slim else "full",
        "api": settings.describe(),
        "components": components,
        "artifacts": artifacts,
        "validation_status": {"deterministic": "True"},
    }
