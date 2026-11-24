"""Dependency and artifact health reporting."""

from __future__ import annotations

import importlib
import shutil
import urllib.error
import urllib.request

from deployment.artifact_loader import ARTIFACTS
from deployment.config import settings

_REQUIRED = ("fastapi", "pydantic", "numpy", "mindspore", "pytesseract",
             "easyocr", "fitz", "pandas", "scipy", "sklearn")

# Artifacts the serving path actually needs. The exact solver remains the
# pressure bridge; CardioSynx supplies the prior-aware theta estimate.
_SERVING_ARTIFACTS = ("sensor_backbone", "cardiosynx", "feature_stats")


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
    components = {name: _module_status(name) for name in _REQUIRED}
    components["database"] = _database_status()
    components["ollama"] = _ollama_status()
    components["object_store"] = _object_store_status()
    tesseract = shutil.which("tesseract")
    components["tesseract_binary"] = {
        "ok": bool(tesseract), "path": tesseract}
    try:
        import numpy as np

        from ehr.ocr.easyocr_engine import EasyOcrEngine
        components["easyocr_reader"] = {
            "ok": EasyOcrEngine().available(),
            "note": "reader is loaded lazily on first document"}
        components["numpy_pin"] = {
            "ok": np.__version__.startswith("1.26"),
            "version": np.__version__,
            "requirement": "numpy==1.26.x (mindspore 2.9 ABI)"}
    except Exception as exc:  # pragma: no cover
        components["easyocr_reader"] = {
            "ok": False, "error": f"{type(exc).__name__}: {exc}"}

    artifacts = {name: _artifact_load_status(name, art)
                 for name, art in ARTIFACTS.items()}
    required_ok = all(artifacts[name]["ok"] for name in _SERVING_ARTIFACTS)
    required_components_ok = all(
        component.get("ok", True)
        for component in components.values()
        if component.get("required", True))
    all_components_ok = all(component.get("ok", True)
                            for component in components.values())
    ready = required_components_ok and required_ok
    return {
        "status": "ok" if all_components_ok and required_ok else "degraded",
        "ready": ready,
        "api": settings.describe(),
        "components": components,
        "artifacts": artifacts,
        "validation_status": {"deterministic": "True"},
    }
