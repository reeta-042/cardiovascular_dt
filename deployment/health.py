"""Dependency and artifact health reporting."""

from __future__ import annotations

import importlib
import shutil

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


def component_status() -> dict:
    components = {name: _module_status(name) for name in _REQUIRED}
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
    ok = all(c.get("ok") for c in components.values()) and required_ok
    return {
        "status": "ok" if ok else "degraded",
        "api": settings.describe(),
        "components": components,
        "artifacts": artifacts,
        "validation_status": {"deterministic": "True"},
    }
