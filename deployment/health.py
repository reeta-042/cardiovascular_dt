"""Dependency and artifact health reporting."""

from __future__ import annotations

import importlib
import shutil

from deployment.artifact_loader import ARTIFACTS
from deployment.config import settings

_REQUIRED = ("fastapi", "pydantic", "numpy", "mindspore", "pytesseract",
             "easyocr", "fitz", "pandas", "scipy", "sklearn")


def _module_status(name: str) -> dict:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "version": getattr(mod, "__version__", "unknown")}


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

    artifacts = {name: art.describe() for name, art in ARTIFACTS.items()}
    ok = all(c.get("ok") for c in components.values())
    return {
        "status": "ok" if ok else "degraded",
        "api": settings.describe(),
        "components": components,
        "artifacts": artifacts,
        "validation_status": {
            "deterministic": "pure arithmetic, reproducible",
            "research_only": "prototype model, not clinically validated",
            "synthetic_only": "trained on synthetic data, not clinical",
            "not_clinically_validated": "explicitly not validated",
        },
        "clinical_retraining": "blocked_missing_paired_ehr_sensor_data",
    }
