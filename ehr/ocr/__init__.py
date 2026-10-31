"""OCR adapters: Tesseract and EasyOCR behind one interface."""

from ehr.ocr.base import OcrEngine
from ehr.ocr.easyocr_engine import EasyOcrEngine
from ehr.ocr.reconciliation import (
    OCR_MODE_DUAL,
    ReconcileResult,
    reconcile_candidates,
    single_engine_result,
)
from ehr.ocr.tesseract_engine import TesseractEngine

__all__ = [
    "EasyOcrEngine",
    "OCR_MODE_DUAL",
    "OcrEngine",
    "ReconcileResult",
    "TesseractEngine",
    "reconcile_candidates",
    "single_engine_result",
]
