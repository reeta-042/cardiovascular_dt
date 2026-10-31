"""OCR configuration, read from the environment (no secrets, no hard paths).

TESSERACT_CMD        explicit path to the tesseract binary (conda installs
                     are often not on PATH for a service process)
TESSERACT_LANG       language pack (default "eng")
TESSERACT_OEM        OCR engine mode (default 1 = LSTM)
TESSERACT_PSM        page segmentation mode (default 6 = uniform block)
OCR_DPI              rasterization DPI for PDFs (default 300)
OCR_MIN_CONFIDENCE   below this, a field is flagged low-confidence
"""

from __future__ import annotations

import os

TESSERACT_CMD = os.environ.get("TESSERACT_CMD", "").strip() or None
TESSERACT_LANG = os.environ.get("TESSERACT_LANG", "eng")
TESSERACT_OEM = int(os.environ.get("TESSERACT_OEM", "1"))
TESSERACT_PSM = int(os.environ.get("TESSERACT_PSM", "6"))
OCR_DPI = int(os.environ.get("OCR_DPI", "300"))
OCR_MIN_CONFIDENCE = float(os.environ.get("OCR_MIN_CONFIDENCE", "0.70"))


def tesseract_config() -> str:
    return f"--oem {TESSERACT_OEM} --psm {TESSERACT_PSM}"


class OcrError(RuntimeError):
    """Raised when a document cannot be OCR'd at all."""
