"""Document decoding and image preprocessing.

Accepts PDF or raster image bytes. PDFs are rasterized with PyMuPDF (no
Poppler dependency). Returns grayscale numpy arrays, optionally
deskewed/denoised/adaptive-thresholded when OpenCV is available. OpenCV is
optional so the extraction contract still works in a minimal install.
"""

from __future__ import annotations

import io
from typing import List

import numpy as np
from PIL import Image

from ehr.ocr.config import OCR_DPI, OcrError


def _is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def _pdf_pages(data: bytes, dpi: int) -> List[np.ndarray]:
    import fitz  # PyMuPDF

    doc = fitz.open(stream=data, filetype="pdf")
    pages: List[np.ndarray] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    try:
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csGRAY)
            arr = np.frombuffer(pix.samples, dtype=np.uint8)
            arr = arr.reshape(pix.height, pix.width)
            pages.append(arr)
    finally:
        doc.close()
    return pages


def _image_pages(data: bytes) -> List[np.ndarray]:
    img = Image.open(io.BytesIO(data)).convert("L")
    return [np.asarray(img, dtype=np.uint8)]


def load_document_pages(data: bytes, dpi: int = None) -> List[np.ndarray]:
    if not data:
        raise OcrError("empty document")
    pages = _pdf_pages(data, dpi or OCR_DPI) if _is_pdf(data) else _image_pages(data)
    if not pages:
        raise OcrError("document produced no pages")
    return pages


def check_image_usable(gray: np.ndarray, min_std: float = 8.0,
                       min_side: int = 20) -> None:
    if gray.ndim != 2:
        raise OcrError("expected a grayscale 2-D image")
    if min(gray.shape) < min_side:
        raise OcrError(f"image too small to read: {gray.shape}")
    if float(gray.std()) < min_std:
        raise OcrError("image appears blank (near-constant intensity)")


def preprocess_image(gray: np.ndarray) -> np.ndarray:
    """Adaptive threshold when cv2 is present, else the raw grayscale."""
    try:
        import cv2
    except ImportError:
        return gray
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)


__all__ = ["check_image_usable", "load_document_pages", "preprocess_image"]
