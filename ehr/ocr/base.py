"""The OCR engine interface every adapter implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ehr.schemas import OcrResult


@runtime_checkable
class OcrEngine(Protocol):
    name: str

    def available(self) -> bool:
        """True if this engine's runtime dependencies are importable/usable."""

    def extract(self, document: bytes) -> OcrResult:
        """OCR a document (PDF or image bytes) into a normalized OcrResult."""
