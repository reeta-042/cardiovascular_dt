"""EasyOCR adapter. The reader is constructed lazily (models are ~95 MB)."""

from __future__ import annotations

import os
import threading
from typing import List

from ehr.extraction import extract_candidates
from ehr.ocr.preprocessing import (
    check_image_usable,
    load_document_pages,
    preprocess_image,
)
from ehr.schemas import OcrResult

_READER = None
_READER_LOCK = threading.Lock()


def _get_reader():
    global _READER
    with _READER_LOCK:
        if _READER is None:
            import easyocr
            model_dir = os.environ.get("CARDIOTWIN_EASYOCR_MODEL_DIR") or None
            _READER = easyocr.Reader(
                ["en"], gpu=False, verbose=False,
                model_storage_directory=model_dir)
        return _READER


class EasyOcrEngine:
    name = "easyocr"

    def available(self) -> bool:
        try:
            import easyocr  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False

    def _page_text_and_conf(self, gray) -> tuple:
        reader = _get_reader()
        results = reader.readtext(preprocess_image(gray), detail=1,
                                  paragraph=False)
        results = sorted(results, key=lambda r: (min(p[1] for p in r[0]),
                                                 min(p[0] for p in r[0])))
        texts: List[str] = []
        confs: List[float] = []
        for _bbox, text, conf in results:
            if text and text.strip():
                texts.append(text)
                confs.append(float(conf))
        text = " ".join(texts)
        confidence = sum(confs) / len(confs) if confs else 0.0
        return text, confidence

    def extract(self, document: bytes) -> OcrResult:
        try:
            pages = load_document_pages(document)
        except Exception as exc:  # noqa: BLE001
            return OcrResult(engine=self.name, text="", confidence=0.0, error=str(exc))

        all_text, all_conf = [], []
        for gray in pages:
            try:
                check_image_usable(gray)
                text, conf = self._page_text_and_conf(gray)
            except Exception as exc:  # noqa: BLE001
                return OcrResult(engine=self.name, text="\n".join(all_text),
                                 confidence=0.0, page_count=len(pages),
                                 error=f"page OCR failed: {exc}")
            all_text.append(text)
            all_conf.append(conf)

        text = "\n".join(all_text)
        confidence = sum(all_conf) / len(all_conf) if all_conf else 0.0
        fields = extract_candidates(text, self.name, confidence)
        return OcrResult(engine=self.name, text=text, confidence=confidence,
                         fields=fields, page_count=len(pages))

    @staticmethod
    def from_text(text: str, confidence: float = 1.0) -> OcrResult:
        return OcrResult(engine="easyocr", text=text, confidence=confidence,
                         fields=extract_candidates(text, "easyocr", confidence))
