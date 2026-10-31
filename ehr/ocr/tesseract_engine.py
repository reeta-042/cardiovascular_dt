"""Tesseract OCR adapter (pytesseract)."""

from __future__ import annotations

from typing import List

from ehr.extraction import extract_candidates
from ehr.ocr.config import (
    TESSERACT_CMD,
    TESSERACT_LANG,
    tesseract_config,
)
from ehr.ocr.preprocessing import (
    check_image_usable,
    load_document_pages,
    preprocess_image,
)
from ehr.schemas import OcrResult


class TesseractEngine:
    name = "tesseract"

    def __init__(self, cmd: str = None, lang: str = None):
        self.lang = lang or TESSERACT_LANG
        self._cmd = cmd or TESSERACT_CMD
        self._configured = False

    def _configure(self):
        if self._configured:
            return
        import pytesseract
        if self._cmd:
            pytesseract.pytesseract.tesseract_cmd = self._cmd
        self._configured = True

    def available(self) -> bool:
        try:
            self._configure()
            import pytesseract
            pytesseract.get_tesseract_version()
            return True
        except Exception:  # noqa: BLE001 - availability probe, reported not swallowed
            return False

    def _page_text_and_conf(self, gray) -> tuple:
        import pytesseract
        from pytesseract import Output

        data = pytesseract.image_to_data(gray, lang=self.lang,
                                         config=tesseract_config(),
                                         output_type=Output.DICT)
        texts: List[str] = []
        confs: List[float] = []
        for word, conf in zip(data.get("text", []), data.get("conf", [])):
            try:
                c = float(conf)
            except (TypeError, ValueError):
                continue
            if c < 0:
                continue
            if word and word.strip():
                texts.append(word)
                confs.append(c / 100.0)
        text = " ".join(texts)
        confidence = sum(confs) / len(confs) if confs else 0.0
        return text, confidence

    def extract(self, document: bytes) -> OcrResult:
        try:
            self._configure()
            pages = load_document_pages(document)
        except Exception as exc:  # noqa: BLE001 - surfaced via result.error
            return OcrResult(engine=self.name, text="", confidence=0.0, error=str(exc))

        all_text, all_conf = [], []
        for gray in pages:
            try:
                check_image_usable(gray)
                text, conf = self._page_text_and_conf(preprocess_image(gray))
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
        """Test/already-extracted path: no image involved."""
        return OcrResult(engine="tesseract", text=text, confidence=confidence,
                         fields=extract_candidates(text, "tesseract", confidence))
