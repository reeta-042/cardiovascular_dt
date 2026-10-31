"""Structured stage errors for the API.

Every failure names the pipeline stage so a mobile/web client can tell an
OCR problem from a missing artifact or a bad sensor window.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class StageError(Exception):
    def __init__(self, stage: str, code: str, message: str,
                 status_code: int = 422,
                 details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.stage = stage
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": {
                "stage": self.stage,
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }
