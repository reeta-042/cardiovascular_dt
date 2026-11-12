"""Append-only, hash-chained audit log for API operations.

This is the HTTP-boundary companion to `twin/event_store.py`: that log records
physiological events for replay, this one records what the service did
(record accepted, prior built, sensor observed, fused, report produced).

Disabled by default. Set `CARDIOTWIN_AUDIT_DIR` to enable durable local
storage; nobody should write PHI to disk implicitly. Each line commits to the
previous line's hash, so deleting or editing history is detectable with
`verify()` -- it is tamper-evident, not tamper-proof.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

GENESIS_HASH = "0" * 64
_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")


def _filename_for(patient_id: str) -> str:
    if not isinstance(patient_id, str) or not patient_id.strip():
        raise ValueError(
            f"patient_id must be a non-empty string, got {patient_id!r}")
    cleaned = _SAFE_ID.sub("_", patient_id.strip()).strip("._") or "patient"
    return f"{cleaned}.jsonl"


def _coerce(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"value is not JSON serialisable: {type(value).__name__}")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      default=_coerce, allow_nan=False)


def _digest(body: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


class AuditLog:
    """One append-only JSONL file per patient, chained with SHA-256."""

    def __init__(self, root_dir: Optional[Union[os.PathLike, str]]):
        self.root_dir = Path(root_dir) if root_dir else None
        self._lock = threading.Lock()
        self._last_hash: Dict[str, str] = {}
        if self.root_dir is not None:
            self.root_dir.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self.root_dir is not None

    def _path(self, patient_id: str) -> Path:
        assert self.root_dir is not None
        return self.root_dir / _filename_for(patient_id)

    def _read(self, patient_id: str) -> List[Dict[str, Any]]:
        path = self._path(patient_id)
        if not path.exists():
            return []
        records = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"corrupt audit log {path.name}:{line_no}: {exc}"
                    ) from exc
        return records

    def append(self, patient_id: str, kind: str, payload: Dict[str, Any],
               timestamp: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Append one entry. Returns the stored record, or None if disabled."""
        if not self.enabled:
            return None
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("audit kind must be a non-empty string")
        if not isinstance(payload, dict):
            raise ValueError("audit payload must be a dict")
        ts = time.time() if timestamp is None else float(timestamp)
        if not math.isfinite(ts):
            raise ValueError(f"audit timestamp must be finite, got {ts!r}")
        with self._lock:
            if patient_id not in self._last_hash:
                history = self._read(patient_id)
                self._last_hash[patient_id] = (
                    history[-1].get("hash", GENESIS_HASH)
                    if history else GENESIS_HASH)
            seq = len(self._read(patient_id))
            body = {
                "patient_id": patient_id,
                "kind": kind,
                "timestamp": ts,
                "payload": payload,
                "prev_hash": self._last_hash[patient_id],
                "seq": seq,
            }
            record = {**body, "hash": _digest(body)}
            path = self._path(patient_id)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(_canonical(record) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self._last_hash[patient_id] = record["hash"]
            return record

    def entries(self, patient_id: str) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        with self._lock:
            return self._read(patient_id)

    def verify(self, patient_id: str) -> bool:
        """Recompute the chain. False means an entry was edited or removed."""
        if not self.enabled:
            return True
        records = self.entries(patient_id)
        prev = GENESIS_HASH
        for seq, record in enumerate(records):
            body = {key: record.get(key) for key in
                    ("patient_id", "kind", "timestamp", "payload",
                     "prev_hash", "seq")}
            if (body["patient_id"] != patient_id or body["seq"] != seq or
                    body["prev_hash"] != prev or
                    record.get("hash") != _digest(body)):
                return False
            prev = record["hash"]
        return True

    def patients(self) -> List[str]:
        if not self.enabled:
            return []
        return sorted(path.stem for path in self.root_dir.glob("*.jsonl"))

    def count(self, patient_id: str) -> int:
        return len(self.entries(patient_id))
