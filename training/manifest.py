"""Reproducibility manifests for datasets and trained artifacts.

Every training run must record its configuration, seeds, data manifest,
patient-split manifest, feature/target normalization, checkpoint hash, and
validation status. This module is the one place those records are built so a
number can always be traced back to the exact inputs that produced it.

Pure standard library + numpy; no I/O beyond the explicit write helper.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from typing import Any, Dict, Iterable, Optional


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file (streamed, so large files are safe)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def environment() -> Dict[str, Any]:
    """Interpreter and framework versions that affect reproducibility."""
    import numpy as np

    env: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    try:
        import scipy
        env["scipy"] = scipy.__version__
    except Exception: 
        pass
    try:
        import mindspore
        env["mindspore"] = mindspore.__version__
    except Exception: 
        env["mindspore"] = None
    return env


def artifact_entry(path: str, kind: str, validation_status: str,
                   purpose: str = "") -> Dict[str, Any]:
    """Describe one artifact (checkpoint/npz) with a content hash."""
    exists = os.path.isfile(path)
    return {
        "path": path,
        "kind": kind,
        "validation_status": validation_status,
        "purpose": purpose,
        "exists": bool(exists),
        "bytes": int(os.path.getsize(path)) if exists else None,
        "sha256": sha256_file(path) if exists else None,
    }


def build_manifest(name: str,
                   artifacts: Optional[Iterable[Dict[str, Any]]] = None,
                   data: Optional[Dict[str, Any]] = None,
                   config: Optional[Dict[str, Any]] = None,
                   seeds: Optional[Dict[str, int]] = None,
                   metrics: Optional[Dict[str, Any]] = None,
                   validation_status: str = "research_only",
                   notes: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Assemble a JSON-serializable manifest for a run or dataset."""
    return {
        "name": name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "validation_status": validation_status,
        "environment": environment(),
        "artifacts": list(artifacts or []),
        "data": dict(data or {}),
        "config": dict(config or {}),
        "seeds": dict(seeds or {}),
        "metrics": dict(metrics or {}),
        "notes": list(notes or []),
    }


def write_manifest(path: str, manifest: Dict[str, Any]) -> str:
    """Write a manifest as indented JSON; returns the path written."""
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=False)
        fh.write("\n")
    return path
