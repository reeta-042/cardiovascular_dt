"""Fetch and verify model artifacts for container startup.

The manifest is intentionally data-only: each entry names a file, its SHA-256,
whether it is required for serving, and its validation status. Files can come
from a mounted source directory or an explicit HTTP(S) URL. No secrets or PHI
belong in this manifest.

Usage:
    python -m deployment.artifact_fetch
    python -m deployment.artifact_fetch --check
    CARDIOTWIN_ARTIFACT_SOURCE_DIR=/artifacts python -m deployment.artifact_fetch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from deployment.config import settings


def _sha256(path: Path) -> str:
    """Return the lowercase SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path) -> Dict[str, Any]:
    """Load and minimally validate the artifact manifest."""
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError("artifact manifest must be a JSON object")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("artifact manifest needs a non-empty 'artifacts' list")
    return manifest


def _download(url: str, destination: Path) -> None:
    """Download an artifact URL to a temporary destination file."""
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, \
            temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    temporary.replace(destination)


def _copy_local(source: Path, destination: Path) -> None:
    """Copy a local artifact to its destination."""
    if not source.is_file():
        raise FileNotFoundError(f"artifact source not found: {source}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def fetch(
    manifest_path: Path,
    destination: Path,
    source_dir: Optional[Path],
    check_only: bool = False,
) -> int:
    """Fetch/verify all manifest artifacts. Returns an exit code."""
    manifest = _load_manifest(manifest_path)
    destination.mkdir(parents=True, exist_ok=True)
    failures = 0

    for entry in manifest["artifacts"]:
        if not isinstance(entry, dict):
            print("manifest entry is not an object", file=sys.stderr)
            failures += 1
            continue
        filename = str(entry.get("filename") or "")
        expected = str(entry.get("sha256") or "").lower()
        required = bool(entry.get("required", False))
        name = str(entry.get("name") or filename or "artifact")
        if not filename or not expected:
            print(f"{name}: missing filename or sha256", file=sys.stderr)
            failures += 1
            continue

        target = destination / filename
        if target.is_file() and _sha256(target) == expected:
            print(f"{name}: verified {target}")
            continue
        if check_only:
            print(f"{name}: missing or checksum mismatch at {target}",
                  file=sys.stderr)
            failures += 1 if required else 0
            continue

        try:
            url = entry.get("url")
            if url:
                print(f"{name}: downloading {url}")
                _download(str(url), target)
            else:
                if source_dir is None:
                    source_dir = Path.cwd()
                _copy_local(source_dir / filename, target)
            actual = _sha256(target)
            if actual != expected:
                raise ValueError(
                    f"checksum mismatch: expected {expected}, got {actual}")
            print(f"{name}: installed {target}")
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            target.unlink(missing_ok=True)
            print(f"{name}: failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            failures += 1 if required else 0

    return 1 if failures else 0


def main(argv: Optional[list] = None) -> int:
    """Parse CLI arguments and fetch/verify artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=settings.artifact_manifest,
        help="artifact manifest path")
    parser.add_argument(
        "--destination", type=Path, default=settings.model_dir,
        help="directory to install artifacts into")
    parser.add_argument(
        "--source-dir", type=Path,
        default=(Path(settings.root_dir) if not settings.model_dir else None),
        help="local directory containing artifacts without URLs")
    parser.add_argument(
        "--check", action="store_true",
        help="verify existing artifacts without copying or downloading")
    args = parser.parse_args(argv)

    source_dir = args.source_dir
    if source_dir is None:
        import os
        env_source = os.environ.get("CARDIOTWIN_ARTIFACT_SOURCE_DIR")
        source_dir = Path(env_source) if env_source else None

    return fetch(args.manifest, args.destination, source_dir, args.check)


if __name__ == "__main__":
    raise SystemExit(main())
