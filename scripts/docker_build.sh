#!/usr/bin/env bash
# Build the production runtime image locally.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${DOCKER_IMAGE:-cardiotwin-api}"
PLATFORM="${PLATFORM:-linux/amd64}"
WHEELHOUSE="${WHEELHOUSE_DIR:-$ROOT/wheelhouse}"
GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
VERSION="${APP_VERSION:-$(git -C "$ROOT" describe --tags --always --dirty 2>/dev/null || echo dev)}"
VERSION="${VERSION//[^A-Za-z0-9_.-]/-}"

cd "$ROOT"
docker build \
    --platform "$PLATFORM" \
    --build-context "wheelhouse=$WHEELHOUSE" \
    --build-arg APP_VERSION="$VERSION" \
    --build-arg GIT_SHA="$GIT_SHA" \
    -t "$IMAGE:$GIT_SHA" \
    -t "$IMAGE:$VERSION" \
    .

echo "Built $IMAGE:$GIT_SHA and $IMAGE:$VERSION"
