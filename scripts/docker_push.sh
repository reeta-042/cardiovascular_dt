#!/usr/bin/env bash
# Test, build, tag, and push the API image to Docker Hub.
#
# Usage:
#   DOCKER_IMAGE=your-user/cardiotwin-api ./scripts/docker_push.sh
#   ALLOW_DIRTY=1 DOCKER_IMAGE=... ./scripts/docker_push.sh
#   SKIP_TESTS=1 DOCKER_IMAGE=... ./scripts/docker_push.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${DOCKER_IMAGE:-}"
PLATFORM="${PLATFORM:-linux/amd64}"
WHEELHOUSE="${WHEELHOUSE_DIR:-$ROOT/wheelhouse}"
GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
VERSION="${APP_VERSION:-$(git -C "$ROOT" describe --tags --always --dirty 2>/dev/null || echo dev)}"
VERSION="${VERSION//[^A-Za-z0-9_.-]/-}"

if [ -z "$IMAGE" ]; then
    echo "DOCKER_IMAGE is required, e.g. DOCKER_IMAGE=your-user/cardiotwin-api" >&2
    exit 1
fi

case "$IMAGE" in
    */*) ;;
    *)
        echo "DOCKER_IMAGE should include the Docker Hub namespace: $IMAGE" >&2
        exit 1
        ;;
esac

if [ "${ALLOW_DIRTY:-0}" != "1" ] && [ -n "$(git -C "$ROOT" status --porcelain)" ]; then
    echo "Worktree is dirty. Commit first or set ALLOW_DIRTY=1." >&2
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "Docker is not available or not logged in." >&2
    exit 1
fi

if [ "${SKIP_TESTS:-0}" != "1" ]; then
    "$ROOT/scripts/docker_test.sh"
fi

cd "$ROOT"
docker build \
    --platform "$PLATFORM" \
    --build-context "wheelhouse=$WHEELHOUSE" \
    --build-arg APP_VERSION="$VERSION" \
    --build-arg GIT_SHA="$GIT_SHA" \
    -t "$IMAGE:$GIT_SHA" \
    -t "$IMAGE:$VERSION" \
    .

docker push "$IMAGE:$GIT_SHA"
docker push "$IMAGE:$VERSION"

if [ "${PUSH_LATEST:-0}" = "1" ]; then
    docker tag "$IMAGE:$VERSION" "$IMAGE:latest"
    docker push "$IMAGE:latest"
fi

if [ "${PUSH_STAGING:-0}" = "1" ]; then
    docker tag "$IMAGE:$VERSION" "$IMAGE:staging"
    docker push "$IMAGE:staging"
fi

echo "Pushed $IMAGE:$GIT_SHA and $IMAGE:$VERSION"
