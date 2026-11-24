#!/usr/bin/env sh
# Container entrypoint: prepare writable runtime paths, optionally fetch
# artifacts/run migrations, then execute the requested command.

set -eu

if [ -n "${HOME:-}" ]; then
    mkdir -p "$HOME"
fi

if [ "${CARDIOTWIN_FETCH_ARTIFACTS:-0}" = "1" ]; then
    python -m deployment.artifact_fetch
fi

if [ "${CARDIOTWIN_RUN_MIGRATIONS:-0}" = "1" ]; then
    alembic upgrade head
fi

exec "$@"
