#!/usr/bin/env bash
# Stop the Compose stack. Set REMOVE_VOLUMES=1 to delete local data.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE=(docker compose -f "$ROOT/docker-compose.yml" -f "$ROOT/docker-compose.test.yml")

cd "$ROOT"
if [ "${REMOVE_VOLUMES:-0}" = "1" ]; then
    "${COMPOSE[@]}" --profile test --profile smoke down -v --remove-orphans
else
    "${COMPOSE[@]}" --profile test --profile smoke down --remove-orphans
fi
