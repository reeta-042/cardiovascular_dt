#!/usr/bin/env bash
# Build and run container-level tests plus the full API smoke flow.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE=(docker compose -f "$ROOT/docker-compose.yml" -f "$ROOT/docker-compose.test.yml")
KEEP_RUNNING="${KEEP_RUNNING:-0}"

cleanup() {
    if [ "$KEEP_RUNNING" != "1" ]; then
        "${COMPOSE[@]}" --profile test --profile smoke down -v --remove-orphans
    fi
}
trap cleanup EXIT

cd "$ROOT"
for calibration_file in \
    "$ROOT/cardiotwin_population_data/val_features.npz" \
    "$ROOT/synthetic_wave_features.npz"; do
    if [ ! -f "$calibration_file" ]; then
        echo "Missing sensor calibration input: $calibration_file" >&2
        exit 1
    fi
done

"$ROOT/scripts/stage_models.sh"

"${COMPOSE[@]}" --profile test --profile smoke build api test smoke
"${COMPOSE[@]}" --profile test run --rm test

"${COMPOSE[@]}" up -d --build
"${COMPOSE[@]}" --profile smoke run --rm smoke

echo "Docker test gate passed"
