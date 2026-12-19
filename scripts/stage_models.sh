#!/usr/bin/env bash
# Stage and verify tracked serving artifacts in a local model directory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${CARDIOTWIN_MODEL_DIR:-$ROOT/models}"

mkdir -p "$DEST"

for artifact in \
    cardiosynx_sensor.ckpt \
    cardiosynx_sensor_weights.npz \
    cardiosynx.ckpt \
    cardiosynx_weights.npz \
    deploy_feature_stats.npz \
    phi_M_surrogate.ckpt \
    phi_M_norm_stats.npz; do
    if [ -f "$ROOT/$artifact" ]; then
        cp -f "$ROOT/$artifact" "$DEST/$artifact"
    fi
done

if [ -f "$ROOT/data/hypertension_trajectory_model.joblib" ]; then
    cp -f "$ROOT/data/hypertension_trajectory_model.joblib" "$DEST/"
fi

cd "$ROOT"
python -m deployment.artifact_fetch \
    --manifest "$ROOT/deployment/artifact_manifest.json" \
    --destination "$DEST" \
    --check

echo "Model artifacts staged in $DEST"
