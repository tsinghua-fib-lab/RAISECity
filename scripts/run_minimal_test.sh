#!/usr/bin/env bash
# Minimal end-to-end pipeline test for urbanworld.
# Runs all 6 stages on a small bbox (~2-3 buildings).
#
# Usage:
#   cd /data6/zhengzhiheng/3dgen/urbanworld
#   bash scripts/run_minimal_test.sh

set -euo pipefail

# -------- Configuration --------
MIN_LAT=40.002232
MIN_LON=116.327920
MAX_LAT=40.004550
MAX_LON=116.330559

OBJ_PATH="./test_output/obj"
OSM_CACHE="./test_output/osm"
OUTPUT_GLTF="./test_output/combined.gltf"
LOG_FILE="./test_output/pipeline.log"

# -------- Helper: timed stage runner --------
mkdir -p "$(dirname "$LOG_FILE")"
echo "==== Pipeline started at $(date) ====" | tee "$LOG_FILE"

run_stage() {
    local name="$1"; shift
    local t0=$(date +%s)
    echo -e "\n>>> [$name] $(date '+%H:%M:%S')" | tee -a "$LOG_FILE"
    if "$@" 2>&1 | tee -a "$LOG_FILE"; then
        local dt=$(($(date +%s) - t0))
        echo "<<< [$name] OK (${dt}s)" | tee -a "$LOG_FILE"
    else
        echo "!!! [$name] FAILED" | tee -a "$LOG_FILE"
        exit 1
    fi
}

# ---------------- Stage 0: OSM (Blender) ----------------
# Blender needs LD_LIBRARY_PATH for libraries its bundled Python links against
export LD_LIBRARY_PATH="${BLENDER_LD_LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}"

run_stage "0a: osm download-buildings" \
    uv run urbanworld osm download-buildings \
        --bbox "${MIN_LAT},${MIN_LON},${MAX_LAT},${MAX_LON}" \
        --output "$OBJ_PATH/" \
        --osm-cache "$OSM_CACHE/" \
        --default-level-height 3 \
        --default-building-level 10

run_stage "0b: osm download-terrain" \
    uv run urbanworld osm download-terrain \
        --bbox "${MIN_LAT},${MIN_LON},${MAX_LAT},${MAX_LON}" \
        --output "$OBJ_PATH/" \
        --osm-cache "$OSM_CACHE/"

run_stage "0c: osm download-others" \
    uv run urbanworld osm download-others \
        --bbox "${MIN_LAT},${MIN_LON},${MAX_LAT},${MAX_LON}" \
        --output "$OBJ_PATH/" \
        --osm-cache "$OSM_CACHE/"

run_stage "0d: osm preview (LOD1 renders)" \
    uv run urbanworld osm preview --obj-save-path "$OBJ_PATH/"

# ---------------- Stage 1: Street view ----------------
# Baidu API does NOT work through proxy; unset here.
echo -e "\n>>> Unsetting proxy for Baidu API calls" | tee -a "$LOG_FILE"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY 2>/dev/null || true

run_stage "1a: streetview download" \
    uv run urbanworld streetview download --obj-save-path "$OBJ_PATH/"

# Re-enable proxy for VLM and detection calls
export http_proxy="${SAVED_HTTP_PROXY:-http://127.0.0.1:9099}"
export https_proxy="${SAVED_HTTPS_PROXY:-http://127.0.0.1:9099}"

run_stage "1b: streetview crop (OWL-ViT)" \
    env CUDA_VISIBLE_DEVICES=0 \
    uv run urbanworld streetview crop --obj-save-path "$OBJ_PATH/" --batch-size 8

# ---------------- Stage 2: VLM analysis ----------------
run_stage "2a: vlm annotate" \
    uv run urbanworld vlm annotate --obj-save-path "$OBJ_PATH/" --max-workers 4

run_stage "2b: vlm assess" \
    uv run urbanworld vlm assess --obj-save-path "$OBJ_PATH/" --max-workers 4

# ---------------- Stage 3: Imagination ----------------
run_stage "3a: imagine generate" \
    uv run urbanworld imagine generate --obj-save-path "$OBJ_PATH/" --max-workers 4

run_stage "3b: imagine reflect" \
    uv run urbanworld imagine reflect --obj-save-path "$OBJ_PATH/"

run_stage "3c: imagine regen" \
    uv run urbanworld imagine regen --obj-save-path "$OBJ_PATH/"

# ---------------- Stage 4: Mesh generation (Hunyuan3D) ----------------
run_stage "4: mesh generate (Hunyuan3D)" \
    env CUDA_VISIBLE_DEVICES=0 \
    uv run urbanworld mesh generate --obj-save-path "$OBJ_PATH/"

# ---------------- Stage 5: Scene assembly ----------------
run_stage "5: assemble organize" \
    uv run urbanworld assemble organize \
        --obj-save-path "$OBJ_PATH/" \
        --output "$OUTPUT_GLTF"

echo -e "\n==== Pipeline completed at $(date) ====" | tee -a "$LOG_FILE"
echo "Output: $OUTPUT_GLTF" | tee -a "$LOG_FILE"
