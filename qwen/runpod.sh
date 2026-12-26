#!/usr/bin/env bash
# One-shot setup + run for the Qwen data pipeline on a RunPod GPU pod.
#
#   bash qwen/runpod.sh                 # defaults: 200 kits -> dataset_qwen
#   KITS=500 SEED=2 bash qwen/runpod.sh # override via env vars
#
# Safe to re-run: generation skips images that already exist, and labelling
# re-reads the whole folder each time. Run it from the repo root (or let it
# clone the repo for you if REPO_DIR does not exist yet).
set -euo pipefail

# ---- config (override with env vars) ----------------------------------------
REPO_URL="${REPO_URL:-https://github.com/tmorenog/drumsight-model}"
REPO_DIR="${REPO_DIR:-$PWD}"                 # where the repo is / will be cloned
WORK="${WORK:-/workspace/qwen_out}"          # scratch for img/ + meta/
DATASET="${DATASET:-/workspace/dataset_qwen}" # output COCO dataset
KITS="${KITS:-200}"                          # images to generate
START="${START:-0}"                          # first id (for sharding)
SEED="${SEED:-1}"
GEN_MODEL="${GEN_MODEL:-Qwen/Qwen-Image}"
VL_MODEL="${VL_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
SPLIT="${SPLIT:-1 0 0}"                       # all -> train; use real frames for val/test
OVERLAYS="${OVERLAYS:-20}"                    # how many label previews to draw (0 = skip)
export HF_HOME="${HF_HOME:-/workspace/hf}"    # cache big model downloads on the volume
# -----------------------------------------------------------------------------

echo ">> repo: $REPO_DIR"
if [ ! -e "$REPO_DIR/qwen/pipeline.py" ]; then
  echo ">> cloning $REPO_URL -> $REPO_DIR"
  git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

echo ">> GPU check"
python3 - <<'PY'
import torch
print("   cuda:", torch.cuda.is_available(),
      "|", (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only — this will be very slow"))
PY

echo ">> installing deps (torch assumed present in the pod image)"
pip install --quiet -r qwen/requirements.txt

mkdir -p "$HF_HOME"
echo ">> HF_HOME=$HF_HOME"

echo ">> generating $KITS images (start=$START, seed=$SEED) with $GEN_MODEL"
python3 qwen/generate.py --out "$WORK" --kits "$KITS" --start "$START" \
  --seed "$SEED" --model "$GEN_MODEL"

echo ">> labelling with $VL_MODEL -> $DATASET"
# shellcheck disable=SC2086
python3 qwen/label.py "$WORK" "$DATASET" --model "$VL_MODEL" --split $SPLIT

if [ "$OVERLAYS" -gt 0 ]; then
  echo ">> drawing $OVERLAYS label previews -> $DATASET/overlays"
  python3 tools/overlay.py "$DATASET" train "$DATASET/overlays" "$OVERLAYS" || true
fi

echo
echo ">> done."
echo "   dataset: $DATASET/{train,val,test}.json"
echo "   previews: $DATASET/overlays  (download and eyeball the boxes)"
echo "   export for MediaPipe: python3 tools/export_mediapipe.py $DATASET mediapipe"
