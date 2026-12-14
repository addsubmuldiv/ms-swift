#!/usr/bin/env bash
# Change only these two paths. The cache path must end in /train.
set -euo pipefail
MODEL_PATH=/path/to/moe-model
DATASET_PATH=/path/to/moe-mock-cache/train

# Training parameters: packing length is the only sequence-length control.
export PACKING_LENGTH=32768
export MBS=1
export GRAD_ACCUM=3
export MAX_STEPS="${MAX_STEPS:--1}"
export NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
ROOT=$(cd "$(dirname "$0")" && pwd)
for p in "$MODEL_PATH" "$DATASET_PATH"; do [[ "$p" != /path/to/* ]] || { echo "Replace placeholder: $p" >&2; exit 2; }; done
export SWIFT_NPU_PRIVILEGED="${SWIFT_NPU_PRIVILEGED:-1}"
# Output lives next to this script; each run gets a new directory.
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/qwen35-mock-single-node${NODE_RANK:-0}-$(date +%Y%m%d-%H%M%S)}"
export NPU_PROFILE="${NPU_PROFILE:-1}"
export SWIFT_PROFILE_RANKS="${SWIFT_PROFILE_RANKS:-0}"
echo "Output: $OUTPUT_DIR"
exec bash "$ROOT/run.sh" qwen35-mock-single "$MODEL_PATH" "$DATASET_PATH" "$OUTPUT_DIR"
