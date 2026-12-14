#!/usr/bin/env bash
set -euo pipefail
export MODEL_PATH="${MODEL_PATH:-/path/to/model}"
export DATASET_PATH="${DATASET_PATH:-/path/to/shared-cache/train}"
export PACKING_LENGTH="${PACKING_LENGTH:-16384}"
export LORA_RANK=64 LORA_ALPHA=128 LORA_DROPOUT=0.05
root=$(cd "$(dirname "$0")" && pwd)
export DEEPSPEED="$root/configs/dahua_zero2.json"
exec bash "$root/launch.sh" 8b lora 2 dahua
