#!/usr/bin/env bash
set -euo pipefail
export MODEL_PATH="${MODEL_PATH:-/path/to/model}"
export DATASET_PATH="${DATASET_PATH:-/path/to/shared-cache/train}"
export PACKING_LENGTH="${PACKING_LENGTH:-12288}"
export LORA_RANK=64 LORA_ALPHA=128 LORA_DROPOUT=0.05
root=$(cd "$(dirname "$0")" && pwd)
export DEEPSPEED="$root/configs/dahua_zero3.json"
exec bash "$root/launch.sh" 32b lora 1 dahua
