#!/usr/bin/env bash
set -euo pipefail
export MODEL_PATH="${MODEL_PATH:-/path/to/model}"
export DATASET_PATH="${DATASET_PATH:-/path/to/shared-cache/train}"
export PACKING_LENGTH="${PACKING_LENGTH:-12288}"
exec bash "$(dirname "$0")/launch.sh" 32b lora 2
