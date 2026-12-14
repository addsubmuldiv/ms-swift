#!/usr/bin/env bash
set -euo pipefail
export MODEL_PATH="${MODEL_PATH:-/path/to/model}"
export DATASET_PATH="${DATASET_PATH:-/path/to/shared-cache/train}"
export PACKING_LENGTH="${PACKING_LENGTH:-16384}"
exec bash "$(dirname "$0")/launch.sh" 8b lora 1
