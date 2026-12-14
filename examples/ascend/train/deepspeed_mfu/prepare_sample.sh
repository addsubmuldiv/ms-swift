#!/usr/bin/env bash
# Edit these three paths only. MODEL_PATH can be either official Qwen3-VL model.
set -euo pipefail
MODEL_PATH=/path/to/vl-model
RAW_DATA_PATH=/path/to/visualwebinstruct
CACHE_ROOT=/path/to/shared-cache-sample
ROOT=$(cd "$(dirname "$0")" && pwd)
exec bash "$ROOT/prepare_shared.sh" sample "$MODEL_PATH" "$RAW_DATA_PATH" "$CACHE_ROOT"
