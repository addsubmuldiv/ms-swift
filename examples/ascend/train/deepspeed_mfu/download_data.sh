#!/usr/bin/env bash
set -euo pipefail
# Change this only. Same raw data directory for full and sample preparation.
RAW_DATA_PATH=/path/to/visualwebinstruct
[[ "$RAW_DATA_PATH" != /path/to/* ]] || { echo 'Replace RAW_DATA_PATH first'; exit 2; }
ROOT=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RAW_DATA_PATH"; target=$(realpath "$RAW_DATA_PATH")
image=${SWIFT_IMAGE:-ccr.ccs.tencentyun.com/addsubmuldiv/ms-swift:20261203-arm64}
args=(--rm --network host -v "$target:/download" -v "$ROOT:/repro:ro" -e ASSET=visualweb -e REPO=TIGER-Lab/VisualWebInstruct -e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
for v in HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy MODELSCOPE_API_TOKEN; do [[ ! -v "$v" ]] || args+=(-e "$v"); done
exec docker run "${args[@]}" "$image" /opt/swift-deepspeed/swift_dev/bin/python /repro/download_assets.py
