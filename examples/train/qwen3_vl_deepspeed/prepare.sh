#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    sample) export EXPECTED_ROWS=18039 ;;
    full) export EXPECTED_ROWS=360781 ;;
    *) echo 'Usage: bash prepare.sh sample|full' >&2; exit 2 ;;
esac
: "${RAW_DATA_PATH:?Set RAW_DATA_PATH}" "${MODEL_PATH:?Set MODEL_PATH}" "${CACHE_ROOT:?Set CACHE_ROOT}"
repo=$(realpath "$(dirname "$0")/../../..")
helpers=$repo/examples/ascend/train/deepspeed_mfu
mkdir -p "$RAW_DATA_PATH" "$CACHE_ROOT"
export SWIFT_VISUALWEB_DIR="$(realpath "$RAW_DATA_PATH")" SWIFT_CHECK_CACHE="$(realpath "$CACHE_ROOT")/train"
[[ ! -e "$SWIFT_CHECK_CACHE" ]] || { echo "Cache exists: $SWIFT_CHECK_CACHE"; exit 2; }
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" SAMPLE_MODE="$1" IMAGE_MAX_TOKEN_NUM=1024
ASSET=visualweb REPO=TIGER-Lab/VisualWebInstruct SWIFT_DOWNLOAD_DIR="$SWIFT_VISUALWEB_DIR" python "$helpers/download_assets.py"
python -m swift.cli.main export --model "$MODEL_PATH" --model_type qwen3_vl --dataset "$SWIFT_VISUALWEB_DIR" \
    --external_plugins "$helpers/shared_loader.py" --to_cached_dataset true --streaming false \
    --dataset_num_proc 8 --dataset_shuffle false --split_dataset_ratio 0 --strict true \
    --load_from_cache_file true --output_dir "$CACHE_ROOT" --exist_ok true
python "$helpers/check_shared_cache.py"
echo "DATASET_PATH=$SWIFT_CHECK_CACHE"
