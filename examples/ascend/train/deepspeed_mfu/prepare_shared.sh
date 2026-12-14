#!/usr/bin/env bash
# Helper: use prepare_full.sh or prepare_sample.sh from the host.
set -euo pipefail
[[ $# == 4 ]] || { echo 'Usage: MODE MODEL RAW_DIR OUTPUT_CACHE_ROOT' >&2; exit 2; }
mode=$1; model=$2; raw=$3; out=$4
ROOT=$(cd "$(dirname "$0")" && pwd)
image=${SWIFT_IMAGE:-ccr.ccs.tencentyun.com/addsubmuldiv/ms-swift:qwen3-vl-20261205-arm64}
for p in "$model" "$raw" "$out"; do [[ "$p" != /path/to/* ]] || { echo "Replace placeholder: $p" >&2; exit 2; }; done
[[ -f "$model/config.json" && -d "$raw/data" ]] || { echo 'Model config.json or raw data directory missing' >&2; exit 1; }
[[ ! -e "$out/train" ]] || { echo "Cache already present or incomplete: $out/train; choose a new directory" >&2; exit 1; }
mkdir -p "$out"
model=$(realpath "$model"); raw=$(realpath "$raw"); out=$(realpath "$out")
model_target="/models/$(basename "$model")"
[[ "$mode" == full || "$mode" == sample ]] || exit 2
if [[ "$mode" == full ]]; then expected=360781; else expected=18039; fi
args=(--rm --network host --ipc host --security-opt label=disable
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$ROOT:/repro:ro" -v "$model:$model_target:ro" -v "$raw:/data/raw:ro" -v "$out:/cache"
 -e "SAMPLE_MODE=$mode" -e SWIFT_RANK_LOCAL_STREAMING=0 -e SWIFT_IMAGE_BUDGET=0 -e IMAGE_MAX_TOKEN_NUM=1024
 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1)
[[ "${SWIFT_NPU_PRIVILEGED:-1}" != 1 ]] || args+=(--privileged)
for f in /etc/ascend_install.info /etc/ascend_driver.conf /etc/ascend_mode /usr/local/sbin/npu-smi; do [[ ! -e "$f" ]] || args+=(-v "$f:$f:ro"); done
# No --max_length: use the model's native context bound. Raise on overflow, never truncate or silently discard.
source "$ROOT/source_mounts.sh"
docker run "${args[@]}" "$image" swift export --model "$model_target" --model_type qwen3_vl --dataset /data/raw \
 --external_plugins /repro/shared_loader.py --to_cached_dataset true --streaming false \
 --dataset_num_proc "${PREPARE_WORKERS:-48}" --dataset_shuffle false \
 --split_dataset_ratio 0 --strict true --load_from_cache_file true --output_dir /cache --exist_ok true
# Match expected rows; failure is visible rather than silently accepting missing data.
docker run --rm --entrypoint /opt/swift-deepspeed/swift_dev/bin/python -v "$ROOT:/repro:ro" -v "$out:/cache:ro" -e "EXPECTED_ROWS=$expected" "$image" /repro/check_shared_cache.py
printf 'Fill DATASET_PATH in both VL training scripts with: %s/train\n' "$out"
