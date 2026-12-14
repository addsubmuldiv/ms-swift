#!/usr/bin/env bash
# Qwen3.5 original dedicated mock data; keep its historical fixed 16K workload.
set -euo pipefail
MODEL_PATH=/path/to/moe-model
CACHE_ROOT=/path/to/moe-mock-cache
ROOT=$(cd "$(dirname "$0")" && pwd)
for p in "$MODEL_PATH" "$CACHE_ROOT"; do [[ "$p" != /path/to/* ]] || { echo "Replace placeholder: $p"; exit 2; }; done
[[ -f "$MODEL_PATH/config.json" && ! -e "$CACHE_ROOT/train" ]] || { echo 'Missing model or existing/incomplete cache; choose the appropriate paths'; exit 1; }
mkdir -p "$CACHE_ROOT"
model=$(realpath "$MODEL_PATH"); out=$(realpath "$CACHE_ROOT")
[[ -f "$ROOT/mock-data.tar.gz" ]] || { echo "Place your authorized mock-data.tar.gz next to this script." >&2; exit 1; }
mock=$(mktemp -d)
trap 'rm -rf "$mock"' EXIT
tar -xzf "$ROOT/mock-data.tar.gz" -C "$mock"
image=${SWIFT_IMAGE:-ccr.ccs.tencentyun.com/addsubmuldiv/ms-swift:20261203-arm64}
args=(--rm --network host --ipc host --security-opt label=disable -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
 -v "$model:/models/Qwen3.5-35B-A3B:ro" -v "$out:/cache" -v "$mock/mock-data/mock-dataset.jsonl:/data/mock.jsonl:ro"
 -v "$mock/mock-data/mock-image.jpg:/data/mock-image.jpg:ro" -e IMAGE_MAX_TOKEN_NUM=1024 -e SWIFT_RANK_LOCAL_STREAMING=0 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1)
[[ "${SWIFT_NPU_PRIVILEGED:-1}" != 1 ]] || args+=(--privileged)
source "$ROOT/source_mounts.sh"
docker run "${args[@]}" "$image" swift export --model /models/Qwen3.5-35B-A3B --dataset /data/mock.jsonl \
 --to_cached_dataset true --streaming false --max_length 16384 --truncation_strategy right --dataset_num_proc 8 \
 --dataset_shuffle false --split_dataset_ratio 0 --strict true --load_from_cache_file true --output_dir /cache --exist_ok true
docker run --rm --entrypoint /opt/swift-deepspeed/swift_dev/bin/python -v "$out:/cache:ro" "$image" -c 'from datasets import load_from_disk; d=load_from_disk("/cache/train"); assert len(d)==640 and all(x==[16384] for x in d["lengths"]); print("Mock cache ready: 640 rows, exactly 16K each")'
printf 'Fill DATASET_PATH in MoE scripts with: %s/train\n' "$out"
