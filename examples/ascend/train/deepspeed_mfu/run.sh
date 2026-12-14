#!/usr/bin/env bash
# Host entrypoint: bash run.sh CASE MODEL_DIR ARROW_TRAIN_DIR OUTPUT_DIR
set -euo pipefail
if [[ $# != 4 ]]; then echo "Usage: $0 CASE MODEL_DIR ARROW_TRAIN_DIR OUTPUT_DIR" >&2; exit 2; fi
case_name=$1
[[ -d "$2" && -d "$3" ]] || { echo "Model or cache directory does not exist: $2 / $3" >&2; exit 1; }
model=$(realpath "$2"); data=$(realpath "$3"); mkdir -p "$4"; output=$(realpath "$4")
root=$(cd "$(dirname "$0")" && pwd)
registry=ccr.ccs.tencentyun.com/addsubmuldiv/ms-swift
case "$case_name" in
  qwen35-*) image="${SWIFT_IMAGE:-$registry:20261203-arm64}";;
  vl8b-*|vl32b-*) image="${SWIFT_IMAGE:-$registry:qwen3-vl-20261205-arm64}";;
  *) echo "Unknown case $case_name" >&2; exit 2;;
esac
case "$case_name" in
 *-dual) : "${NODE_RANK:?Set NODE_RANK=0 or 1}" "${MASTER_ADDR:?Set rank0 host IP}" "${MASTER_PORT:?Set common unused port}" "${HCCL_SOCKET_IFNAME:?Set actual local NIC}"; [[ "$NODE_RANK" == 0 || "$NODE_RANK" == 1 ]]; export NNODES=2; export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}";;
 *) export NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT="${MASTER_PORT:-29885}";;
esac
[[ -f "$model/config.json" && -f "$data/state.json" ]] || { echo 'Missing model config.json or cached Arrow state.json (use cache/train)' >&2; exit 1; }
[[ ! -e "$output/train_node${NODE_RANK}.log" ]] || { echo "Choose new output directory: $output" >&2; exit 1; }
if [[ "${DRY_RUN:-0}" == 1 ]]; then
 exec docker run --rm --entrypoint bash -v "$root:/repro:ro" -e "CASE=$case_name" -e DRY_RUN=1 -e NNODES -e NODE_RANK -e PACKING_LENGTH -e MBS -e GRAD_ACCUM -e MAX_STEPS -e NUM_TRAIN_EPOCHS "$image" /repro/run_in_container.sh
fi
devices=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
case "$case_name" in
  vl8b-*) model_target=/models/Qwen3-VL-8B-Instruct;;
  vl32b-*) model_target=/models/Qwen3-VL-32B-Instruct;;
  qwen35-*) model_target=/models/Qwen3.5-35B-A3B;;
esac
args=(--rm --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 --security-opt label=disable
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$root:/repro:ro" -v "$model:$model_target:ro" -v "$data:/data/train:ro" -v "$output:/output"
 -e "MODEL=$model_target" -e DATASET=/data/train -e RUN_DIR=/output -e "CASE=$case_name" -e "ASCEND_RT_VISIBLE_DEVICES=$devices")
[[ "${SWIFT_NPU_PRIVILEGED:-0}" != 1 ]] || args+=(--privileged)
[[ -z "${CONTAINER_NAME:-}" ]] || args+=(--name "$CONTAINER_NAME")
for f in /etc/ascend_install.info /etc/ascend_driver.conf /etc/ascend_mode /etc/ascend_ub_mode /etc/hccn.conf /usr/local/sbin/npu-smi; do [[ ! -e "$f" ]] || args+=(-v "$f:$f:ro"); done
IFS=',' read -r -a ids <<< "$devices"
[[ ${#ids[@]} == 8 ]] || { echo 'Historical test requires 8 NPUs per node' >&2; exit 1; }
for id in "${ids[@]}"; do [[ "$id" =~ ^[0-9]+$ && -c /dev/davinci$id ]] || { echo "Missing NPU $id" >&2; exit 1; }; args+=(--device "/dev/davinci$id"); done
for f in /dev/davinci_manager /dev/hisi_hdc /dev/devmm_svm /dev/hisi_soc_cache_mgmt /dev/uburma/* /dev/infiniband/*; do [[ ! -c "$f" ]] || args+=(--device "$f"); done
for v in NNODES NODE_RANK MASTER_ADDR MASTER_PORT HCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT HCCL_NPU_SOCKET_PORT_RANGE NPU_PROFILE SWIFT_PROFILE_RANKS PACKING_LENGTH MBS GRAD_ACCUM MAX_STEPS NUM_TRAIN_EPOCHS RUNTIME_WORKERS OMP_NUM_THREADS DATALOADER_NUM_WORKERS DATASET_NUM_PROC; do [[ ! -v "$v" ]] || args+=(-e "$v"); done
if [[ -n "${VISUAL_COST_FILE:-}" ]]; then cost=$(realpath "$VISUAL_COST_FILE"); test -f "$cost"; args+=(-v "$cost:/data/visual_cost.npz:ro" -e SWIFT_VISUAL_COST_FILE=/data/visual_cost.npz); fi
if [[ "$case_name" == qwen35-mock-* || -n "${MOCK_IMAGE_SOURCE:-}" ]]; then
    if [[ -z "${MOCK_IMAGE_TARGET:-}" ]]; then
        # Detect the original image reference directly from the cache.
        MOCK_IMAGE_TARGET=$(docker run --rm --entrypoint /opt/swift-deepspeed/swift_dev/bin/python \
            -v "$root:/repro:ro" -v "$data:/data/train:ro" "$image" /repro/mock_image_path.py)
    fi
    if [[ -n "$MOCK_IMAGE_TARGET" ]]; then
        if [[ -z "${MOCK_IMAGE_SOURCE:-}" ]]; then
            mkdir -p "$output/mock-input"
            tar -xOf "$root/mock-data.tar.gz" mock-data/mock-image.jpg > "$output/mock-input/mock-image.jpg"
            MOCK_IMAGE_SOURCE="$output/mock-input/mock-image.jpg"
        fi
        [[ -f "$MOCK_IMAGE_SOURCE" ]] || { echo 'Missing mock image file' >&2; exit 1; }
        args+=(-v "$(realpath "$MOCK_IMAGE_SOURCE"):$MOCK_IMAGE_TARGET:ro")
    fi
fi
# Optional path for a whole referenced image directory, preserving original paths.
if [[ -n "${EXTRA_IMAGE_SOURCE:-}" ]]; then : "${EXTRA_IMAGE_TARGET:?Set absolute original directory path}"; args+=(-v "$(realpath "$EXTRA_IMAGE_SOURCE"):$EXTRA_IMAGE_TARGET:ro"); fi
source "$root/source_mounts.sh"
exec docker run "${args[@]}" "$image" bash /repro/run_in_container.sh
