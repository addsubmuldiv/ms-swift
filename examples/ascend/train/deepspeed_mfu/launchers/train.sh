#!/usr/bin/env bash
# Qwen3.5-35B-A3B: native map-style cached dataset, no rank-local streaming plugin.
set -eo pipefail
umask 022

# Image-local runtime; mount model, data and output separately.
SHARE_ROOT=/opt/swift-deepspeed
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH="$SHARE_ROOT/swift_dev/bin:$PATH"
export CONDA_PREFIX="$SHARE_ROOT/swift_dev" PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$SHARE_ROOT/swift_dev/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MS_SWIFT_ROOT="$SHARE_ROOT/ms-swift-model-aware-mfu"

cd "$MS_SWIFT_ROOT"
export PYTHONPATH="$SHARE_ROOT/qwen35_npu_deps/python:$MS_SWIFT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${SWIFT_FLA_USER_WY:-0}" == 1 ]]; then
    export PYTHONPATH="$SHARE_ROOT/qwen35_npu_deps/fla_main_42dd48c_user_wy:$PYTHONPATH"
fi

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#devices[@]}}"
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29713}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-enp35s0f2}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-enp35s0f2}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-180}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/qwen35_mfu_triton_cache}"
# Conservative FLA tiling budget: A5 WY backward overflows at the detected physical UB.
export ASCEND_UB_CAPACITY_BITS="${ASCEND_UB_CAPACITY_BITS:-524288}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/tmp/swift-hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/swift-cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
# Use the model-aware callback's dense BF16 architecture peak lookup by default.
# An explicitly supplied DEVICE_TFLOPS remains supported by the callback.

: "${MODEL:?Set MODEL to the mounted model directory}"
case "${MODEL_FAMILY:-$(basename "$MODEL")}" in
    Qwen3.5*|qwen35)
        export SWIFT_ASCENDC_GDN="${SWIFT_ASCENDC_GDN:-1}" SWIFT_ASCENDC_GROUPED_QK="${SWIFT_ASCENDC_GROUPED_QK:-1}"
        export SWIFT_QWEN35_FUSED_NORMS="${SWIFT_QWEN35_FUSED_NORMS:-1}" SWIFT_CHUNKED_LINEAR_CE="${SWIFT_CHUNKED_LINEAR_CE:-1}" ;;
    *) ;;
esac
export SWIFT_RANK_LOCAL_STREAMING=0
: "${DATASET:?Set DATASET to the mounted Arrow dataset directory}"
[[ -f "$DATASET/state.json" ]] || { echo "Offline cache missing: $DATASET" >&2; exit 1; }
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
MBS="${MBS:-1}"
MAX_LENGTH="${MAX_LENGTH:-16384}"
PACKING_LENGTH="${PACKING_LENGTH:-$MAX_LENGTH}"
# Keep MAX_LENGTH equal to offline cache preprocessing length; packing may be larger.
export SWIFT_PACK_LENGTH="$MAX_LENGTH"
export SWIFT_IMAGE_BUDGET=1
MAX_STEPS="${MAX_STEPS:--1}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
VIT_GRADIENT_CHECKPOINTING="${VIT_GRADIENT_CHECKPOINTING:-true}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$SHARE_ROOT/zero3_overlap.json}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
OPTIM="${OPTIM:-adamw_torch_fused}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-8}"
RUN_DIR="${RUN_DIR:-/output}"
mkdir -p "$RUN_DIR"
PROFILE_PLUGINS=()
PROFILE_CALLBACKS=()
if [[ "${SWIFT_ASCENDC_GDN:-0}" == 1 ]]; then
    export PYTHONPATH="$SHARE_ROOT/qwen35_npu_deps/ascendc_adapter:$PYTHONPATH"
    # The target-directory installation does not execute wheel .pth files.
    export ASCEND_CUSTOM_OPP_PATH="$SHARE_ROOT/qwen35_npu_deps/python/fla_npu/opp/vendors/fla_npu_transformer:$SHARE_ROOT/qwen35_npu_deps/python/fla_npu/opp/vendors/fla_npu_transformer/op_api/lib${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    PROFILE_PLUGINS+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_5/qwen35_ascendc_gdn.py")
fi
if [[ "${SWIFT_QWEN35_FUSED_NORMS:-0}" == 1 ]]; then
    export SWIFT_QWEN35_FUSED_NORMS
    PROFILE_PLUGINS+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_5/qwen35_fused_norms.py")
fi
if [[ "${SWIFT_CHUNKED_LINEAR_CE:-0}" == 1 ]]; then
    export SWIFT_CHUNKED_LINEAR_CE SWIFT_LINEAR_CE_CHUNK_SIZE="${SWIFT_LINEAR_CE_CHUNK_SIZE:-1024}"
    PROFILE_PLUGINS+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_5/chunked_linear_ce.py")
fi
if [[ "${SWIFT_CHUNKED_CE:-0}" == 1 ]]; then
    export SWIFT_CHUNKED_CE SWIFT_CE_CHUNK_SIZE="${SWIFT_CE_CHUNK_SIZE:-256}"
    PROFILE_PLUGINS+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_5/chunked_causal_ce.py")
fi
if [[ "${SWIFT_NO_RECOMPUTE_LAST_LAYERS:-0}" != 0 ]]; then
    export SWIFT_NO_RECOMPUTE_LAST_LAYERS
    PROFILE_PLUGINS+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_vl/selective_recompute.py")
    PROFILE_CALLBACKS+=(selective_recompute)
fi
if [[ "${NPU_PROFILE:-0}" == 1 ]]; then
    export SWIFT_NPU_PROFILE_DIR="$RUN_DIR/profile/node${NODE_RANK}"
    PROFILE_PLUGINS+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_vl/npu_profile.py")
    PROFILE_CALLBACKS+=(npu_profile)
fi
PLUGIN_ARGS=()
if (("${#PROFILE_PLUGINS[@]}" > 0)); then
    PLUGIN_ARGS=(--external_plugins "${PROFILE_PLUGINS[@]}")
fi
exec > >(tee "$RUN_DIR/train_node${NODE_RANK}.log") 2>&1

printf 'Run directory: %s\nHost: %s\nNPU: %s\n' "$RUN_DIR" "$(hostname)" "$ASCEND_RT_VISIBLE_DEVICES"
printf 'Node rank: %s/%s, master: %s:%s\n' "$NODE_RANK" "$NNODES" "$MASTER_ADDR" "$MASTER_PORT"
printf 'Model: %s\nDataset: %s\n' "$MODEL" "$DATASET"
printf 'Baseline Git commit: %s\nMFU feature patch: f2217456aa32ce696ddd7a693213ea80dfdb036e\nPython: %s\n' "9a1155e53a0ba136c4cbeebf4dd9fb7e9b80b541" "$(command -v python)"
npu-smi info

"$SHARE_ROOT/swift_dev/bin/python" -m swift.cli.main sft \
    --model "$MODEL" \
    --cached_dataset "$DATASET" \
    "${PLUGIN_ARGS[@]}" \
    --streaming false \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --freeze_llm false \
    --freeze_vit false \
    --freeze_aligner false \
    --attn_impl flash_attn \
    --deepspeed "$DEEPSPEED_CONFIG" \
    --max_steps "$MAX_STEPS" --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}" \
    --per_device_train_batch_size "$MBS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --gradient_checkpointing "$GRADIENT_CHECKPOINTING" \
    --vit_gradient_checkpointing "$VIT_GRADIENT_CHECKPOINTING" \
    --optim "$OPTIM" \
    --learning_rate "${LR:-1e-5}" \
    --warmup_ratio 0.05 \
    --max_length "$MAX_LENGTH" \
    --packing_length "$PACKING_LENGTH" \
    --truncation_strategy right \
    --packing "${PACKING:-true}" \
    --padding_free "${PADDING_FREE:-true}" \
    --dataset_num_proc "$DATASET_NUM_PROC" \
    --strict true \
    --load_from_cache_file true \
    --packing_num_proc 8 \
    --dataloader_num_workers "$DATALOADER_NUM_WORKERS" \
    --dataloader_persistent_workers true \
    --dataloader_prefetch_factor 2 \
    --dataloader_multiprocessing_context spawn \
    --split_dataset_ratio 0 \
    --logging_steps 1 \
    --callbacks perf_log_model "${PROFILE_CALLBACKS[@]}" \
    --include_num_input_tokens_seen true \
    --seed 42 \
    --save_strategy no \
    --report_to none \
    --output_dir "$RUN_DIR/output" \
    --add_version false
