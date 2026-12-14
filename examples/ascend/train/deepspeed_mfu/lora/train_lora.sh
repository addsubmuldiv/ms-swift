#!/usr/bin/env bash
# Qwen3-VL-8B-Instruct: native map-style cached dataset, no rank-local streaming plugin.
set -eo pipefail
umask 022

SHARE_ROOT=/opt/swift-deepspeed
PLUGIN_ROOT=/repro/lora
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH="$SHARE_ROOT/swift_dev/bin:$PATH" CONDA_PREFIX="$SHARE_ROOT/swift_dev" PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$SHARE_ROOT/swift_dev/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MS_SWIFT_ROOT="$SHARE_ROOT/ms-swift-model-aware-mfu"
cd "$MS_SWIFT_ROOT"
export PYTHONPATH="$MS_SWIFT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#devices[@]}}"
export NNODES="${NNODES:-1}" NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-enp35s0f2}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-enp35s0f2}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-180}"
export MASTER_PORT="${MASTER_PORT:-29686}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/tmp/swift-hf}" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/tmp/swift-hf/datasets}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/swift-cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
# Use the model-aware callback's dense BF16 architecture peak lookup by default.
# An explicitly supplied DEVICE_TFLOPS remains supported by the callback.

: "${MODEL:?Set local model path}"
export SWIFT_RANK_LOCAL_STREAMING=0
: "${DATASET:?Set local dataset path}"
[[ -f "$DATASET/state.json" ]] || { echo "Offline cache missing: $DATASET" >&2; exit 1; }
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
MBS="${MBS:-2}"
: "${PACKING_LENGTH:?Set PACKING_LENGTH in the training launcher}"
MAX_LENGTH="$PACKING_LENGTH"
export SWIFT_PACK_LENGTH="$MAX_LENGTH"
export SWIFT_IMAGE_BUDGET=1
MAX_STEPS="${MAX_STEPS:--1}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
VIT_GRADIENT_CHECKPOINTING="${VIT_GRADIENT_CHECKPOINTING:-true}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-zero2}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
OPTIM="${OPTIM:-adamw_torch_fused}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-8}"
RUN_DIR="${RUN_DIR:-/output}"
mkdir -p "$RUN_DIR"
PROFILE_PLUGINS=()
PROFILE_CALLBACKS=()
if [[ "${SWIFT_LORA_FUSED_ADD:-0}" == 1 ]]; then
    PROFILE_PLUGINS+=("$PLUGIN_ROOT/lora_fused_add.py")
    PROFILE_CALLBACKS+=(lora_fused_add)
fi
if [[ "${SWIFT_DEEPSTACK_LEAF_COMPAT:-0}" == 1 ]]; then
    PROFILE_PLUGINS+=("$PLUGIN_ROOT/deepstack_leaf_compat.py")
    PROFILE_CALLBACKS+=(deepstack_leaf_compat)
fi
if [[ "${SWIFT_FUSED_BINARY_SWIGLU:-0}" == 1 ]]; then
    export PYTHONPATH="$SHARE_ROOT/qwen35_npu_deps/python:$PYTHONPATH"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/swift-vl-triton}"
    PROFILE_PLUGINS+=("$PLUGIN_ROOT/fused_binary_swiglu.py")
    PROFILE_CALLBACKS+=(binary_swiglu)
fi
if [[ "${SWIFT_SELECTIVE_CE:-0}" == 1 ]]; then
    PROFILE_PLUGINS+=("$PLUGIN_ROOT/selective_ce.py")
    PROFILE_CALLBACKS+=(selective_ce)
fi
if [[ "${SWIFT_BALANCE_VISUAL_COST:-0}" == 1 ]]; then
    : "${SWIFT_VISUAL_COST_FILE:?Set local sidecar path}"
    export SWIFT_VISUAL_COST_FILE
    PROFILE_PLUGINS+=("$PLUGIN_ROOT/balance_visual_cost.py")
fi
if [[ "${SWIFT_OPERATOR_SAC:-0}" == 1 ]]; then
    PROFILE_PLUGINS+=("$PLUGIN_ROOT/selective_op_recompute.py")
    PROFILE_CALLBACKS+=(operator_recompute)
fi
if [[ "${SWIFT_ADAPTIVE_GC:-0}" == 1 ]]; then
    PROFILE_PLUGINS+=("$PLUGIN_ROOT/adaptive_recompute.py")
    PROFILE_CALLBACKS+=(adaptive_recompute)
fi
if [[ "${SWIFT_NO_RECOMPUTE_LAST_LAYERS:-0}" != 0 ]]; then
    export SWIFT_NO_RECOMPUTE_LAST_LAYERS
    PROFILE_PLUGINS+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_vl/selective_recompute.py")
    PROFILE_CALLBACKS+=(selective_recompute)
fi
if [[ "${NPU_PROFILE:-0}" == 1 ]]; then
    export SWIFT_NPU_PROFILE_DIR="${SWIFT_NPU_PROFILE_DIR:-$SHARE_ROOT/profiles/$(basename "$RUN_DIR")}"
    PROFILE_PLUGINS+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_vl/npu_profile.py")
    PROFILE_CALLBACKS+=(npu_profile)
fi
PLUGIN_ARGS=()
if (("${#PROFILE_PLUGINS[@]}" > 0)); then
    PLUGIN_ARGS=(--external_plugins "${PROFILE_PLUGINS[@]}")
fi
exec > >(tee "$RUN_DIR/train_node${NODE_RANK}.log") 2>&1

printf 'Run directory: %s\nHost: %s\nNPU: %s\n' "$RUN_DIR" "$(hostname)" "$ASCEND_RT_VISIBLE_DEVICES"
printf 'Model: %s\nDataset: %s\n' "$MODEL" "$DATASET"
printf 'Baseline Git commit: %s\nMFU feature patch: f2217456aa32ce696ddd7a693213ea80dfdb036e\nPython: %s\n' "9a1155e53a0ba136c4cbeebf4dd9fb7e9b80b541" "$(command -v python)"
npu-smi info

GC_ARGS=()
if [[ -n "${GC_REENTRANT:-}" ]]; then GC_ARGS+=(--gradient_checkpointing_kwargs "{\"use_reentrant\":$GC_REENTRANT}"); fi
"$SHARE_ROOT/swift_dev/bin/python" -m swift.cli.main sft \
    --model "$MODEL" \
    --cached_dataset "$DATASET" \
    "${PLUGIN_ARGS[@]}" \
    --streaming false \
    --tuner_type lora \
    --lora_rank "${LORA_RANK:-16}" --lora_alpha "${LORA_ALPHA:-32}" --lora_dropout "${LORA_DROPOUT:-0}" --target_modules all-linear \
    --torch_dtype bfloat16 \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner true \
    --attn_impl flash_attn \
    --deepspeed "$DEEPSPEED_CONFIG" \
    --max_steps "$MAX_STEPS" --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}" \
    --per_device_train_batch_size "$MBS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --gradient_checkpointing "$GRADIENT_CHECKPOINTING" \
    "${GC_ARGS[@]}" \
    --vit_gradient_checkpointing "$VIT_GRADIENT_CHECKPOINTING" \
    --optim "$OPTIM" \
    --learning_rate "${LR:-1e-5}" \
    --warmup_ratio 0.05 \
    --max_length "$MAX_LENGTH" \
    --packing_length "$PACKING_LENGTH" \
    --truncation_strategy right \
    --packing true \
    --padding_free true \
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
