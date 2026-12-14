#!/usr/bin/env bash
# Image-local Qwen3-VL full BF16 SFT. No host Python or SWIFT source required.
set -eo pipefail
umask 022
ROOT=/repro
RUNTIME=/opt/swift-deepspeed
: "${MODEL:?Mount the model and set MODEL}"
: "${DATASET:?Mount a SWIFT Arrow cache and set DATASET}"
test -f "$MODEL/config.json"
test -f "$DATASET/state.json"
case "${VL_PRESET:-auto}" in
    auto)
        case "$(basename "$MODEL")" in
            *32B*) VL_PRESET=32b-b4 ;;
            *8B*) VL_PRESET=8b-a16 ;;
            *) echo 'Set VL_PRESET=8b-a16, 8b-b6, 32b-b4 or 32b-b3' >&2; exit 2 ;;
        esac ;;
esac
case "$VL_PRESET" in
    8b-a16|8b-b6)
        family=8b
        : "${MAX_LENGTH:=16384}" "${PACKING_LENGTH:=16384}"
        : "${DEEPSPEED_CONFIG:=$ROOT/configs/zero2_8b.json}"
        : "${SWIFT_SAC_TEXT_MODE:=expand_attn}" "${SWIFT_SAC_TEXT_MIB:=928}" "${SWIFT_SAC_TEXT_MAX_OP_MIB:=384}"
        : "${SWIFT_SAC_VISION_MODE:=attention}" "${SWIFT_SAC_VISION_MIB:=192}" "${SWIFT_SAC_VISION_MAX_OP_MIB:=192}"
        if [[ "$VL_PRESET" == 8b-b6 ]]; then
            # B6: experimental moment offload, 60.78% bare-metal steady MFU.
            : "${GRAD_ACCUM:=4}"
            : "${SWIFT_ADAMW_MOMENT_OFFLOAD:=1}" "${SWIFT_FUSED_BINARY_SWIGLU:=1}"
            : "${SWIFT_SAC_TEXT_EXTRA_LAYERS:=20}" "${SWIFT_SAC_TEXT_EXTRA_MIB:=320}" "${SWIFT_SAC_TEXT_EXTRA_MODE:=all_attn}"
        else
            : "${GRAD_ACCUM:=2}"
        fi ;;
    32b-b4|32b-b3)
        family=32b
        : "${MAX_LENGTH:=12288}" "${PACKING_LENGTH:=49152}"
        if [[ "$VL_PRESET" == 32b-b3 ]]; then : "${GRAD_ACCUM:=3}"; else : "${GRAD_ACCUM:=5}"; fi
        : "${DEEPSPEED_CONFIG:=$ROOT/configs/zero3_32b_cpuadam.json}"
        : "${SWIFT_SAC_TEXT_MODE:=expand}" "${SWIFT_SAC_TEXT_MIB:=0}" "${SWIFT_SAC_TEXT_MAX_OP_MIB:=2400}"
        : "${SWIFT_SAC_TEXT_EXTRA_LAYERS:=1}" "${SWIFT_SAC_TEXT_EXTRA_MIB:=4800}" "${SWIFT_SAC_VISION_MIB:=0}"
        : "${SWIFT_FUSED_BINARY_SWIGLU:=1}" "${SWIFT_DS_OPTIMIZER_COMPAT:=1}" "${SWIFT_DEEPSTACK_LEAF_COMPAT:=1}"
        : "${OMP_NUM_THREADS:=24}" ;;
    *) echo "Unknown VL_PRESET: $VL_PRESET" >&2; exit 2 ;;
esac
export VL_PRESET
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#devices[@]}}"
export NNODES="${NNODES:-1}" NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT="${MASTER_PORT:-29885}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-enp35s0f2}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-enp35s0f2}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-180}" HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export SWIFT_RANK_LOCAL_STREAMING=0 SWIFT_PACK_LENGTH="$MAX_LENGTH" SWIFT_IMAGE_BUDGET=1
export SWIFT_OPERATOR_SAC="${SWIFT_OPERATOR_SAC:-1}" SWIFT_SELECTIVE_CE="${SWIFT_SELECTIVE_CE:-1}"
export SWIFT_SELECTIVE_CE_CHUNK="${SWIFT_SELECTIVE_CE_CHUNK:-1024}"
export SWIFT_BALANCE_VISUAL_COST="${SWIFT_BALANCE_VISUAL_COST:-1}" SWIFT_BALANCE_WINDOW_BATCHES="${SWIFT_BALANCE_WINDOW_BATCHES:-64}"
# Preset assignments must be exported for plugin processes spawned by torchrun.
for v in SWIFT_SAC_TEXT_MODE SWIFT_SAC_TEXT_MIB SWIFT_SAC_TEXT_MAX_OP_MIB SWIFT_SAC_TEXT_EXTRA_LAYERS SWIFT_SAC_TEXT_EXTRA_MIB SWIFT_SAC_TEXT_EXTRA_MODE SWIFT_SAC_VISION_MODE SWIFT_SAC_VISION_MIB SWIFT_SAC_VISION_MAX_OP_MIB SWIFT_FUSED_BINARY_SWIGLU SWIFT_DS_OPTIMIZER_COMPAT SWIFT_DEEPSTACK_LEAF_COMPAT SWIFT_ADAMW_MOMENT_OFFLOAD; do
    [[ ! -v "$v" ]] || export "$v"
done
export HF_HOME="${HF_HOME:-/tmp/swift-hf}" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/tmp/swift-hf/datasets}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/swift-vl-triton}" TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/swift-vl-torch-extensions}"
export MAX_JOBS="${MAX_JOBS:-8}"
RUN_DIR="${RUN_DIR:-/output}"
mkdir -p "$RUN_DIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
P="$ROOT/plugins/$family"
PY="$RUNTIME/swift_dev/bin/python"
plugins=()
callbacks=(perf_log_model)
if [[ "${SWIFT_FUSED_BINARY_SWIGLU:-0}" == 1 ]]; then
    plugins+=("$ROOT/plugins/common/fused_binary_swiglu.py"); callbacks+=(binary_swiglu)
fi
if [[ "${SWIFT_DS_OPTIMIZER_COMPAT:-0}" == 1 ]]; then plugins+=("$P/ds_optimizer_compat.py"); fi
if [[ "${SWIFT_DEEPSTACK_LEAF_COMPAT:-0}" == 1 ]]; then
    plugins+=("$P/deepstack_leaf_compat.py"); callbacks+=(deepstack_leaf_compat)
fi
if [[ "${SWIFT_ADAMW_MOMENT_OFFLOAD:-0}" == 1 ]]; then plugins+=("$P/adamw_moment_offload.py"); fi
if [[ "$SWIFT_OPERATOR_SAC" == 1 ]]; then plugins+=("$P/selective_op_recompute.py"); callbacks+=(operator_recompute); fi
if [[ "$SWIFT_SELECTIVE_CE" == 1 ]]; then plugins+=("$P/selective_ce.py"); callbacks+=(selective_ce); fi
if [[ "$SWIFT_BALANCE_VISUAL_COST" == 1 ]]; then
    if [[ -z "${SWIFT_VISUAL_COST_FILE:-}" ]]; then
        export SWIFT_VISUAL_COST_FILE="/tmp/swift-vl-cost-${family}-node${NODE_RANK}.npz"
        "$PY" "$P/prepare_visual_cost.py" --dataset "$DATASET" --output "$SWIFT_VISUAL_COST_FILE"
    fi
    test -f "$SWIFT_VISUAL_COST_FILE"
    plugins+=("$P/balance_visual_cost.py")
fi
if [[ "${NPU_PROFILE:-0}" == 1 ]]; then
    export SWIFT_NPU_PROFILE_DIR="${SWIFT_NPU_PROFILE_DIR:-$RUN_DIR/profile/node$NODE_RANK}"
    plugins+=("$MS_SWIFT_ROOT/examples/ascend/train/qwen3_vl/npu_profile.py"); callbacks+=(npu_profile)
fi
plugin_args=(); if (( ${#plugins[@]} )); then plugin_args=(--external_plugins "${plugins[@]}"); fi
exec > >(tee "$RUN_DIR/train_node${NODE_RANK}.log") 2>&1
printf 'VL preset: %s\nModel: %s\nDataset: %s\nNode: %s/%s\n' "$VL_PRESET" "$MODEL" "$DATASET" "$NODE_RANK" "$NNODES"
npu-smi info
cd "$MS_SWIFT_ROOT"
"$PY" -m swift.cli.main sft \
    --model "$MODEL" --cached_dataset "$DATASET" "${plugin_args[@]}" \
    --streaming false --tuner_type full --torch_dtype bfloat16 \
    --freeze_llm false --freeze_vit false --freeze_aligner false --attn_impl flash_attn \
    --deepspeed "$DEEPSPEED_CONFIG" --max_steps "${MAX_STEPS:--1}" --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}" \
    --per_device_train_batch_size "${MBS:-1}" --gradient_accumulation_steps "$GRAD_ACCUM" \
    --gradient_checkpointing "${GRADIENT_CHECKPOINTING:-true}" \
    --gradient_checkpointing_kwargs "{\"use_reentrant\":${GC_REENTRANT:-false}}" \
    --vit_gradient_checkpointing "${VIT_GRADIENT_CHECKPOINTING:-true}" \
    --optim "${OPTIM:-adamw_torch_fused}" --learning_rate "${LR:-1e-5}" --warmup_ratio 0.05 \
    --max_length "$MAX_LENGTH" --packing_length "$PACKING_LENGTH" --truncation_strategy right \
    --packing true --padding_free true --dataset_num_proc "${DATASET_NUM_PROC:-8}" \
    --strict true --load_from_cache_file true --packing_num_proc 8 \
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-4}" --dataloader_persistent_workers true \
    --dataloader_prefetch_factor 2 --dataloader_multiprocessing_context spawn --split_dataset_ratio 0 \
    --logging_steps 1 --callbacks "${callbacks[@]}" --include_num_input_tokens_seen true --seed 42 \
    --save_strategy no --report_to none --output_dir "$RUN_DIR/output" --add_version false
