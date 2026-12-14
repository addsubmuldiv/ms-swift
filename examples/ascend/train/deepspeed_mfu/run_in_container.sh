#!/usr/bin/env bash
# Called by run.sh inside a released image. CASE selects historical experiment.
set -euo pipefail
: "${CASE:?Set CASE}"
export LR=1e-5
# Default to one epoch of the selected cache; positive MAX_STEPS is opt-in MFU short-run mode.
export MAX_STEPS="${MAX_STEPS:--1}" NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
[[ "$MAX_STEPS" == -1 || "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_STEPS must be -1 or a positive integer" >&2; exit 2; }
export NPU_PROFILE="${NPU_PROFILE:-0}"
export SWIFT_PROFILE_RANKS="${SWIFT_PROFILE_RANKS:-0,8}"
case "$CASE" in
  vl8b-full-single|vl8b-full-b6)
    export VL_PRESET=8b-a16
    : "${PACKING_LENGTH:=16384}" "${MBS:=1}"
    if [[ "$CASE" == vl8b-full-b6 ]]; then export VL_PRESET=8b-b6; : "${GRAD_ACCUM:=4}"; else : "${GRAD_ACCUM:=2}"; fi
    cmd=(bash /repro/launchers/train_vl.sh);;
  vl32b-full-single|vl32b-full-b3)
    export VL_PRESET=32b-b4
    : "${PACKING_LENGTH:=49152}" "${MBS:=1}"
    if [[ "$CASE" == vl32b-full-b3 ]]; then export VL_PRESET=32b-b3; : "${GRAD_ACCUM:=3}"; else : "${GRAD_ACCUM:=5}"; fi
    cmd=(bash /repro/launchers/train_vl.sh);;
  vl8b-full-dual)
    export MODEL_FAMILY=vl
    : "${PACKING_LENGTH:=16384}" "${MBS:=2}" "${GRAD_ACCUM:=3}"
    export DEEPSPEED_CONFIG=/repro/configs/vl8b_dual_zero1.json
    cmd=(bash /repro/launchers/train.sh);;
  vl32b-full-dual)
    export MODEL_FAMILY=vl
    : "${PACKING_LENGTH:=12288}" "${MBS:=1}" "${GRAD_ACCUM:=1}"
    export DEEPSPEED_CONFIG=/repro/configs/vl32b_dual_zero3.json
    cmd=(bash /repro/launchers/train.sh);;
  qwen35-mock-single|qwen35-mock-dual|qwen35-real-single|qwen35-real-dual)
    export MODEL_FAMILY=qwen35 LR=1e-6
    : "${MBS:=1}"
    export SWIFT_ASCENDC_GDN=1 SWIFT_ASCENDC_GROUPED_QK=1 SWIFT_QWEN35_FUSED_NORMS=1 SWIFT_CHUNKED_LINEAR_CE=1 SWIFT_LINEAR_CE_CHUNK_SIZE=1024
    export SWIFT_CHUNKED_CE=0
    case "$CASE" in
      qwen35-mock-single) export DEEPSPEED_CONFIG=/repro/configs/qwen35_32k_zero3.json; : "${PACKING_LENGTH:=32768}" "${GRAD_ACCUM:=3}";;
      qwen35-mock-dual) export DEEPSPEED_CONFIG=/repro/configs/qwen35_dual80k_zero3.json; : "${PACKING_LENGTH:=81920}" "${GRAD_ACCUM:=2}";;
      qwen35-real-single)
        export DEEPSPEED_CONFIG=/repro/configs/qwen35_real_single_zero3.json
        : "${PACKING_LENGTH:=16384}" "${GRAD_ACCUM:=1}"
        export SWIFT_ASCENDC_GROUPED_QK=0 SWIFT_QWEN35_FUSED_NORMS=0 SWIFT_CHUNKED_LINEAR_CE=0 SWIFT_CHUNKED_CE=1 SWIFT_CE_CHUNK_SIZE=256;;
      qwen35-real-dual) export DEEPSPEED_CONFIG=/repro/configs/qwen35_32k_zero3.json; : "${PACKING_LENGTH:=32768}" "${GRAD_ACCUM:=3}";;
    esac
    cmd=(bash /repro/launchers/train.sh);;
  vl8b-lora-single|vl8b-lora-dual|vl32b-lora-single|vl32b-lora-dual)
        : "${PACKING_LENGTH:=16384}" "${MBS:=1}" "${GRAD_ACCUM:=1}"
    export LORA_RANK=16 LORA_ALPHA=32 LORA_DROPOUT=0 GRADIENT_CHECKPOINTING=true VIT_GRADIENT_CHECKPOINTING=false GC_REENTRANT=false
    export SWIFT_BALANCE_VISUAL_COST=1 SWIFT_BALANCE_WINDOW_BATCHES=64 SWIFT_SELECTIVE_CE=1 SWIFT_FUSED_BINARY_SWIGLU=1 SWIFT_LORA_FUSED_ADD=1 SWIFT_OPERATOR_SAC=1 SWIFT_SAC_VISION_MIB=0
    export DEEPSPEED_CONFIG=/repro/lora/zero2_overlap_200m.json
    case "$CASE" in
      vl8b-*) family=8b; export SWIFT_SAC_TEXT_MODE=all_attn SWIFT_SAC_TEXT_MIB=1248 SWIFT_SAC_TEXT_MAX_OP_MIB=384 SWIFT_SAC_NO_GC_LAST=12;;
      vl32b-*) family=32b; export SWIFT_SAC_TEXT_MODE=attention SWIFT_SAC_TEXT_MIB=1 SWIFT_SAC_TEXT_MAX_OP_MIB=800 SWIFT_SAC_TEXT_EXTRA_LAYERS=4 SWIFT_SAC_TEXT_EXTRA_MIB=1850 SWIFT_SAC_TEXT_EXTRA_MODE=expand_attn;;
    esac
    cmd=(bash /repro/lora/train_lora.sh);;
  *) echo "Unknown CASE: $CASE" >&2; exit 2;;
esac
# A single length setting. The SWIFT CLI requires max_length as well; derive it from packing_length.
[[ "$PACKING_LENGTH" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid PACKING_LENGTH' >&2; exit 2; }
export PACKING_LENGTH MBS GRAD_ACCUM MAX_STEPS
export MAX_LENGTH="$PACKING_LENGTH"
printf 'CASE=%s; NNODES=%s; NODE_RANK=%s; PACKING_LENGTH=%s; MBS=%s; GAS=%s; STEPS=%s; EPOCHS=%s; LR=%s; PROFILE=%s\n' "$CASE" "${NNODES:-1}" "${NODE_RANK:-0}" "$PACKING_LENGTH" "$MBS" "$GRAD_ACCUM" "$MAX_STEPS" "$NUM_TRAIN_EPOCHS" "$LR" "$NPU_PROFILE"
printf 'Entrypoint: %s\n' "${cmd[*]}"; if [[ -n "${DEEPSPEED_CONFIG:-}" ]]; then test -f "$DEEPSPEED_CONFIG"; printf 'DeepSpeed config: %s\n' "$DEEPSPEED_CONFIG"; fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
# Adapt only records larger than the selected packing size, without modifying the shared cache.
if [[ "$CASE" == vl* ]]; then
    export IMAGE_MAX_TOKEN_NUM=1024 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    runtime=/tmp/swift-runtime-cache/train
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 /opt/swift-deepspeed/swift_dev/bin/python /repro/packing_training_view.py --model "$MODEL" --input "$DATASET" --output "$runtime" --packing-length "$PACKING_LENGTH" --workers "${RUNTIME_WORKERS:-8}"
    if [[ -f "$runtime/state.json" ]]; then
      export DATASET="$runtime"
      unset SWIFT_VISUAL_COST_FILE # old sidecar cannot be reused with adjusted metadata
    fi
    if [[ "$CASE" == *-lora-* && -z "${SWIFT_VISUAL_COST_FILE:-}" ]]; then
      export SWIFT_VISUAL_COST_FILE="/tmp/swift-lora-cost-${family}.npz"
      /opt/swift-deepspeed/swift_dev/bin/python "/repro/plugins/$family/prepare_visual_cost.py" --dataset "$DATASET" --output "$SWIFT_VISUAL_COST_FILE"
    fi
fi
# Original image entrypoint already initializes CANN and Python.
exec "${cmd[@]}"
