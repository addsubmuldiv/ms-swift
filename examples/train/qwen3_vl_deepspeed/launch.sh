#!/usr/bin/env bash
set -euo pipefail
size=$1
mode=$2
export NNODES=$3 NPROC_PER_NODE="${NPROC_PER_NODE:-8}" MASTER_PORT="${MASTER_PORT:-29500}"
if [[ $NNODES == 2 ]]; then
    : "${MASTER_ADDR:?Set rank 0 host address}" "${NODE_RANK:?Set NODE_RANK to 0 or 1}"
    [[ $NODE_RANK == 0 || $NODE_RANK == 1 ]] || { echo 'Invalid NODE_RANK' >&2; exit 2; }
    export MASTER_ADDR NODE_RANK
else
    export NODE_RANK=0 MASTER_ADDR=127.0.0.1
fi
repo=$(realpath "$(dirname "$0")/../../..")
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" IMAGE_MAX_TOKEN_NUM=1024
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
case "$size-$mode" in
    8b-full) zero=zero2; freeze=false ;;
    8b-lora) zero=zero2; freeze=true ;;
    32b-full) zero=zero3; freeze=false ;;
    32b-lora) zero=zero3; freeze=true ;;
    *) exit 2 ;;
esac
extra=()
if [[ $mode == lora ]]; then
    if [[ ${4:-} == dahua ]]; then
        extra=(--lora_rank "$LORA_RANK" --lora_alpha "$LORA_ALPHA" --lora_dropout "$LORA_DROPOUT" --target_modules all-linear)
    else
        extra=(--lora_rank 16 --lora_alpha 32 --lora_dropout 0 --target_modules all-linear)
    fi
fi
output=${OUTPUT_DIR:-"$PWD/outputs/$size-$mode-${NNODES}node-$MASTER_PORT"}
data=$DATASET_PATH
if [[ ${DRY_RUN:-0} != 1 ]]; then
    [[ -f "$MODEL_PATH/config.json" && -f "$data/state.json" ]] || {
        echo 'Check MODEL_PATH and DATASET_PATH (Arrow train directory)' >&2; exit 2;
    }
    python -c 'import torch, sys; assert torch.cuda.device_count() >= int(sys.argv[1]), "Not enough visible GPUs"' "$NPROC_PER_NODE"
    # Each host prepares its own temporary view before torchrun. Preserve the original cache.
    temp=$(mktemp -d)
    trap 'rm -rf "$temp"' EXIT
    python -m swift.dataset.qwen3_vl_cache \
        --model "$MODEL_PATH" --input "$data" --output "$temp/train" --packing-length "$PACKING_LENGTH"
    if [[ -f "$temp/train/state.json" ]]; then data="$temp/train"; fi
fi
cmd=(python -m swift.cli.main sft --model "$MODEL_PATH" --model_type qwen3_vl --cached_dataset "$data"
    --tuner_type "$mode" "${extra[@]}" --freeze_llm false --freeze_vit "$freeze" --freeze_aligner "$freeze"
    --torch_dtype bfloat16 --bf16 true --attn_impl flash_attn --deepspeed "${DEEPSPEED:-$zero}"
    --packing true --padding_free true --packing_length "$PACKING_LENGTH" --max_length "$PACKING_LENGTH"
    --truncation_strategy right --gradient_checkpointing true --gradient_checkpointing_kwargs '{"use_reentrant":false}'
    --vit_gradient_checkpointing "$([[ $mode == full ]] && echo true || echo false)"
    --per_device_train_batch_size "${MBS:-1}" --gradient_accumulation_steps "${GRAD_ACCUM:-1}"
    --optim adamw_torch_fused --learning_rate "${LR:-1e-5}" --warmup_ratio 0.05
    --dataloader_num_workers 4 --dataloader_persistent_workers true --dataloader_prefetch_factor 2
    --dataset_num_proc 8 --packing_num_proc 8 --split_dataset_ratio 0 --strict true
    --max_steps "${MAX_STEPS:--1}" --num_train_epochs 1 --callbacks perf_log_model
    --include_num_input_tokens_seen true --logging_steps 1 --save_strategy no --report_to none
    --output_dir "$output" --add_version false)
printf 'NNODES=%s NODE_RANK=%s NPROC_PER_NODE=%s MASTER=%s:%s\n' "$NNODES" "$NODE_RANK" "$NPROC_PER_NODE" "$MASTER_ADDR" "$MASTER_PORT"
printf '%q ' "${cmd[@]}"; echo
if [[ ${DRY_RUN:-0} != 1 ]]; then "${cmd[@]}"; fi
