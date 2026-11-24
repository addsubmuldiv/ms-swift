# Copyright (c) ModelScope Contributors. All rights reserved.
"""Transformers trainer adaptation for model-aware MFU."""
import torch

from .session import TorchMfuRuntime, build_mfu_session


def hf_mfu_precision(trainer, policy):
    precision = getattr(trainer.accelerator, 'mixed_precision', None) if hasattr(trainer, 'accelerator') else None
    if precision in (None, 'no'):
        precision = 'bf16' if getattr(trainer.args, 'bf16', False) else None
        if getattr(trainer.args, 'fp16', False):
            precision = 'fp16'
    if precision in (None, 'no'):
        return policy.dtype
    return {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(precision)


def create_hf_mfu_session(trainer):
    from swift.template import Template
    from swift.trainers.seq2seq_trainer import Seq2SeqTrainer

    if type(trainer) is not Seq2SeqTrainer:
        raise ValueError('This trainer requires a dedicated perf_log_model execution adapter.')
    if getattr(trainer.args, 'n_gpu', 1) > 1:
        raise ValueError('Use one process per device for perf_log_model.')
    model = trainer.accelerator.unwrap_model(trainer.model)
    devices = {str(x) for x in getattr(model, 'hf_device_map', {}).values()} - {'cpu', 'disk'}
    if len(devices) > 1:
        raise ValueError('Model-parallel device_map MFU is not yet supported.')
    if type(trainer.template).compute_sft_loss is not Template.compute_sft_loss:
        raise ValueError('Custom compute_sft_loss requires a dedicated MFU adapter.')
    runtime = TorchMfuRuntime(trainer.args.device, hf_mfu_precision(trainer, model))
    representative = True
    if getattr(trainer.template, 'sequence_parallel_size', 1) > 1:
        from swift.sequence_parallel import sequence_parallel
        representative = sequence_parallel.sp_rank == 0 and sequence_parallel.rp_rank in (-1, 0)
    return build_mfu_session(
        trainer.args, model.config, model, trainer.template, runtime, representative=representative)
