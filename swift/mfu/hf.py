# Copyright (c) ModelScope Contributors. All rights reserved.
"""Transformers / TRL trainer adaptation for model-aware MFU."""
import torch
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module

from .adapters import adapters_enabled
from .estimator import TransformerFlopsEstimator
from .execution import hf_mfu_execution
from .session import TorchMfuRuntime, build_mfu_session, mfu_compute_dtype


class ModelWorkObserver:
    """Count actual model calls in an optimization scope, including reference forwards."""

    def __init__(self, session):
        self.session = session
        self.handles = []
        self.inputs = {}

    def remember(self, inputs):
        if not self.session.in_training_scope or not isinstance(inputs, dict):
            return
        for key, value in inputs.items():
            if isinstance(value, dict):
                self.remember(value)
            elif key.endswith('input_ids') and isinstance(value, torch.Tensor):
                prefix = key[:-len('input_ids')]
                meta = {
                    name: inputs[prefix + name]
                    for name in ('text_position_ids', 'seq_lens') if inputs.get(prefix + name) is not None
                }
                self.inputs[id(value)] = (value, meta)

    def reset(self):
        self.inputs.clear()

    def watch_reference(self, model):
        execution, unused = hf_mfu_execution(model.config, model)
        estimator = TransformerFlopsEstimator(model.config, execution)
        self.watch(model, estimator, reference=True, unused=unused)
        from .vision import install_vision
        install_vision(self.session, model.config, [model], forward_only=True)

    def watch_value(self, model):
        execution, unused = hf_mfu_execution(model.config, model)
        execution = replace(execution, output_size=model.config.num_labels)
        estimator = TransformerFlopsEstimator(model.config, execution)
        if any(hasattr(module, 'lora_A') for module in model.modules()):
            from .lora import LoraFlopsProbe
            probe = LoraFlopsProbe([model],
                                   model.config,
                                   self.session.runtime,
                                   unused,
                                   execution=execution,
                                   session=self.session)
            self.session.additional_probes.append((estimator, probe))
        backbone = getattr(model, model.base_model_prefix)
        self.watch(backbone, estimator)

    def watch(self, model, estimator, reference=False, unused=()):
        adapters = [m for m in model.modules() if hasattr(m, 'lora_A')]
        probed = False

        def capture(module, args, kwargs):
            nonlocal probed
            if not self.session.in_training_scope:
                return
            inputs = dict(kwargs)
            if args:
                inputs.setdefault('input_ids', args[0])
            ids = inputs.get('input_ids')
            entry = self.inputs.get(id(ids))
            if entry is not None and entry[0] is ids:
                inputs.update(entry[1])
            enabled = any(adapters_enabled(m) for m in adapters)
            if reference and enabled and not probed:
                from .lora import LoraFlopsProbe
                probe = LoraFlopsProbe([model],
                                       model.config,
                                       self.session.runtime,
                                       unused,
                                       execution=estimator.execution,
                                       forward_only=True,
                                       session=self.session)
                self.session.additional_probes.append((estimator, probe))
                probed = True
            self.session.capture(
                inputs, estimator=estimator, forward_only=not torch.is_grad_enabled(), adapters=enabled)

        self.handles.append(model.register_forward_pre_hook(capture, with_kwargs=True, prepend=True))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


@contextmanager
def ppo_optimization_scope(trainer):
    """Scope TRL PPO's optimization loop without copying its rollout/training loop."""
    session = trainer._mfu
    accumulate = trainer.accelerator.accumulate
    args = trainer.args
    # TRL runs these contiguous optimization microbatches after each rollout.
    local_batch_size = getattr(args, 'local_batch_size', None)
    mini_batches = (
        len(range(0, local_batch_size, args.local_mini_batch_size))
        if local_batch_size is not None else args.num_mini_batches)
    microbatches = len(range(0, args.local_mini_batch_size, args.per_device_train_batch_size))
    per_rollout = args.num_ppo_epochs * mini_batches * microbatches
    completed = 0

    @contextmanager
    def optimization(*models):
        nonlocal completed
        with accumulate(*models):
            session.resume()
            with session.training_microbatch():
                yield
            completed += 1
            if completed == per_rollout:
                session.pause()
                completed = 0

    trainer.accelerator.accumulate = optimization
    try:
        yield
    finally:
        trainer.accelerator.accumulate = accumulate
    session.pause()


def hf_mfu_precision(trainer, policy):
    precision = getattr(trainer.accelerator, 'mixed_precision', None) if hasattr(trainer, 'accelerator') else None
    if precision in (None, 'no'):
        precision = 'bf16' if getattr(trainer.args, 'bf16', False) else None
        if getattr(trainer.args, 'fp16', False):
            precision = 'fp16'
    if precision in (None, 'no'):
        dtype = policy.dtype
    else:
        dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(precision)
    return mfu_compute_dtype(policy.config, dtype)


def create_hf_mfu_session(trainer):
    from swift.template import Template
    from swift.trainers.seq2seq_trainer import Seq2SeqTrainer

    rlhf = False
    if type(trainer) is not Seq2SeqTrainer:
        for module, name in (('dpo', 'DPO'), ('kto', 'KTO'), ('orpo', 'ORPO'), ('reward', 'Reward'), ('grpo', 'GRPO'),
                             ('gkd', 'GKD'), ('ppo', 'PPO')):
            if type(trainer).__module__ == f'swift.rlhf_trainers.{module}_trainer':
                rlhf = type(trainer) is getattr(import_module(type(trainer).__module__), f'{name}Trainer')
                break
    if type(trainer) is not Seq2SeqTrainer and not rlhf:
        raise ValueError('This trainer requires a dedicated perf_log_model execution adapter.')
    if rlhf and getattr(trainer.args, 'ref_adapter_name', None):
        raise ValueError('Switching reference adapters on the policy requires a separate MFU adapter plan.')
    if getattr(trainer.args, 'n_gpu', 1) > 1:
        raise ValueError('Use one process per device for perf_log_model.')
    unwrap = trainer.accelerator.unwrap_model
    model = unwrap(trainer.model)
    has_ppo_wrapper = hasattr(model, 'policy') and hasattr(model, 'value_model')
    policy = model.policy if has_ppo_wrapper else model
    value_model = model.value_model if has_ppo_wrapper else None
    devices = {str(x) for x in getattr(policy, 'hf_device_map', {}).values()} - {'cpu', 'disk'}
    if len(devices) > 1:
        raise ValueError('Model-parallel device_map MFU is not yet supported.')
    if type(trainer.template).compute_sft_loss is not Template.compute_sft_loss:
        raise ValueError('Custom compute_sft_loss requires a dedicated MFU adapter.')
    runtime = TorchMfuRuntime(trainer.args.device, hf_mfu_precision(trainer, policy))
    representative = True
    if getattr(trainer.template, 'sequence_parallel_size', 1) > 1:
        from swift.sequence_parallel import sequence_parallel
        representative = sequence_parallel.sp_rank == 0 and sequence_parallel.rp_rank in (-1, 0)
    session = build_mfu_session(
        trainer.args, policy.config, policy, trainer.template, runtime, representative=representative, rlhf=rlhf)
    try:
        if rlhf:
            observer = ModelWorkObserver(session)
            session.model_observer = observer
            observer.watch(policy, session.estimator)
            seen = {id(policy)}
            for name in ('ref_model', 'teacher_model'):
                reference = getattr(trainer, name, None)
                if reference is not None:
                    reference = unwrap(reference)
                    if id(reference) not in seen:
                        observer.watch_reference(reference)
                        seen.add(id(reference))
            if value_model is not None:
                observer.watch_value(value_model)
    except BaseException as error:
        session.close(training_error=error)
        raise
    return session
