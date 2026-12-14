# Copyright (c) ModelScope Contributors. All rights reserved.
"""Megatron-Core trainer, RLHF observer, and MTP adaptation for model-aware MFU."""
import copy
import torch
import torch.distributed as dist
from contextlib import contextmanager
from importlib import import_module
from megatron.core import mpu

from swift.utils import get_device
from .adapters import adapters_enabled
from .estimator import DSA_TYPES, HYBRID_TYPES, FlopsExecution, MtpFlopsEstimator, TransformerFlopsEstimator
from .execution import language_model, megatron_attention_windows, megatron_mfu_execution, text_config
from .lora import LoraFlopsProbe
from .session import (MfuProbe, TorchMfuRuntime, build_mfu_session, capture_workload, run_mfu_cleanups,
                      validate_mfu_ranks, validate_moe_execution)


def _mtp_module(model):
    mtp = getattr(language_model(model), 'mtp', None)
    if mtp is not None:
        return mtp
    if callable(getattr(model, 'get_base_model', None)):
        model = model.get_base_model()
    return getattr(model, 'mtp', None) or getattr(getattr(model, 'language_model', None), 'mtp', None)


def capture_megatron_workload(inputs, text_position_ids=None, padding_free=False, sliding_window=None):
    mask = inputs.get('attention_mask')
    ids = inputs.get('input_ids')
    if not padding_free and isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and mask.ndim == 4:
        if ids is None or mask.shape != (ids.shape[0], 1, ids.shape[1], ids.shape[1]):
            raise ValueError('MFU requires the original unpartitioned Megatron causal mask.')
        # The collator's 2D mask includes per-sample CP alignment padding.
        # Its 4D blocked mask still records the original valid key positions.
        inputs = dict(inputs)
        inputs['attention_mask_2d'] = ~mask[:, 0, -1, :]
    return capture_workload(inputs, text_position_ids, padding_free, sliding_window)


class MegatronModelWorkObserver:
    """Associate pre-CP workload statistics with actual policy/reference calls."""

    def __init__(self, session, trainer):
        self.session = session
        self.prepared = {}
        self.handles = []
        self._disabled_depth = 0
        self._patched_peft = []
        if trainer.args.mcore_ref_adapter or trainer.args.ref_adapters:
            raise ValueError('MFU for a distinct Megatron reference adapter requires its own adapter-selection plan.')
        try:
            self._track_disable_adapter(getattr(trainer, 'peft_models', ()))
            self.watch(trainer.unwrapped_models)
            self.watch(getattr(trainer, 'ref_models', ()), is_ref=True)
        except BaseException as error:
            run_mfu_cleanups(self.close, training_error=error)
            raise

    def _track_disable_adapter(self, peft_models):
        for model in peft_models[:1]:
            orig = getattr(model, 'disable_adapter', None)
            if not callable(orig):
                continue
            had_attr = 'disable_adapter' in model.__dict__
            prev = model.__dict__.get('disable_adapter')

            @contextmanager
            def wrapped(orig=orig):
                self._disabled_depth += 1
                try:
                    with orig():
                        yield
                finally:
                    self._disabled_depth -= 1

            model.disable_adapter = wrapped
            self._patched_peft.append((model, had_attr, prev))

    def prepare(self, inputs, chunk):
        if not self.session.in_training_scope or not self.session.representative or chunk != 0:
            return None
        try:
            return self.session.workload_capture(inputs, None, self.session.padding_free,
                                                 self.session.estimator.sliding_window)
        except ValueError:
            return False

    def bind(self, inputs, work):
        if work is not None:
            ids = inputs.get('input_ids')
            self.prepared[id(ids)] = (ids, work)

    def watch(self, models, *, is_ref=False):
        if not models:
            return
        adapters = [m for chunk in models for m in chunk.modules() if hasattr(m, 'lora_A')]
        model = models[0]

        def capture(module, args, kwargs, adapters=adapters, is_ref=is_ref):
            if not self.session.in_training_scope or not self.session.representative:
                return
            ids = kwargs.get('input_ids', args[0] if args else None)
            entry = self.prepared.get(id(ids))
            work = entry[1] if entry is not None and entry[0] is ids else None
            if work is None or work is False:
                self.session.mark_window_invalid()
                return
            if is_ref or self._disabled_depth > 0:
                enabled = False
            elif adapters:
                enabled = any(adapters_enabled(m) for m in adapters)
            else:
                enabled = self.session.lora_probe is not None or self.session.estimator.lora is not None
            self.session.record_workload(
                work, estimator=self.session.estimator, forward_only=not torch.is_grad_enabled(), adapters=enabled)

        self.handles.append(model.register_forward_pre_hook(capture, with_kwargs=True, prepend=True))

    def reset(self):
        self.prepared.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for model, had_attr, prev in self._patched_peft:
            if had_attr:
                model.disable_adapter = prev
            elif 'disable_adapter' in model.__dict__:
                del model.disable_adapter
        self._patched_peft.clear()


def _mtp_descriptor(layer):
    inner = layer.mtp_model_layer
    attention = inner.self_attention
    core = getattr(attention, 'core_attention', attention)
    return dict(
        moe=hasattr(inner.mlp, 'experts'),
        linear=hasattr(attention, 'gated_delta_rule'),
        layer_number=inner.layer_number,
        indexer=getattr(core, 'indexer', None) is not None and not getattr(core, 'skip_topk', False),
        indexer_reuse=bool(getattr(core, 'skip_topk', False)),
        absorbed=hasattr(attention, 'linear_kv_up_proj') and getattr(attention, 'key_hidden_size', 0) is None)


def _mtp_config(config, descriptor):
    config = copy.deepcopy(text_config(config))
    config.num_hidden_layers = 1
    config.first_k_dense_replace = 0 if descriptor['moe'] else 1
    config.mlp_only_layers = [] if descriptor['moe'] else [0]
    config.decoder_sparse_step = 1
    if getattr(config, 'mlp_layer_types', None) is not None:
        config.mlp_layer_types = ['sparse' if descriptor['moe'] else 'dense']
    if getattr(config, 'layer_types', None) is not None or config.model_type in HYBRID_TYPES:
        config.layer_types = ['linear_attention' if descriptor['linear'] else 'full_attention']
    if getattr(config, 'indexer_types', None) is not None:
        config.indexer_types = ['full']
    if getattr(config, 'ple_layer_ids', None) is not None:
        config.ple_layer_ids = []
    return config


class MtpExecutionProbe(MfuProbe):
    """Activate MTP FLOPs and finalize MTP LoRA probes only when MTP actually executes."""
    affects_estimator = True

    def __init__(self, session, mtp_estimator, models, mtp_probes, ref_models=()):
        self.session = session
        self.mtp_estimator = mtp_estimator
        self.mtp_probes = mtp_probes
        self.observed = False
        self.policy_grad_observed = False
        self.closed = False
        self._count_calls = not dist.is_initialized() or (mpu.get_tensor_model_parallel_rank() == 0
                                                          and mpu.get_context_parallel_rank() == 0)
        self._pending_mtp_calls = 0
        self._window_mtp_calls = 0
        self.handles = []
        self._policy_modules = {id(mtp) for model in models if (mtp := _mtp_module(model)) is not None}
        self._modules = [mtp for model in (*models, *ref_models) if (mtp := _mtp_module(model)) is not None]
        for module in self._modules:
            self.handles.append(module.register_forward_pre_hook(self._observe))

    def _observe(self, module, args):
        if not self.session.in_training_scope:
            return
        if not self.closed:
            self.observed = True
            if id(module) in self._policy_modules and torch.is_grad_enabled():
                self.policy_grad_observed = True
        if self._count_calls:
            self._pending_mtp_calls += 1

    def commit_microbatch(self):
        self._window_mtp_calls += self._pending_mtp_calls

    def reset_microbatch(self):
        self._pending_mtp_calls = 0

    def validate_window(self):
        mtp_calls = self._window_mtp_calls
        model_calls = self.session._window_model_calls
        self._window_mtp_calls = 0
        if dist.is_initialized():
            counts = torch.tensor([mtp_calls, model_calls], dtype=torch.int32, device=self.session.runtime.device)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            mtp_calls, model_calls = counts.tolist()
        if self.mtp_estimator.active and mtp_calls != model_calls:
            self.session.mark_window_invalid('MTP execution count did not match model forward calls in this window.')
        elif not self.mtp_estimator.active and mtp_calls > 0:
            self.session.mark_window_invalid('MTP executed after being inactive during MFU plan capture.')

    def finish(self):
        if self.closed:
            return
        try:
            executed, policy_grad_executed = self.observed, self.policy_grad_observed
            if dist.is_initialized():
                flags = torch.tensor([int(executed), int(policy_grad_executed)],
                                     dtype=torch.int32,
                                     device=self.session.runtime.device)
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
                executed, policy_grad_executed = (bool(x) for x in flags.tolist())
            if executed and (policy_grad_executed or not self.mtp_probes):
                self.mtp_estimator.active = True
                for estimator, probe in self.mtp_probes:
                    if not probe.closed:
                        estimator.lora = probe.finish()
                        probe.watch_input_gradients(self.session.invalidate_window)
            else:
                self.mtp_estimator.active = False
                for _, probe in self.mtp_probes:
                    probe.close()
                if executed:
                    self.session.invalidate_window(
                        'MTP executed without policy gradient observation during MFU LoRA plan capture.')
            self.closed = True
        except BaseException as error:
            run_mfu_cleanups(self.close, training_error=error)
            raise

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for _, probe in self.mtp_probes:
            probe.close()
        self.closed = True


def install_mtp(session, trainer, probe_options):
    if text_config(trainer.template.config).model_type in ('deepseek_v4', 'qwen4_exp_text'):
        raise ValueError('MFU MTP for hyper-connection/compressed-attention models requires a dedicated MTP plan.')
    count = trainer.config.mtp_num_layers
    if getattr(trainer.config, 'pipeline_model_parallel_layout', None) is not None:
        raise ValueError('MFU MTP custom pipeline layouts require depth ownership metadata.')
    layers = [layer for model in trainer.unwrapped_models for layer in getattr(_mtp_module(model), 'layers', ())]
    repeated = getattr(trainer.config, 'mtp_use_repeated_layer', False)
    local = [layers[0] for _ in range(count)] if layers and repeated else layers
    validate_mfu_ranks(
        bool(local) and len(local) != count, session.runtime.device,
        'MFU cannot identify every MTP depth in the loaded model.')
    owner = (
        mpu.get_tensor_model_parallel_rank() == 0 and mpu.get_context_parallel_rank() == 0
        and mpu.get_data_parallel_rank() == 0)
    records = [[_mtp_descriptor(layer) for layer in local] if owner else []]
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, records[0])
        records = gathered
    descriptors = [descriptor for record in records for descriptor in record]
    if len(descriptors) != count:
        raise ValueError('MFU requires one logical MTP specification per depth.')
    estimators = []
    mtp_probes = []
    try:
        for index, descriptor in enumerate(descriptors):
            config = _mtp_config(trainer.template.config, descriptor)
            if config.model_type in DSA_TYPES and not (descriptor['indexer'] or descriptor['indexer_reuse']):
                raise ValueError('MFU requires an active or shared indexer for DSA MTP attention.')
            execution = FlopsExecution(
                indexer_layers=int(descriptor['indexer']),
                indexer_backward=session.estimator.execution.indexer_backward,
                indexer_inputs_detached=session.estimator.execution.indexer_inputs_detached,
                indexer_sparse_loss=session.estimator.execution.indexer_sparse_loss,
                csa_dense=session.estimator.execution.csa_dense,
                mla_absorption=descriptor['absorbed'],
                shared_expert_width=session.estimator.execution.shared_expert_width,
                shared_expert_gate=session.estimator.execution.shared_expert_gate,
                moe_top_k=session.estimator.execution.moe_top_k,
                dsa_top_k=session.estimator.execution.dsa_top_k,
                attention_windows=megatron_attention_windows(config, trainer.config, (descriptor['layer_number'], )))
            estimator = TransformerFlopsEstimator(config, execution)
            estimator.projection += 12 * config.hidden_size**2  # [embedding; hidden] -> hidden
            estimator.head = 0  # Shared output head is counted by the composer.
            estimators.append(estimator)
            if session.lora_probe is None:
                continue
            view = torch.nn.Module()
            view.decoder = torch.nn.Module()
            view.decoder.layers = torch.nn.ModuleList([local[index].mtp_model_layer] if local else [])
            if local:
                view.eh_proj = local[index].eh_proj
            unused = {
                id(p)
                for name, p in view.named_parameters()
                if 'indexer' in name.split('.') and not execution.indexer_backward
            }
            probe = LoraFlopsProbe([view],
                                   config,
                                   session.runtime,
                                   unused,
                                   execution=execution,
                                   require_adapter=False,
                                   session=session,
                                   **probe_options)
            mtp_probes.append((estimator, probe))
        mtp_estimator = MtpFlopsEstimator(session.estimator, estimators, trainer.config.mtp_detach_heads, active=False)
        exec_probe = MtpExecutionProbe(
            session, mtp_estimator, trainer.unwrapped_models, mtp_probes, ref_models=getattr(trainer, 'ref_models', ()))
    except BaseException as error:
        run_mfu_cleanups(*(probe.close for _, probe in mtp_probes), training_error=error)
        raise
    session.estimator = mtp_estimator
    session.component_probes.append(exec_probe)


def create_megatron_mfu_session(trainer):
    from swift.megatron.trainers.trainer import MegatronTrainer

    rlhf = False
    rlhf_name = None
    if type(trainer) is not MegatronTrainer:
        for module, name in (('dpo', 'DPO'), ('kto', 'KTO'), ('reward', 'Reward'), ('grpo', 'GRPO'), ('gkd', 'GKD')):
            if type(trainer).__module__ == f'swift.megatron.trainers.{module}_trainer':
                rlhf = type(trainer) is getattr(import_module(type(trainer).__module__), f'Megatron{name}Trainer')
                if rlhf:
                    rlhf_name = module
                break
    if type(trainer) is not MegatronTrainer and not rlhf:
        raise ValueError('This trainer requires a dedicated perf_log_model execution adapter.')
    if trainer.config.num_moe_experts:
        # Includes options supplied through megatron_extra_kwargs.
        validate_moe_execution(trainer.config)
    runtime = TorchMfuRuntime(get_device(), trainer.args.torch_dtype)

    def gather_layers(local):
        # PP groups contain one copy of each pipeline stage at fixed TP/DP/CP
        # coordinates. Count global layers, not rank-local parameter shards.
        config = getattr(trainer.template.config, 'text_config', trainer.template.config)
        counts = [[0, 0, 0] for _ in range(config.num_hidden_layers)]
        validate_mfu_ranks(
            any(not 0 <= layer_id < len(counts) for layer_id, _, _ in local), runtime.device,
            'MFU encountered an invalid global decoder layer number.')
        for layer_id, active, absorbed in local:
            counts[layer_id][0] += 1
            counts[layer_id][1] += int(active)
            counts[layer_id][2] += int(absorbed)
        counts = torch.tensor(counts, dtype=torch.int32, device=runtime.device)
        if mpu.get_pipeline_model_parallel_world_size() > 1:
            dist.all_reduce(counts, group=mpu.get_pipeline_model_parallel_group())
        return [(i, bool(active), bool(absorbed)) for i, (copies, active, absorbed) in enumerate(counts.tolist())
                for _ in range(copies)]

    execution, unused = megatron_mfu_execution(trainer.template.config, trainer.config, trainer.unwrapped_models,
                                               gather_layers)
    # Capture happens before CP slicing. EP ranks own distinct input batches
    # inside the data-parallel grid and must all contribute their logical work.
    representative = (
        mpu.get_tensor_model_parallel_rank() == 0 and mpu.get_pipeline_model_parallel_rank() == 0
        and mpu.get_context_parallel_rank() == 0)

    def parameter_scale(param, expert):
        if expert:
            replicas = mpu.get_expert_data_parallel_world_size()
            tp = mpu.get_expert_tensor_parallel_world_size()
        else:
            replicas = mpu.get_data_parallel_world_size(with_context_parallel=True)
            tp = mpu.get_tensor_model_parallel_world_size()
        if not getattr(param, 'tensor_model_parallel', False):
            replicas *= tp
        return 1 / replicas

    layer_replicas = (
        mpu.get_data_parallel_world_size(with_context_parallel=True) * mpu.get_tensor_model_parallel_world_size())
    probe_options = dict(
        parameter_scale=parameter_scale,
        layer_scale=1 / layer_replicas,
        expert_composition_replicas=mpu.get_expert_model_parallel_world_size())

    def lora_probe_factory(unused_ids, session):
        excluded = {
            id(module)
            for model in trainer.unwrapped_models if (mtp := _mtp_module(model)) is not None
            for module in mtp.modules()
        }
        return LoraFlopsProbe(
            trainer.unwrapped_models,
            trainer.template.config,
            runtime,
            unused_ids,
            excluded_module_ids=excluded,
            execution=execution,
            session=session,
            **probe_options)

    session = build_mfu_session(
        trainer.args,
        trainer.template.config,
        trainer.unwrapped_models[0],
        trainer.template,
        runtime,
        representative,
        capture_megatron_workload,
        execution,
        unused,
        lora_probe_factory,
        rlhf=rlhf,
        local_models=trainer.unwrapped_models)
    try:
        if getattr(trainer.config, 'mtp_num_layers', None):
            install_mtp(session, trainer, probe_options)
        if rlhf:
            session.model_observer = MegatronModelWorkObserver(session, trainer)
            if rlhf_name in ('dpo', 'kto') and (ref_models := getattr(trainer, 'ref_models', ())):
                from .vision import install_vision
                install_vision(session, trainer.template.config, ref_models, forward_only=True)
    except BaseException as error:
        session.close(training_error=error)
        raise
    return session
