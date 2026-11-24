# Copyright (c) ModelScope Contributors. All rights reserved.
"""One-shot LoRA gradient metadata; no activation values or per-step hooks."""
import torch
import torch.distributed as dist
from dataclasses import fields
from typing import Dict, List, NamedTuple

from swift.utils import get_logger
from .adapters import AdapterVariants, expert_location, matrix_elements, parameter_numel, parameter_shape, requires_grad
from .estimator import (COMPOSITE_TYPES, MLA_TYPES, CompressedLoraFlops, FlopsExecution, LoraFlops, is_sliding_layer,
                        linear_flops, lora_attention_correction)
from .execution import OUTPUT_HEAD_NAMES, decoder_layers, is_output_head, language_model, text_config
from .session import mfu_cleanup, run_mfu_cleanups

logger = get_logger()
_requires_grad = requires_grad


class GradState(NamedTuple):
    enabled: bool
    input_grad: bool
    output_grad: bool


class MatrixSpec(NamedTuple):
    key: str
    weights: float
    trainable: bool
    adapter: bool
    head: bool


class ParameterAdapterSpec(NamedTuple):
    key: str
    logical: float
    materialized: float
    head: bool
    adapters: List[tuple]


class AttentionSpec(NamedTuple):
    key: str
    children: Dict[str, str]
    linear: bool
    sliding: bool


def _expert(name):
    return any(part in name.split('.') for part in ('experts', 'local_experts')) and 'shared_expert' not in name


def _matrix_parameters(module):
    if isinstance(module, torch.nn.Embedding) or (hasattr(module, 'num_embeddings')
                                                  and hasattr(module, 'embedding_dim')):
        return []
    matrix_names = ('gate_up_proj', 'down_proj', 'fn', 'hc_fn')
    return [(name, p) for name, p in module.named_parameters(recurse=False)
            if len(parameter_shape(p)) >= 2 and (name.startswith('weight') or name in matrix_names)]


class LoraFlopsProbe:
    """Observe gradient booleans once, then retain only a reduced logical plan.

    Reentrant checkpoint forwards run under no_grad. Prefer observations from
    their gradient-enabled recomputation, which completes before finish().
    """

    def __init__(self,
                 models,
                 config,
                 runtime,
                 unused_parameter_ids=(),
                 parameter_scale=None,
                 layer_scale=None,
                 expert_composition_replicas=1,
                 execution=None,
                 forward_only=False,
                 excluded_module_ids=(),
                 require_adapter=True,
                 session=None):
        self.config = text_config(config)
        self.execution = execution or FlopsExecution()
        self.forward_only = forward_only
        self.session = session
        self.composite = getattr(config, 'model_type', None) in COMPOSITE_TYPES
        self.runtime = runtime
        self.unused = set(unused_parameter_ids)
        self.excluded_modules = set(excluded_module_ids)
        self.parameter_scale = parameter_scale
        self.expert_composition_replicas = expert_composition_replicas
        self.layer_scale = layer_scale if layer_scale is not None else 1 / self._world_size()
        self.states = {}
        self.handles = []
        self.guard_handles = []
        self.regularizer_handles = []
        self.input_modules = {}
        self.input_modes = set()
        self.matrices = []
        self.parameter_adapters = []
        self.attentions = []
        self.gdn_convolutions = {}
        self.attention_kinds = {}
        self.stream_mixers = []
        self.variants = AdapterVariants(self._scale, self._parameter_scale, session)
        self.closed = False
        self.plan = None
        self.domains = {}
        error = None
        try:
            found = self._install(models)
        except Exception as exc:
            error, found = exc, False
        try:
            status = torch.tensor([float(found), float(error is not None)], device=runtime.device)
            if dist.is_initialized():
                dist.all_reduce(status)
            found, failed = status.tolist()
            if failed:
                raise ValueError(str(error) if error else 'Another rank has an unsupported LoRA execution.') from error
            if not found and require_adapter:
                raise ValueError('LoRA MFU requires loaded LoRA/AdaLoRA adapters.')
        except BaseException as error:
            run_mfu_cleanups(self.close, training_error=error)
            raise

    @staticmethod
    def _world_size():
        return dist.get_world_size() if dist.is_initialized() else 1

    def _scale(self, name, module, param):
        scale = self._parameter_scale(name, param)
        if _expert(name):
            experts = getattr(self.config, 'n_routed_experts', None) or getattr(self.config, 'num_experts', None)
            experts = experts or getattr(self.config, 'num_local_experts', None)
            if not experts:
                raise ValueError('LoRA MFU requires the global routed-expert count.')
            top_k = self.execution.moe_top_k or self.config.num_experts_per_tok
            scale *= top_k / experts
        return scale

    def _parameter_scale(self, name, param):
        return self.parameter_scale(param, _expert(name)) if self.parameter_scale else 1 / self._world_size()

    def _observe(self, key):

        def hook(module, args, kwargs, output):
            if self.session is not None and not self.session.in_training_scope:
                return
            enabled = torch.is_grad_enabled()
            if enabled and key in self.input_modules:
                self.input_modes.add(requires_grad((args, kwargs)))
            self.variants.observe(key, args, enabled)
            old = self.states.get(key)
            if old is None or enabled or not old.enabled:
                self.states[key] = GradState(enabled, requires_grad((args, kwargs)), requires_grad(output))

        return hook

    def _allowed_module_ids(self, model):
        if not self.composite:
            return None
        base = model.get_base_model() if callable(getattr(model, 'get_base_model', None)) else model
        allowed = {id(m) for m in language_model(model).modules()}
        for attr in OUTPUT_HEAD_NAMES:
            head = getattr(base, attr, None)
            if head is not None:
                allowed.update(id(m) for m in head.modules())
        return allowed

    def _register_lora_module(self, name, module, key, names):
        special = ('indexer' in name.split('.')
                   or (self.config.model_type == 'deepseek_v4' and 'compressor' in name.split('.')))
        if special and (getattr(module, 'parameter_name', None) or hasattr(module, 'lora_E')
                        or any(getattr(module, 'use_dora', {}).values())):
            raise ValueError('Compressed/indexer MFU currently requires ordinary activation LoRA A/B; '
                             'DoRA, AdaLoRA and parameter composition need a domain-specific plan.')
        if _expert(name) and any(getattr(module, 'use_dora', {}).values()):
            raise ValueError('Routed-expert DoRA requires per-microbatch direction-materialization counts.')
        if getattr(module, 'merged', False) or getattr(module, 'disable_adapters', False):
            raise ValueError('LoRA MFU requires enabled, unmerged adapters during training.')
        self.variants.install(name, module, key, names)
        if getattr(module, 'parameter_name', None):
            param = module.get_param()
            logical = parameter_numel(param) * self._scale(name, module, param)
            scale = self.parameter_scale(param, _expert(name)) if self.parameter_scale else 1 / self._world_size()
            materialized = parameter_numel(param) * scale
            if _expert(name):
                materialized /= self.expert_composition_replicas
            adapters = [(module.r[a], module.lora_A[a].weight.requires_grad, module.lora_B[a].weight.requires_grad)
                        for a in module.active_adapters if a in module.lora_A]
            self.parameter_adapters.append(
                ParameterAdapterSpec(key, logical, materialized, is_output_head(name), adapters))

    def _collect_attentions(self, model, names, watched):
        for index, layer in enumerate(decoder_layers(model)):
            attention = next((getattr(layer, key)
                              for key in ('self_attn', 'self_attention', 'attn', 'attention') if hasattr(layer, key)),
                             None)
            linear = getattr(layer, 'linear_attn', None)
            if linear is not None:
                attention = linear
            if attention is None:
                raise ValueError('LoRA MFU cannot identify a decoder attention module.')
            key = names[id(attention)]
            children = {name: names[id(m)] for name, m in attention.named_modules()}
            layer_id = getattr(layer, 'layer_number', index + 1) - 1
            if layer_id == 0:
                self.input_modules[key] = attention
            kinds = getattr(self.config, 'layer_types', None)
            kind_id = layer_id if kinds and layer_id < len(kinds) else index
            if kinds:
                self.attention_kinds[key] = kinds[kind_id]
            sliding = is_sliding_layer(
                self.config,
                kind_id if kinds else layer_id,
                kinds=kinds,
                default=bool(getattr(attention, 'sliding_window', None)))
            is_gdn = linear is not None or hasattr(attention, 'gated_delta_rule')
            self.attentions.append(AttentionSpec(key, children, is_gdn, sliding))
            conv = getattr(attention, 'conv1d', None)
            if is_gdn and isinstance(conv, torch.nn.Conv1d) and not conv.weight.requires_grad:
                conv_key = names[id(conv)]
                self.gdn_convolutions[key] = (conv_key, matrix_elements(conv, conv.weight)
                                              * self._scale(conv_key.split('.', 1)[1], conv, conv.weight))
            watched.add(key)
            watched.update(children.values())

    def _install(self, models):
        # A composite may train only visual adapters. Its frozen language
        # matrices still backpropagate into the visual embeddings.
        found = self.composite and any(hasattr(module, 'lora_A') for model in models for module in model.modules())
        for model_index, model in enumerate(models):
            allowed = self._allowed_module_ids(model)
            names = {id(m): f'{model_index}.{name}' for name, m in model.named_modules()}
            modules = dict(model.named_modules())
            watched = set()
            for name, module in model.named_modules():
                if id(module) in self.excluded_modules:
                    continue
                if 'rankallocator' in vars(module):
                    handles = self.handles if self.variants.session is None else self.regularizer_handles
                    handles.append(module.register_forward_hook(self.variants.observe_loss, with_kwargs=True))
                if allowed is not None and id(module) not in allowed:
                    continue
                key = names[id(module)]
                if self.config.model_type == 'deepseek_v4' and hasattr(module, 'hc_mult') and hasattr(module, 'fn'):
                    self.stream_mixers.append((key, self.config.hidden_size * module.hc_mult**2 * self.layer_scale))
                if hasattr(module, 'lora_A'):
                    found = True
                    self._register_lora_module(name, module, key, names)
                adapter = any(part in name.split('.') for part in ('lora_A', 'lora_B'))
                if adapter:
                    parts = name.split('.')
                    marker = next(i for i, part in enumerate(parts) if part in ('lora_A', 'lora_B'))
                    if marker + 1 == len(parts):
                        continue  # The ModuleDict itself has no matrix execution.
                    parent = modules['.'.join(parts[:marker])]
                    if parts[marker + 1] not in parent.active_adapters:
                        continue
                    if getattr(parent, 'parameter_name', None):
                        continue  # These factors compose a weight, not token activations.
                for _, param in _matrix_parameters(module):
                    if not adapter and id(param) in self.unused:
                        continue
                    weights = matrix_elements(module, param) * self._scale(name, module, param)
                    self.matrices.append(MatrixSpec(key, weights, param.requires_grad, adapter, is_output_head(name)))
                    if 'indexer' in name.split('.'):
                        self.domains[key] = 'indexer'
                    elif self.config.model_type == 'deepseek_v4' and 'compressor' in name.split('.'):
                        prefix = name.split('.compressor')[0] + '.compressor' if '.compressor' in name else 'compressor'
                        compressor = modules[prefix]
                        ratio = getattr(compressor, 'compress_rate', None)
                        if ratio is None:
                            kinds = set(self.config.layer_types) - {'sliding_attention'}
                            if len(kinds) != 1:
                                raise ValueError('MFU requires the loaded compressor compression ratio.')
                            ratio = self.config.compress_rates[kinds.pop()]
                        self.domains[key] = ratio
                    watched.add(key)
                if hasattr(module, 'lora_A') or name.endswith('.mlp') or name == 'mlp':
                    watched.add(key)
                if _expert(name):
                    watched.add(key.split('.experts.')[0].split('.local_experts.')[0])
            self._collect_attentions(model, names, watched)
            for _, module in model.named_modules():
                key = names[id(module)]
                if key in watched:
                    self.handles.append(module.register_forward_hook(self._observe(key), with_kwargs=True))
        return found

    def _output_grad(self, children, names):
        return any(state.enabled and state.output_grad for name in names if name in children
                   for state in [self.states.get(children[name])] if state is not None)

    def _attention_gradients(self, values):
        config = self.config
        for spec in self.attentions:
            if self.execution.indexer_backward:
                indexer = [child for name, child in spec.children.items() if 'indexer' in name.split('.')]
                if indexer and not any(
                        self.states.get(child, GradState(False, False, False)).output_grad for child in indexer):
                    values['indexer_no_backward'] += self.layer_scale
            state = self.states.get(spec.key)
            if state is None:
                raise ValueError('LoRA MFU did not observe every local decoder layer.')
            if state.enabled and state.input_grad:
                continue
            if spec.linear:
                qkv = self._output_grad(spec.children, ('in_proj_qkv', 'in_proj_qkvz', 'in_proj'))
                gates = self._output_grad(spec.children, ('in_proj_a', 'in_proj_b', 'in_proj_ba'))
                convolution = self.gdn_convolutions.get(spec.key)
                if not qkv and convolution is not None and convolution[0] not in self.states:
                    # Functional causal convolution bypasses the Conv1d module hook.
                    values['missing_input_gradient'] += convolution[1]
                if not qkv and gates:
                    values['gate_only_gdn'] += self.layer_scale
                elif not qkv:
                    values['forward_only_gdn'] += self.layer_scale
                continue
            if config.model_type == 'deepseek_v4':
                query = self._output_grad(spec.children, ('q_b_proj', ))
                kv = self._output_grad(spec.children, ('kv_proj', ))
                values['sliding_attention'] += lora_attention_correction(config, query, kv, kv) * self.layer_scale
                kind = self.attention_kinds.get(spec.key)
                if kind in ('compressed_sparse_attention', 'heavily_compressed_attention'):
                    compressed = self._output_grad(spec.children, ('compressor.kv_proj', 'compressor.gate_proj'))
                    field = ('compressed_csa_attention'
                             if kind == 'compressed_sparse_attention' else 'compressed_hca_attention')
                    values[field] += lora_attention_correction(config, query, compressed, compressed) * self.layer_scale
                continue
            if config.model_type in MLA_TYPES:
                raise ValueError('LoRA MFU for MLA requires decoder input gradients; '
                                 'use the training backend input-gradient/checkpoint path.')
            fused = self._output_grad(spec.children, ('qkv_proj', 'linear_qkv', 'query_key_value', 'c_attn'))
            q = fused or self._output_grad(spec.children, ('q_proj', ))
            k = fused or self._output_grad(spec.children, ('k_proj', ))
            v = fused or self._output_grad(spec.children, ('v_proj', ))
            correction = lora_attention_correction(config, q, k, v) * self.layer_scale
            # Indexed and full attention share the estimator's selected-pair
            # statistics. Sliding layers have a separate workload statistic.
            values['sliding_attention' if spec.sliding else 'attention'] += correction

    def _sibling_expert_states(self):
        sibling_states = {}
        for obs_key, obs_state in self.states.items():
            if not _expert(obs_key):
                continue
            parent, suffix = expert_location(obs_key)
            if parent is not None:
                prev = sibling_states.get((parent, suffix))
                if prev is None or obs_state.enabled or not prev.enabled:
                    sibling_states[(parent, suffix)] = obs_state
        return sibling_states

    def _resolve_expert_state(self, spec, state, sibling_states):
        if not ((state is None or (not state.enabled and not self.forward_only)) and _expert(spec.key)):
            return state
        # A sequential expert may receive zero tokens in this first batch or
        # only run during an auxiliary no_grad call. Prefer an observed sibling
        # expert in the same routed layer before falling back to the MLP input.
        parent, suffix = expert_location(spec.key)
        sibling = sibling_states.get((parent, suffix))
        if sibling is not None and (state is None or sibling.enabled):
            return sibling
        parent_state = self.states.get(parent)
        if parent_state is not None and (state is None or parent_state.enabled):
            input_grad = parent_state.input_grad or (spec.adapter and '.lora_B.' in spec.key)
            return GradState(parent_state.enabled, input_grad, input_grad or spec.trainable)
        return state

    def _reduce_plan(self, values, compressed, ratios, error):
        coefficients = torch.tensor([
            *values.values(), *(value for row in compressed.values() for value in row),
            float(False in self.input_modes),
            float(True in self.input_modes),
            float(error is not None)
        ],
                                    device=self.runtime.device,
                                    dtype=getattr(self.runtime, 'dtype', torch.float64))
        if dist.is_initialized():
            dist.all_reduce(coefficients)
        reduced = coefficients.tolist()
        if reduced[-3] and reduced[-2]:
            error = ValueError('MFU requires matching LoRA input-gradient paths across initial microbatches '
                               'and data replicas; mixed paths require separate gradient plans.')
            reduced[-1] = 1.
        if reduced[-1]:
            raise ValueError(
                str(error) if error else 'Another training rank has unsupported LoRA gradients.') from error
        offset = len(values)
        domains = tuple(
            CompressedLoraFlops(ratio, *reduced[offset + 3 * i:offset + 3 * i + 3]) for i, ratio in enumerate(ratios)
            if any(reduced[offset + 3 * i:offset + 3 * i + 3]))
        return LoraFlops(**dict(zip(values, reduced)), compressed=domains)

    def finish(self):
        if self.plan is not None:
            return self.plan
        with mfu_cleanup(self._close_metadata):
            values = {field.name: 0. for field in fields(LoraFlops) if field.name != 'compressed'}
            ratios = sorted(set((getattr(self.config, 'compress_rates', None) or {}).values()))
            compressed = {ratio: [0., 0., 0.] for ratio in ratios}
            sibling_states = self._sibling_expert_states()
            for spec in self.matrices:
                state = self._resolve_expert_state(spec, self.states.get(spec.key), sibling_states)
                if state is None:
                    continue  # Inactive adapter / original modules_to_save copy.
                input_grad = bool(state.enabled and state.input_grad and state.output_grad)
                weight_grad = bool(state.enabled and spec.trainable and state.output_grad)
                domain = self.domains.get(spec.key)
                if domain == 'indexer':
                    if not self.execution.indexer_backward:
                        input_grad = weight_grad = False
                    if spec.adapter:
                        values['indexer_adapter'] += linear_flops(spec.weights, input_grad, weight_grad)
                        values['indexer_adapter_forward'] += 2 * spec.weights
                    else:
                        baseline = self.execution.indexer_projection_factor
                        values['indexer_projection'] += linear_flops(spec.weights, input_grad,
                                                                     weight_grad) - baseline * spec.weights
                    continue
                if domain is not None:
                    correction = compressed[domain]
                    if spec.adapter:
                        correction[1] += 2 * spec.weights
                        correction[2] += 2 * spec.weights * (input_grad + weight_grad)
                    else:
                        correction[0] += 2 * spec.weights * (weight_grad - (not input_grad))
                    continue
                if spec.adapter:
                    values['head_adapter' if spec.head else 'adapter'] += linear_flops(
                        spec.weights, input_grad, weight_grad)
                    values['head_adapter_forward' if spec.head else 'adapter_forward'] += 2 * spec.weights
                else:
                    if weight_grad:
                        values['head_weight_gradient' if spec.head else 'weight_gradient'] += spec.weights
                    if not input_grad:
                        values['head_missing_input_gradient' if spec.head else 'missing_input_gradient'] += spec.weights
            for spec in self.parameter_adapters:
                state = self.states.get(spec.key)
                if state is None:
                    continue
                enabled = state.enabled and state.output_grad
                if enabled and any(a or b for _, a, b in spec.adapters):
                    # d(W + BA) is required even though the stored W is frozen.
                    values['head_weight_gradient' if spec.head else 'weight_gradient'] += spec.logical
                for rank, a, b in spec.adapters:
                    # This contraction is over weights once per microbatch,
                    # not over valid tokens or selected expert assignments.
                    values['parameter_adapter'] += linear_flops(spec.materialized * rank, enabled and a, enabled and b)
                    values['parameter_adapter_forward'] += 2 * spec.materialized * rank
            self.variants.finish(self.states, values, forward_only=self.forward_only, sibling_states=sibling_states)
            for key, weights in self.stream_mixers:
                state = self.states[key]
                values['residual_mixing_correction'] += 2 * weights * (
                    state.enabled * (state.input_grad + state.output_grad) - 2)
            error = None
            try:
                if not self.forward_only:
                    self._attention_gradients(values)
            except ValueError as exc:
                error = exc
            self.plan = self._reduce_plan(values, compressed, ratios, error)
            logger.info(f'MFU LoRA gradient plan={self.plan}; first-microbatch probes removed')
            return self.plan

    def watch_input_gradients(self, invalidate):
        if not self.input_modes or self.forward_only:
            return
        expected = frozenset(self.input_modes)

        def validate(module, args, kwargs):
            if torch.is_grad_enabled() and requires_grad((args, kwargs)) not in expected:
                invalidate('LoRA input-gradient path changed; this execution requires a separate gradient plan.')

        for module in self.input_modules.values():
            self.guard_handles.append(module.register_forward_pre_hook(validate, with_kwargs=True))

    def _close_metadata(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.closed = True

    def close(self):
        handles = [*self.guard_handles, *self.regularizer_handles]
        self.guard_handles.clear()
        self.regularizer_handles.clear()
        run_mfu_cleanups(self._close_metadata, *(handle.remove for handle in handles))
