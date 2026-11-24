# Copyright (c) ModelScope Contributors. All rights reserved.
"""First-microbatch metadata for adapters without ordinary Linear A/B calls."""
import torch
from typing import Any, NamedTuple, Optional

from .estimator import adapter_direction_flops, adapter_orthogonal_flops, linear_flops
from .execution import is_output_head


def requires_grad(value):
    if isinstance(value, torch.Tensor):
        return value.requires_grad
    if isinstance(value, dict):
        return any(requires_grad(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(requires_grad(v) for v in value)
    return False


def parameter_shape(parameter):
    return getattr(parameter, 'ds_shape', parameter.shape)


def parameter_numel(parameter):
    return getattr(parameter, 'ds_numel', parameter.numel())


def adapters_enabled(module):
    return bool(module.active_adapters) and not module.disable_adapters and not module.merged


def expert_location(key):
    for marker in ('.local_experts.', '.experts.'):
        if marker in key:
            parent = key.split('.experts.')[0].split('.local_experts.')[0]
            rest = key.split(marker, 1)[1]
            parts = rest.split('.', 1)
            return parent, parts[1] if len(parts) > 1 else ''
    return None, None


def matrix_elements(module, parameter):
    # A packed Params4bit tensor has neither the shape nor the element count
    # of the matrix used by the floating-point contraction.
    if getattr(parameter, 'quant_state', None) is not None or hasattr(parameter, 'SCB'):
        return module.in_features * module.out_features
    return parameter_numel(parameter)


class DirectAdapter(NamedTuple):
    key: str
    a: torch.nn.Parameter
    b: torch.nn.Parameter
    a_size: int
    b_size: int
    scale: float
    embedding: bool
    singular_gradient: bool


class RegularizerAdapter(NamedTuple):
    a: torch.nn.Parameter
    b: torch.nn.Parameter
    rank: int
    inputs: int
    outputs: int
    scale: float


class DirectionAdapter(NamedTuple):
    key: str
    akey: Optional[str]
    rank: int
    inputs: int
    outputs: int
    scale: float
    module: Any
    has_dropout: bool


class ObservedCall(NamedTuple):
    enabled: bool
    rows: int
    is_square: bool


class AdapterVariants:

    def __init__(self, scale, parameter_scale, session=None):
        self.scale = scale
        self.parameter_scale = parameter_scale
        self.session = session
        self.direct = []
        self.regularizers = []
        self.directions = []
        self.calls = {}
        self.regularized = False

    def observe_loss(self, module, args, kwargs, output):
        loss = getattr(output, 'loss', None)
        if not isinstance(loss, torch.Tensor):
            return
        if self.session is None:
            self.regularized |= loss.requires_grad
            return
        if not self.session.in_training_scope or not self.session.representative:
            return
        forward = backward = 0.
        # The representative already owns this logical model call. Do not apply
        # the replica divisor used to reduce the static gradient metadata.
        for item in self.regularizers:
            forward += adapter_orthogonal_flops(item.rank, item.inputs, item.outputs, False, False)
            backward += 4 * item.rank**2 * (item.inputs * item.a.requires_grad + item.outputs * item.b.requires_grad)
        self.session.capture_extra_flops(forward)
        if loss.requires_grad and backward:
            loss.register_hook(lambda grad: self.session.capture_extra_flops(backward))

    def observe(self, key, args, enabled):
        if key in self.calls and args and isinstance(args[0], torch.Tensor):
            # Only the last direction/token pair is needed; checkpoint's
            # gradient-enabled recomputation supersedes its original forward.
            tensor = args[0]
            rows = tensor.numel() // tensor.shape[-1]
            is_square = tensor.ndim == 2 and tensor.shape[0] == tensor.shape[1]
            self.calls[key] = (self.calls[key] + [ObservedCall(enabled, rows, is_square)])[-2:]

    def install(self, name, module, key, names):
        embedding = getattr(module, 'lora_embedding_A', {})
        singular = getattr(module, 'lora_E', {})
        for adapter in module.active_adapters:
            if adapter in embedding:
                a, b = embedding[adapter], module.lora_embedding_B[adapter]
                self.direct.append(
                    DirectAdapter(key, a, b, parameter_numel(a), parameter_numel(b), self.scale(name, module, b), True,
                                  False))
                if module.use_dora.get(adapter, False):
                    rank, inputs = parameter_shape(a)
                    outputs = parameter_shape(b)[0]
                    self.directions.append(
                        DirectionAdapter(key, None, rank, inputs, outputs, self.scale(name, module, b), None, False))
            elif adapter in singular:
                a, b = module.lora_A[adapter], module.lora_B[adapter]
                self.direct.append(
                    DirectAdapter(key, a, b, parameter_numel(a), parameter_numel(b), self.scale(name, module, b), False,
                                  module.lora_E[adapter].requires_grad))
                # The regularizer operates on all stored expert matrices,
                # independently of top-k assignments or first-batch hits.
                rank, inputs = parameter_shape(a)
                outputs = parameter_shape(b)[0]
                self.regularizers.append(RegularizerAdapter(a, b, rank, inputs, outputs, self.parameter_scale(name, b)))
            elif module.use_dora.get(adapter, False):
                a, b = module.lora_A[adapter].weight, module.lora_B[adapter].weight
                akey = names[id(module.lora_A[adapter])]
                self.calls[akey] = []
                dropout = module.lora_dropout[adapter]
                rank, inputs = parameter_shape(a)
                outputs = parameter_shape(b)[0]
                self.directions.append(
                    DirectionAdapter(key, akey, rank, inputs, outputs, self.scale(name, module, b), module,
                                     not isinstance(dropout, torch.nn.Identity)))

    def finish(self, states, values, *, forward_only=False, sibling_states=None):
        for item in self.direct:
            state = states.get(item.key)
            if (state is None or (not state[0] and not forward_only)) and any(
                    part in item.key.split('.') for part in ('experts', 'local_experts')):
                parent, suffix = expert_location(item.key)
                sibling = sibling_states.get((parent, suffix)) if sibling_states is not None else None
                if sibling is not None and (state is None or sibling[0]):
                    state = sibling
                else:
                    parent_state = states.get(parent)
                    if parent_state is not None and (state is None or parent_state[0]):
                        state = parent_state
            if state is None:
                continue
            enabled, input_grad, output_grad = state
            backward = enabled and output_grad
            a_grad = backward and (item.a.requires_grad or item.singular_gradient)
            b_grad = backward and item.b.requires_grad
            # Embedding A is a lookup. Only its output's multiplication by B
            # contributes GEMM FLOPs; lookup/scatter-add remains excluded.
            coefficient = linear_flops(item.b_size * item.scale, a_grad, b_grad)
            if not item.embedding:
                coefficient += linear_flops(item.a_size * item.scale, backward and input_grad, a_grad)
            field = 'head_adapter' if is_output_head(item.key) else 'adapter'
            values[field] += coefficient
            forward = 2 * (item.b_size + (0 if item.embedding else item.a_size)) * item.scale
            values[f'{field}_forward'] += forward
        if self.regularized:
            for item in self.regularizers:
                values['parameter_adapter'] += item.scale * adapter_orthogonal_flops(
                    item.rank, item.inputs, item.outputs, item.a.requires_grad, item.b.requires_grad)
        for item in self.directions:
            state = states.get(item.key)
            if state is None:
                continue
            if item.akey is None:
                # Embedding DoRA explicitly materializes A @ B for the norm.
                direction = adapter_direction_flops(item.rank, item.inputs, item.outputs)
            else:
                calls = self.calls[item.akey]
                # Current PEFT evaluates B(A(eye(I))) for FSDP compatibility.
                # Older implementations directly evaluate B @ A. Both are
                # detached by the normalization, so neither has a backward.
                direction = adapter_direction_flops(item.rank, item.inputs, item.outputs)
                if (len(calls) == 2 and calls[0].enabled == calls[1].enabled and calls[0].is_square
                        and calls[0].rows == item.inputs):
                    direction = adapter_direction_flops(item.rank, item.inputs, item.outputs, calls[0].rows)
            values['parameter_adapter'] += direction * item.scale
            values['parameter_adapter_forward'] += direction * item.scale
            if item.has_dropout and item.module is not None and item.module.training:
                # Nonzero dropout prevents reusing the original base result.
                enabled, input_grad, output_grad = state
                field = 'head_adapter' if is_output_head(item.key) else 'adapter'
                values[field] += linear_flops(item.inputs * item.outputs * item.scale, enabled and input_grad
                                              and output_grad, False)
                values[f'{field}_forward'] += 2 * item.inputs * item.outputs * item.scale
