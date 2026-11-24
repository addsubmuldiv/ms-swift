# Copyright (c) ModelScope Contributors. All rights reserved.
"""Analytical, useful model FLOPs. No trainer, device or distributed state lives here."""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Workload:
    valid_tokens: float
    allocated_tokens: float
    attention_pairs: float
    lm_head_tokens: float
    sliding_attention_pairs: Optional[float] = None


@dataclass(frozen=True)
class FlopsBreakdown:
    projection: float
    mlp: float
    head: float
    attention: float
    router: float = 0.
    shared_expert: float = 0.

    @property
    def total(self):
        return sum(vars(self).values())


PLAIN_MOE_TYPES = ('mixtral', 'gpt_oss', 'minimax_m2', 'olmoe')
STANDARD_TYPES = ('gemma', 'gemma2', 'gemma3_text', 'phi', 'phi3', 'gpt_neox', 'gpt2', 'olmo2')


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f'MFU {name} must be a positive integer.')
    return value


def _attention_dimensions(config):
    """Projection weights and per-layer training FLOPs for each causal pair."""
    h = _positive(config.hidden_size, 'hidden_size')
    heads = _positive(config.num_attention_heads, 'num_attention_heads')
    dim = _positive(getattr(config, 'head_dim', None) or h // heads, 'head_dim')
    kv_heads = _positive(getattr(config, 'num_key_value_heads', None) or heads, 'num_key_value_heads')
    if config.model_type in ('gpt2', 'gpt_neox'):
        dim, kv_heads = h // heads, heads
    q, kv = heads * dim, kv_heads * dim
    return h * (q + 2 * kv) + q * h, 12 * q


def _moe_dimensions(config, layers):
    """Return MoE layer count, expert count, top-k, expert/shared widths and shared gate."""
    kind = config.model_type
    if kind not in ('qwen2_moe', 'qwen3_moe', 'glm4_moe', *PLAIN_MOE_TYPES):
        return 0, 0, 0, 0, 0, False
    if kind == 'glm4_moe':
        first = getattr(config, 'first_k_dense_replace', 1)
        if type(first) is not int or not 0 <= first <= layers:
            raise ValueError('MFU first_k_dense_replace is outside the model layer range.')
        count = layers - first
        experts = config.n_routed_experts
        shared = (getattr(config, 'n_shared_experts', None) or 0) * config.moe_intermediate_size
    elif kind in PLAIN_MOE_TYPES:
        count, experts, shared = layers, config.num_local_experts, 0
    else:
        experts = getattr(config, 'num_experts', None)
        if experts is None:
            experts = config.num_local_experts
        frequency = _positive(getattr(config, 'decoder_sparse_step', 1), 'decoder_sparse_step')
        dense = set(getattr(config, 'mlp_only_layers', None) or [])
        if any(type(i) is not int or not 0 <= i < layers for i in dense):
            raise ValueError('MFU mlp_only_layers contains an invalid layer index.')
        count = sum(i not in dense and (i + 1) % frequency == 0 for i in range(layers)) if experts else 0
        shared = config.shared_expert_intermediate_size if kind == 'qwen2_moe' else 0
    if not count:
        return 0, 0, 0, 0, 0, False
    experts = _positive(experts, 'num_experts')
    top_k = _positive(config.num_experts_per_tok, 'num_experts_per_tok')
    if top_k > experts:
        raise ValueError('MFU num_experts_per_tok exceeds the number of experts.')
    width = config.intermediate_size if kind in PLAIN_MOE_TYPES else config.moe_intermediate_size
    width = _positive(width, 'moe_intermediate_size')
    if type(shared) is not int or shared < 0:
        raise ValueError('MFU shared expert width must be a nonnegative integer.')
    return count, experts, top_k, width, shared, kind == 'qwen2_moe'


def is_sliding_layer(config, layer_id, *, kinds=None, default=False):
    """Return whether decoder layer `layer_id` uses sliding-window attention."""
    if kinds is not None:
        return kinds[layer_id] == 'sliding_attention'
    if getattr(config, 'sliding_window', None) and getattr(config, 'use_sliding_window', None) is not False:
        if config.model_type in ('qwen2', 'qwen3'):
            return layer_id >= config.max_window_layers
        if config.model_type == 'qwen2_moe':
            return layer_id % 2 == 0 and layer_id < config.max_window_layers
        return True
    return default


def _sliding_layers(config, layers):
    kinds = getattr(config, 'layer_types', None)
    window = getattr(config, 'sliding_window', None)
    if kinds is not None:
        if len(kinds) != layers or any(k not in ('full_attention', 'sliding_attention') for k in kinds):
            raise ValueError('MFU requires full_attention or sliding_attention for every layer.')
    elif window and getattr(config, 'use_sliding_window',
                            None) is not False and config.model_type in ('qwen2', 'qwen3', 'qwen2_moe'):
        first = getattr(config, 'max_window_layers', None)
        if type(first) is not int or first < 0:
            raise ValueError('MFU sliding attention requires an explicit layer schedule.')
    count = sum(is_sliding_layer(config, i, kinds=kinds) for i in range(layers))
    return (count, _positive(window, 'sliding_window')) if count else (0, None)


class TransformerFlopsEstimator:
    """Useful GEMM FLOPs for full training of explicit decoder structures.

    A multiply-add is two FLOPs. Count logical top-k expert assignments, not
    all stored experts. Exclude padding/recompute, norms, softmax, routing
    selection, optimizer and communication. Tied LM-head weights still execute.
    """

    formula_version = 1
    model_types = ('llama', 'qwen2', 'qwen3', 'mistral', 'qwen2_moe', 'qwen3_moe', 'glm4', 'glm4_moe', *STANDARD_TYPES,
                   *PLAIN_MOE_TYPES)

    def __init__(self, config):
        if getattr(config, 'model_type', None) not in self.model_types:
            raise ValueError(f'Unsupported MFU model structure: {getattr(config, "model_type", None)}.')
        h = _positive(config.hidden_size, 'hidden_size')
        layers = _positive(config.num_hidden_layers, 'num_hidden_layers')
        vocab = _positive(config.vocab_size, 'vocab_size')
        weights, pair_flops = _attention_dimensions(config)
        moe, experts, top_k, expert_width, shared_width, shared_gate = _moe_dimensions(config, layers)
        width = getattr(config, 'intermediate_size', None)
        if config.model_type == 'gpt2':
            width = getattr(config, 'n_inner', None) or 4 * h
        intermediate = _positive(width, 'intermediate_size') if moe < layers else 0
        self.moe_layers = moe
        sliding, self.sliding_window = _sliding_layers(config, layers)
        self.projection = 6 * layers * weights
        matrices = 2 if config.model_type in ('phi', 'gpt_neox', 'gpt2') else 3
        self.mlp = 6 * h * (matrices * (layers - moe) * intermediate + 3 * moe * top_k * expert_width)
        self.router = 6 * h * experts * moe
        self.shared_expert = moe * (18 * h * shared_width + (6 * h if shared_gate else 0))
        self.head = 6 * h * vocab
        self.attention = pair_flops * (layers - sliding)
        self.sliding_attention = pair_flops * sliding

    def estimate(self, workload):
        attention = self.attention * workload.attention_pairs
        if self.sliding_attention:
            if workload.sliding_attention_pairs is None:
                raise ValueError('MFU sliding attention requires window-specific pair statistics.')
            attention = attention + self.sliding_attention * workload.sliding_attention_pairs
        return FlopsBreakdown(self.projection * workload.valid_tokens, self.mlp * workload.valid_tokens,
                              self.head * workload.lm_head_tokens, attention, self.router * workload.valid_tokens,
                              self.shared_expert * workload.valid_tokens)


class WindowAccumulator:
    """Consume completed global windows; the caller owns synchronization and deduplication."""

    def __init__(self):
        self.windows = 0
        self.total_flops = 0.0
        self.total_seconds = 0.0
        self.total_capacity_seconds = 0.0
        self.complete_peak_history = True

    def consume(self, flops, valid_tokens, allocated_tokens, seconds, peak, device_count):
        values = (flops, valid_tokens, allocated_tokens, seconds, device_count)
        if any(not math.isfinite(x) or x <= 0 for x in values) or allocated_tokens < valid_tokens:
            raise ValueError('Invalid MFU window: positive finite work, time and resource counts are required.')
        if peak is not None and (not math.isfinite(peak) or peak <= 0):
            raise ValueError('The MFU peak must be positive and finite.')
        self.windows += 1
        self.total_flops += flops
        self.total_seconds += seconds
        self.complete_peak_history &= peak is not None
        metrics = {
            'perf/model_flops': flops,
            'perf/model_tflops_per_device': flops / seconds / device_count / 1e12,
            'perf/padding_ratio': 1 - valid_tokens / allocated_tokens,
            'perf/train_seconds': seconds,
        }
        if peak is not None:
            self.total_capacity_seconds += seconds * peak
            metrics['perf/mfu'] = flops / (seconds * peak)
            if self.complete_peak_history:
                metrics['perf/mfu_avg'] = self.total_flops / self.total_capacity_seconds
        return metrics
