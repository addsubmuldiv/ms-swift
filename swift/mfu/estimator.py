# Copyright (c) ModelScope Contributors. All rights reserved.
"""Analytical, useful model FLOPs. No trainer, device or distributed state lives here."""
import math
from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class Workload:
    valid_tokens: float
    allocated_tokens: float
    attention_pairs: float
    lm_head_tokens: float
    sliding_attention_pairs: Optional[float] = None
    # A scalar or a vector supporting arithmetic and sum(); no device transfer.
    sequence_lengths: object = None


@dataclass(frozen=True)
class FlopsExecution:
    """Logical execution differences supplied by a backend, independent of module classes."""
    indexer_layers: Optional[int] = None
    indexer_backward: bool = False
    indexer_inputs_detached: bool = False
    indexer_sparse_loss: bool = False
    csa_dense: bool = False
    mla_absorption: bool = False
    output_size: Optional[int] = None
    shared_expert_width: Optional[int] = None
    shared_expert_gate: Optional[bool] = None
    moe_top_k: Optional[int] = None
    dsa_top_k: Optional[int] = None
    attention_windows: Optional[tuple] = None

    @property
    def indexer_projection_factor(self):
        if not self.indexer_backward:
            return 2
        return 4 if self.indexer_inputs_detached else 6


@dataclass(frozen=True)
class CompressedLoraFlops:
    ratio: int
    base_backward: float = 0.
    adapter_forward: float = 0.
    adapter_backward: float = 0.


@dataclass(frozen=True)
class LoraFlops:
    """Global logical matrix elements and FLOPs coefficients, independent of sharding."""
    weight_gradient: float = 0.
    missing_input_gradient: float = 0.
    head_weight_gradient: float = 0.
    head_missing_input_gradient: float = 0.
    adapter: float = 0.
    head_adapter: float = 0.
    parameter_adapter: float = 0.
    attention: float = 0.
    sliding_attention: float = 0.
    forward_only_gdn: float = 0.
    gate_only_gdn: float = 0.
    adapter_forward: float = 0.
    head_adapter_forward: float = 0.
    parameter_adapter_forward: float = 0.
    indexer_projection: float = 0.
    indexer_adapter: float = 0.
    indexer_adapter_forward: float = 0.
    indexer_no_backward: float = 0.
    compressed_csa_attention: float = 0.
    compressed_hca_attention: float = 0.
    residual_mixing_correction: float = 0.
    compressed: tuple = ()


@dataclass(frozen=True)
class FlopsBreakdown:
    projection: float
    mlp: float
    head: float
    attention: float
    router: float = 0.
    shared_expert: float = 0.
    convolution: float = 0.
    recurrence: float = 0.
    indexer: float = 0.
    residual: float = 0.
    ngram: float = 0.
    auxiliary: float = 0.
    adapter: float = 0.
    gradient: float = 0.

    @property
    def total(self):
        return sum(vars(self).values())


@dataclass(frozen=True)
class VisionWorkload:
    """Vision work has full spatial attention, including each video frame."""
    patches: object
    attention_pairs: object
    adapters: bool = True


@dataclass(frozen=True)
class VisionFlopsPlan:
    projection: float
    projection_forward: float
    attention: float
    attention_forward: float
    adapter_forward: float = 0

    def estimate(self, work, *, forward_only=False):
        projection = self.projection_forward if forward_only else self.projection
        if forward_only and not work.adapters:
            projection -= self.adapter_forward
        attention = self.attention_forward if forward_only else self.attention
        return FlopsBreakdown(projection * work.patches, 0, 0, attention * work.attention_pairs)


MLA_TYPES = ('deepseek_v2', 'deepseek_v3', 'deepseek_v32', 'glm4_moe_lite', 'glm_moe_dsa', 'kimi_k2')
HYBRID_TYPES = ('qwen3_next', 'qwen3_5_text', 'qwen3_5_moe_text', 'qwen4_exp_text')
COMPOSITE_TYPES = ('qwen3_5', 'qwen3_5_moe', 'qwen4_exp', 'qwen3_vl', 'qwen3_vl_moe', 'gemma3')
DSA_TYPES = ('deepseek_v32', 'glm_moe_dsa')
PLAIN_MOE_TYPES = ('mixtral', 'gpt_oss', 'minimax_m2', 'olmoe')
STANDARD_TYPES = ('gemma', 'gemma2', 'gemma3_text', 'phi', 'phi3', 'gpt_neox', 'gpt2', 'olmo2', 'qwen3_vl_text')
COMPRESSED_TYPES = ('sliding_attention', 'compressed_sparse_attention', 'heavily_compressed_attention')


def linear_flops(weights, input_gradient, weight_gradient):
    """FLOPs per token (or per weight-composition contraction)."""
    return 2 * weights * (1 + input_gradient + weight_gradient)


def gdn_recurrent_flops(key_dim, value_dim, heads, tokens, gradients='full'):
    # Sequential delta-rule convention: 5 KV forward; backward adds 10 KV
    # for Q/K/V gradients, or 4 KV for state propagation with gate gradients.
    factor = {'full': 15, 'gates': 9, 'forward': 5}[gradients]
    return factor * key_dim * value_dim * heads * tokens


def adapter_direction_flops(rank, inputs, outputs, identity_rows=None):
    """Detached DoRA direction: B @ A or the FSDP-compatible B(A(eye))."""
    if identity_rows is None:
        return 2 * rank * inputs * outputs
    return 2 * rank * (inputs + outputs) * identity_rows


def adapter_orthogonal_flops(rank, inputs, outputs, a_gradient, b_gradient):
    """A Aᵀ and Bᵀ B; each trainable operand contributes two derivatives."""
    return 2 * rank * rank * (inputs * (1 + 2 * a_gradient) + outputs * (1 + 2 * b_gradient))


def lora_attention_correction(config, query, key, value):
    """Difference from full QK/AV backward for an ordinary MHA/GQA layer."""
    dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
    if config.model_type in ('gpt2', 'gpt_neox'):
        dim = config.hidden_size // config.num_attention_heads
    actual = 2 * config.num_attention_heads * dim * (2 + query + key + (query or key) + value)
    return actual - 12 * config.num_attention_heads * dim


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f'MFU {name} must be a positive integer.')
    return value


def _attention_dimensions(config):
    """Projection weights and per-layer training FLOPs for each causal pair."""
    h = _positive(config.hidden_size, 'hidden_size')
    heads = _positive(config.num_attention_heads, 'num_attention_heads')
    if config.model_type == 'deepseek_v4':
        dim = _positive(config.head_dim, 'head_dim')
        qr = _positive(config.q_lora_rank, 'q_lora_rank')
        groups = _positive(config.o_groups, 'o_groups')
        rank = _positive(config.o_lora_rank, 'o_lora_rank')
        if heads % groups:
            raise ValueError('MFU grouped output projection requires whole groups of query heads.')
        return h * qr + qr * heads * dim + h * dim + heads * dim * rank + groups * rank * h, 12 * heads * dim
    if config.model_type in MLA_TYPES:
        nope = _positive(config.qk_nope_head_dim, 'qk_nope_head_dim')
        rope = _positive(config.qk_rope_head_dim, 'qk_rope_head_dim')
        value = _positive(config.v_head_dim, 'v_head_dim')
        kv_rank = _positive(config.kv_lora_rank, 'kv_lora_rank')
        q_rank = getattr(config, 'q_lora_rank', None)
        query = h * heads * (nope + rope)
        if q_rank is not None:
            q_rank = _positive(q_rank, 'q_lora_rank')
            query = h * q_rank + q_rank * heads * (nope + rope)
        weights = query + h * (kv_rank + rope) + kv_rank * heads * (nope + value) + heads * value * h
        return weights, 6 * heads * (nope + rope + value)
    dim = _positive(getattr(config, 'head_dim', None) or h // heads, 'head_dim')
    kv_heads = _positive(getattr(config, 'num_key_value_heads', None) or heads, 'num_key_value_heads')
    if config.model_type in ('gpt2', 'gpt_neox'):
        dim, kv_heads = h // heads, heads
    q, kv = heads * dim, kv_heads * dim
    gate = q if config.model_type in HYBRID_TYPES else 0
    return h * (q + gate + 2 * kv) + q * h, 12 * q


def _moe_dimensions(config, layers, top_k=None):
    """Return MoE layer count, expert count, top-k, expert/shared widths and shared gate."""
    kind = config.model_type
    if kind not in ('qwen2_moe', 'qwen3_moe', 'qwen3_vl_moe_text', 'glm4_moe', 'deepseek_v4', *PLAIN_MOE_TYPES,
                    *MLA_TYPES, *HYBRID_TYPES):
        return 0, 0, 0, 0, 0, False
    if kind == 'qwen3_5_text':
        return 0, 0, 0, 0, 0, False
    if kind == 'deepseek_v4':
        count, experts, shared = layers, config.n_routed_experts, config.intermediate_size
    elif kind in (*MLA_TYPES, 'glm4_moe'):
        first = getattr(config, 'first_k_dense_replace', 1)
        if type(first) is not int or not 0 <= first <= layers:
            raise ValueError('MFU first_k_dense_replace is outside the model layer range.')
        count = layers - first
        schedule = getattr(config, 'mlp_layer_types', None)
        if schedule is not None:
            if len(schedule) != layers or any(k not in ('dense', 'sparse') for k in schedule):
                raise ValueError('MFU requires a dense/sparse MLP schedule for every layer.')
            count = schedule.count('sparse')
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
        if kind in ('qwen3_5_moe_text', 'qwen4_exp_text'):
            count = layers
        shared = config.shared_expert_intermediate_size if kind in ('qwen2_moe', *HYBRID_TYPES) else 0
    if not count:
        return 0, 0, 0, 0, 0, False
    experts = _positive(experts, 'num_experts')
    top_k = _positive(config.num_experts_per_tok if top_k is None else top_k, 'num_experts_per_tok')
    if top_k > experts:
        raise ValueError('MFU num_experts_per_tok exceeds the number of experts.')
    width = config.intermediate_size if kind in PLAIN_MOE_TYPES else config.moe_intermediate_size
    width = _positive(width, 'moe_intermediate_size')
    if type(shared) is not int or shared < 0:
        raise ValueError('MFU shared expert width must be a nonnegative integer.')
    return count, experts, top_k, width, shared, kind in ('qwen2_moe', *HYBRID_TYPES)


def _hybrid_layer_types(config, layers):
    kinds = getattr(config, 'layer_types', None)
    if kinds is not None and config.model_type == 'qwen4_exp_text':
        kinds = ['full_attention' if kind == 'indexed_attention' else kind for kind in kinds]
    if kinds is None:
        interval = _positive(getattr(config, 'full_attention_interval', 4), 'full_attention_interval')
        kinds = ['full_attention' if (i + 1) % interval == 0 else 'linear_attention' for i in range(layers)]
    if len(kinds) != layers or any(k not in ('full_attention', 'linear_attention') for k in kinds):
        raise ValueError('MFU requires a full_attention/linear_attention schedule for every hybrid layer.')
    return kinds


def _hybrid_dimensions(config, kinds):
    linear = kinds.count('linear_attention')
    kd = _positive(config.linear_key_head_dim, 'linear_key_head_dim')
    vd = _positive(config.linear_value_head_dim, 'linear_value_head_dim')
    kh = _positive(config.linear_num_key_heads, 'linear_num_key_heads')
    vh = _positive(config.linear_num_value_heads, 'linear_num_value_heads')
    if vh % kh:
        raise ValueError('MFU requires linear value heads divisible by key heads.')
    kernel = _positive(config.linear_conv_kernel_dim, 'linear_conv_kernel_dim')
    projection = 6 * config.hidden_size * (2 * kh * kd + 3 * vh * vd + 2 * vh) * linear
    convolution = 6 * (2 * kh * kd + vh * vd) * kernel * linear
    # Same useful recurrent-state convention as verl: (2 + 1 + 2) K*V
    # products per forward token, times three for forward/backward. Chunk
    # transforms, state decay and pointwise operations are outside this count.
    recurrence = gdn_recurrent_flops(kd, vd, vh, linear)
    return linear, projection, convolution, recurrence


def _indexer_dimensions(config, layers, execution):
    if config.model_type not in DSA_TYPES:
        return 0, 0, 0
    kinds = getattr(config, 'indexer_types', None)
    count = layers
    if config.model_type == 'glm_moe_dsa' and kinds is not None:
        if len(kinds) != layers or kinds[0] != 'full' or any(k not in ('full', 'shared') for k in kinds):
            raise ValueError('MFU requires a valid full/shared indexer schedule beginning with full.')
        count = kinds.count('full')
    if execution.indexer_layers is not None:
        count = execution.indexer_layers
        # An MTP layer can reuse another layer's top-k while executing sparse attention itself.
        if type(count) is not int or not 0 <= count <= layers:
            raise ValueError('MFU execution requires a valid number of indexer layers.')
    heads = _positive(config.index_n_heads, 'index_n_heads')
    dim = _positive(config.index_head_dim, 'index_head_dim')
    rank = _positive(config.q_lora_rank, 'q_lora_rank')
    weights = rank * heads * dim + config.hidden_size * (dim + heads)
    # Integer top-k disconnects the indexer from LM loss. A backend can add
    # indexer training explicitly; detached inputs then need dW but not dX.
    return execution.indexer_projection_factor * weights * count, 2 * heads * (dim + 1) * count, count


def _sum(value):
    return value.sum() if hasattr(value, 'sum') else value


def _block_pairs(length, ratio):
    blocks, tail = length // ratio, length % ratio
    return ratio * blocks * (blocks - 1) / 2 + blocks * (tail + 1)


def _sparse_pairs(workload, limit, ratio=1):
    length = workload.sequence_lengths
    if length is None:
        raise ValueError('MFU sparse attention requires per-sequence lengths.')
    excess = (length - limit + abs(length - limit)) / 2
    prefix = length - excess
    selected = prefix * (prefix + 1) / 2 + excess * prefix
    if ratio > 1:
        # Keep the staircase remainder above the cap without subtracting two
        # O(length**2) values in the runtime's float32 statistics.
        tail = excess % ratio
        selected += ((excess - tail) * (ratio - 1) + tail * (tail + 1)) / 2
    return _sum(selected), _sum(_block_pairs(length, ratio))


def _compressed_pairs(workload, ratio, cap=None):
    length = workload.sequence_lengths
    if length is None:
        raise ValueError('MFU compressed attention requires per-sequence lengths.')
    pairs = _block_pairs(length, ratio)
    if cap is not None:
        excess = (length - cap * ratio + abs(length - cap * ratio)) / 2
        pairs = pairs - _block_pairs(excess, ratio)
    return _sum(pairs)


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
    if config.model_type == 'deepseek_v4':
        if kinds is None or len(kinds) != layers or any(kind not in COMPRESSED_TYPES for kind in kinds):
            raise ValueError('MFU requires an explicit sliding/CSA/HCA schedule for DeepSeek-V4.')
        return layers, _positive(window, 'sliding_window')
    if kinds is not None and config.model_type in DSA_TYPES:
        kinds = ['full_attention' if kind in ('indexed_attention', 'sparse_attention') else kind for kind in kinds]
    if kinds is not None:
        if len(kinds) != layers or any(k not in ('full_attention', 'sliding_attention') for k in kinds):
            raise ValueError('MFU requires full_attention or sliding_attention for every layer.')
    elif window and getattr(config, 'use_sliding_window',
                            None) is not False and config.model_type in ('qwen2', 'qwen3'):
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

    formula_version = 7
    model_types = ('llama', 'qwen2', 'qwen3', 'mistral', 'qwen2_moe', 'qwen3_moe', 'mixtral', 'glm4', 'glm4_moe',
                   *MLA_TYPES, *HYBRID_TYPES, *COMPOSITE_TYPES, *STANDARD_TYPES, *PLAIN_MOE_TYPES, 'qwen3_vl_moe_text',
                   'deepseek_v4')

    def __init__(self, config, execution=None):
        execution = execution or FlopsExecution()
        self.execution = execution
        self.lora = None
        if getattr(config, 'model_type', None) in COMPOSITE_TYPES:
            config = config.text_config
        if getattr(config, 'model_type', None) not in self.model_types:
            raise ValueError(f'Unsupported MFU model structure: {getattr(config, "model_type", None)}.')
        h = _positive(config.hidden_size, 'hidden_size')
        layers = _positive(config.num_hidden_layers, 'num_hidden_layers')
        vocab = _positive(config.vocab_size, 'vocab_size')
        weights, pair_flops = _attention_dimensions(config)
        if execution.mla_absorption:
            if config.model_type not in MLA_TYPES:
                raise ValueError('MFU latent attention execution requires an MLA model.')
            pair_flops = 6 * config.num_attention_heads * (2 * config.kv_lora_rank + config.qk_rope_head_dim)
        moe, experts, top_k, expert_width, shared_width, shared_gate = _moe_dimensions(
            config, layers, execution.moe_top_k)
        if execution.shared_expert_width is not None:
            if type(execution.shared_expert_width) is not int or execution.shared_expert_width < 0:
                raise ValueError('MFU shared expert width must be a nonnegative integer.')
            shared_width = execution.shared_expert_width
        if execution.shared_expert_gate is not None:
            shared_gate = execution.shared_expert_gate
        width = getattr(config, 'intermediate_size', None)
        if config.model_type == 'gpt2':
            width = getattr(config, 'n_inner', None) or 4 * h
        intermediate = _positive(width, 'intermediate_size') if moe < layers else 0
        self.moe_layers = moe
        is_hybrid = config.model_type in HYBRID_TYPES
        kinds = _hybrid_layer_types(config, layers) if is_hybrid else None
        linear, hybrid_projection, convolution, recurrence = _hybrid_dimensions(config, kinds) if is_hybrid else (0, 0,
                                                                                                                  0, 0)
        self.gdn_per_layer = recurrence / linear if linear else 0.
        sliding, self.sliding_window = 0, None
        if execution.attention_windows is not None:
            if len(execution.attention_windows) != layers:
                raise ValueError('MFU requires runtime window metadata for every decoder layer.')
            windows = [
                _positive(window, 'runtime attention window') for i, window in enumerate(execution.attention_windows)
                if window is not None and (kinds is None or kinds[i] == 'full_attention')
            ]
            if len(set(windows)) > 1:
                raise ValueError('MFU requires one common token window for sliding attention layers.')
            if windows:
                sliding, self.sliding_window = len(windows), windows[0]
        elif not is_hybrid:
            sliding, self.sliding_window = _sliding_layers(config, layers)
        self.projection = 6 * (layers - linear) * weights + hybrid_projection
        matrices = 2 if config.model_type in ('phi', 'gpt_neox', 'gpt2') else 3
        self.mlp = 6 * h * (matrices * (layers - moe) * intermediate + 3 * moe * top_k * expert_width)
        self.router = 6 * h * experts * moe
        self.shared_expert = moe * (18 * h * shared_width + (6 * h if shared_gate else 0))
        self.head = 6 * h * (execution.output_size or vocab)
        self.attention = pair_flops * (layers - linear - sliding)
        self.sliding_attention = pair_flops * sliding
        self.convolution, self.recurrence = convolution, recurrence
        self.indexer_projection, self.indexer_attention, indexer_count = _indexer_dimensions(config, layers, execution)
        self.indexer_backward_attention = 0
        self.indexer_backward_per_layer = 0
        self.indexer_teacher_attention = 0
        if execution.indexer_backward and config.model_type in DSA_TYPES:
            self.indexer_backward_attention = 4 * config.index_n_heads * (config.index_head_dim + 1) * indexer_count
            self.indexer_backward_per_layer = 4 * config.index_n_heads * (config.index_head_dim + 1)
            teacher_dim = config.kv_lora_rank if execution.mla_absorption else config.qk_nope_head_dim
            self.indexer_teacher_attention = 2 * config.num_attention_heads * (
                teacher_dim + config.qk_rope_head_dim) * indexer_count
        self.sparse_limit = None
        if config.model_type in DSA_TYPES:
            top_k = config.index_topk if execution.dsa_top_k is None else execution.dsa_top_k
            self.sparse_limit = _positive(top_k, 'index_topk')
        self.sparse_ratio = 1
        self.residual, self.ngram = 0, 0
        self.compressed_attention = None
        self.compressor_weights = ()
        self.residual_mixing = 0.
        if config.model_type == 'qwen4_exp_text':
            self._init_qwen4_exp(config, h, layers, linear)
        elif config.model_type == 'deepseek_v4':
            self._init_deepseek_v4(config, execution, h, layers, pair_flops)

    def _init_qwen4_exp(self, config, h, layers, linear):
        self.sparse_limit = _positive(config.indexer_budget, 'indexer_budget')
        self.sparse_ratio = _positive(config.indexer_compress_ratio, 'indexer_compress_ratio')
        if self.sparse_limit % self.sparse_ratio or config.indexer_kv_heads != 1:
            raise ValueError('MFU QSA requires a whole-block budget and one indexer KV head.')
        ih = _positive(config.indexer_n_heads, 'indexer_n_heads')
        dim = _positive(config.indexer_head_dim, 'indexer_head_dim')
        self.indexer_projection = 2 * h * (ih + 1) * dim * (layers - linear)
        self.indexer_attention = 2 * ih * dim * (layers - linear)
        branches = _positive(config.hc_count, 'hc_count')
        rank = _positive(config.hc_lowrank, 'hc_lowrank')
        self.residual = 6 * ((2 * layers + 1) * 2 * branches * h * rank + 2 * layers * branches * h * branches)
        ple = config.ple_layer_ids
        if len(set(ple)) != len(ple) or any(type(i) is not int or not 1 <= i <= layers for i in ple):
            raise ValueError('MFU PLE layer IDs must be unique one-based layer indices.')
        embed = _positive(config.ple_embed_dim, 'ple_embed_dim')
        kernel = _positive(config.ple_conv_kernel_size, 'ple_conv_kernel_size')
        self.ngram = 6 * embed * h * (branches + 1) * len(ple)
        self.convolution += 6 * branches * h * kernel * len(ple)

    def _init_deepseek_v4(self, config, execution, h, layers, pair_flops):
        csa = config.layer_types.count('compressed_sparse_attention')
        hca = config.layer_types.count('heavily_compressed_attention')
        cr = _positive(config.compress_rates['compressed_sparse_attention'], 'CSA compression ratio')
        hr = _positive(config.compress_rates['heavily_compressed_attention'], 'HCA compression ratio')
        cap = _positive(config.index_topk, 'index_topk')
        self.compressed_attention = (csa, hca, cr, hr, cap, pair_flops)
        dim = config.head_dim
        self.compressor_weights = ((4 * h * dim * csa, cr), (2 * h * dim * hca, hr))
        ih = _positive(config.index_n_heads, 'index_n_heads')
        idim = _positive(config.index_head_dim, 'index_head_dim')
        if not execution.csa_dense:
            self.indexer_projection = 2 * (4 * h * idim + config.q_lora_rank * ih * idim + h * ih) * csa
            self.indexer_attention = 2 * ih * (idim + 1) * csa
        streams = _positive(config.hc_mult, 'hc_mult')
        self.residual = 6 * h * streams**2 * (2 * layers * (streams + 2) + 1 + 2 * layers)
        self.residual_mixing = 6 * h * streams**2 * 2 * layers

    def estimate(self, workload, *, forward_only=False, adapters=True):
        pairs = workload.attention_pairs
        index_pairs = pairs
        if self.sparse_limit is not None:
            pairs, compressed_pairs = _sparse_pairs(workload, self.sparse_limit, self.sparse_ratio)
            if self.sparse_ratio > 1:
                index_pairs = compressed_pairs
        auxiliary_pairs = pairs if self.execution.indexer_sparse_loss else workload.attention_pairs
        attention = self.attention * pairs
        projection = self.projection * workload.valid_tokens
        csa_pairs = hr = None
        if self.compressed_attention is not None:
            csa, hca, cr, hr, cap, pair_flops = self.compressed_attention
            index_pairs = _compressed_pairs(workload, cr)
            csa_pairs = index_pairs if self.execution.csa_dense else _compressed_pairs(workload, cr, cap)
            attention += pair_flops * (csa * csa_pairs + hca * _compressed_pairs(workload, hr))
            for weights, ratio in self.compressor_weights:
                usable = _sum((workload.sequence_lengths // ratio) * ratio)
                projection += weights * (2 * workload.valid_tokens + 4 * usable)
        if self.sliding_attention:
            if workload.sliding_attention_pairs is None:
                raise ValueError('MFU sliding attention requires window-specific pair statistics.')
            attention = attention + self.sliding_attention * workload.sliding_attention_pairs
        result = FlopsBreakdown(
            projection, self.mlp * workload.valid_tokens, self.head * workload.lm_head_tokens, attention,
            self.router * workload.valid_tokens, self.shared_expert * workload.valid_tokens,
            self.convolution * workload.valid_tokens, self.recurrence * workload.valid_tokens,
            self.indexer_projection * workload.valid_tokens + self.indexer_attention * index_pairs
            + self.indexer_backward_attention * auxiliary_pairs, self.residual * workload.valid_tokens,
            self.ngram * workload.valid_tokens, self.indexer_teacher_attention * auxiliary_pairs)
        if forward_only:
            return self._estimate_forward_only(result, workload, index_pairs, adapters)
        if self.lora is None:
            return result
        return self._apply_lora_corrections(result, workload, pairs, auxiliary_pairs, csa_pairs, hr)

    def _estimate_forward_only(self, result, workload, index_pairs, adapters):
        values = {name: value / 3 for name, value in vars(result).items()}
        if self.compressed_attention is not None:
            values['projection'] = self.projection * workload.valid_tokens / 3 + sum(
                2 * weights * workload.valid_tokens for weights, _ in self.compressor_weights)
        divisor = self.execution.indexer_projection_factor
        values['indexer'] = (
            self.indexer_projection * 2 / divisor * workload.valid_tokens + self.indexer_attention * index_pairs)
        values['auxiliary'] = 0.
        if self.lora is not None and adapters:
            plan = self.lora
            values['adapter'] = (
                plan.adapter_forward * workload.valid_tokens + plan.head_adapter_forward * workload.lm_head_tokens
                + plan.parameter_adapter_forward + plan.indexer_adapter_forward * workload.valid_tokens
                + sum(item.adapter_forward * workload.valid_tokens for item in plan.compressed))
        return FlopsBreakdown(**values)

    def _apply_lora_corrections(self, result, workload, pairs, auxiliary_pairs, csa_pairs, hr):
        # Frozen learned matrices retain forward + dX (4TW). Restore dW only
        # for trainable base matrices, remove dX where autograd has no input
        # path, and count the actually executed LoRA factors separately.
        learned = ('projection', 'mlp', 'head', 'router', 'shared_expert', 'convolution', 'residual', 'ngram')
        values = {name: getattr(result, name) * 2 / 3 for name in learned}
        values['residual'] += self.residual_mixing / 3 * workload.valid_tokens
        plan = self.lora
        # Compressor forward sees every row; only complete blocks contribute
        # useful backward. Scale these two domains independently.
        for weights, ratio in self.compressor_weights:
            usable = _sum((workload.sequence_lengths // ratio) * ratio)
            values['projection'] += weights * (2 / 3 * workload.valid_tokens - 2 / 3 * usable)
        gradient = (2 * (plan.weight_gradient - plan.missing_input_gradient) * workload.valid_tokens + 2 *
                    (plan.head_weight_gradient - plan.head_missing_input_gradient) * workload.lm_head_tokens)
        gradient += plan.attention * pairs
        gradient += plan.residual_mixing_correction * workload.valid_tokens
        if self.compressed_attention is not None:
            gradient += plan.compressed_csa_attention * csa_pairs
            gradient += plan.compressed_hca_attention * _compressed_pairs(workload, hr)
        if plan.sliding_attention:
            gradient += plan.sliding_attention * workload.sliding_attention_pairs
        if plan.forward_only_gdn:
            gradient -= self.gdn_per_layer * 2 / 3 * plan.forward_only_gdn * workload.valid_tokens
        if plan.gate_only_gdn:
            gradient -= self.gdn_per_layer * 6 / 15 * plan.gate_only_gdn * workload.valid_tokens
        gradient += plan.indexer_projection * workload.valid_tokens
        if plan.indexer_no_backward:
            gradient -= self.indexer_backward_per_layer * plan.indexer_no_backward * auxiliary_pairs
        adapter = (
            plan.adapter * workload.valid_tokens + plan.head_adapter * workload.lm_head_tokens + plan.parameter_adapter
            + plan.indexer_adapter * workload.valid_tokens)
        for item in plan.compressed:
            usable = _sum((workload.sequence_lengths // item.ratio) * item.ratio)
            gradient += item.base_backward * usable
            adapter += item.adapter_forward * workload.valid_tokens + item.adapter_backward * usable
        return replace(result, **values, adapter=adapter, gradient=gradient)


class MtpFlopsEstimator:
    """Compose decoder work with the separately loaded MTP layers and shared head."""

    def __init__(self, primary, auxiliary, detach_head=False, active=True):
        self.primary = primary
        self.auxiliary = auxiliary
        self.detach_head = detach_head
        self.active = active
        windows = {est.sliding_window for est in [primary, *auxiliary] if est.sliding_window is not None}
        if len(windows) > 1:
            raise ValueError('MFU requires separate pair statistics for different MTP sliding windows.')
        self.sliding_window = next(iter(windows), None)

    def __getattr__(self, name):
        return getattr(self.primary, name)

    @property
    def lora(self):
        return self.primary.lora

    @lora.setter
    def lora(self, value):
        self.primary.lora = value

    def estimate(self, workload, *, forward_only=False, adapters=True):
        result = self.primary.estimate(workload, forward_only=forward_only, adapters=adapters)
        if not self.active:
            return result
        # MCore evaluates the shared head on every MTP hidden row, regardless
        # of whether the main loss selected a smaller logits_to_keep set.
        work = replace(workload, lm_head_tokens=workload.valid_tokens)
        head = self.primary.head * (1 / 3 if forward_only else (2 / 3 if self.detach_head else 1))
        if self.lora is not None:
            plan = self.lora
            if forward_only:
                if adapters:
                    head += plan.head_adapter_forward
            else:
                head = self.primary.head * 2 / 3 - 2 * plan.head_missing_input_gradient
                if not self.detach_head:
                    head += 2 * plan.head_weight_gradient
                # MCore detaches only the weight passed to the base layer.
                # The parallel LoRA wrapper still runs its own A/B backward.
                if adapters:
                    head += plan.head_adapter
        extra = sum(
            est.estimate(work, forward_only=forward_only, adapters=adapters).total + head * work.valid_tokens
            for est in self.auxiliary)
        return replace(result, auxiliary=result.auxiliary + extra)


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
