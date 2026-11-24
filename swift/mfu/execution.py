# Copyright (c) ModelScope Contributors. All rights reserved.
"""Translate loaded backend modules into logical FLOPs execution metadata.

No class-name matching and no FLOPs arithmetic: formulas stay in swift.mfu.estimator.
Pipeline stages exchange layer metadata, never parameter tensors.
"""
from .estimator import COMPOSITE_TYPES, DSA_TYPES, MLA_TYPES, FlopsExecution

LM_HEAD_NAMES = ('lm_head', 'output_layer', 'embed_out')
CLASSIFICATION_HEAD_NAMES = ('score', 'classifier')
OUTPUT_HEAD_NAMES = (*LM_HEAD_NAMES, *CLASSIFICATION_HEAD_NAMES)


def is_output_head(name):
    parts = name.split('.')
    return (any(part in parts for part in LM_HEAD_NAMES)
            or (any(part in parts for part in CLASSIFICATION_HEAD_NAMES)
                and not any(part in parts for part in ('layers', 'experts', 'local_experts', 'blocks'))))


def text_config(config):
    return config.text_config if getattr(config, 'model_type', None) in COMPOSITE_TYPES else config


def language_model(model):
    if callable(getattr(model, 'get_base_model', None)):
        model = model.get_base_model()
    for path in (('model', 'language_model'), ('language_model', ), ('model', ), ('gpt_neox', ), ('transformer', ), ()):
        candidate = model
        for name in path:
            candidate = getattr(candidate, name, None)
            if candidate is None:
                break
        if candidate is not None and any(hasattr(candidate, name) for name in ('layers', 'decoder', 'h')):
            return candidate
    return model


def decoder_layers(model):
    decoder = language_model(model)
    layers = getattr(decoder, 'layers', None)
    if layers is not None:
        return layers
    return getattr(getattr(decoder, 'decoder', None), 'layers', getattr(decoder, 'h', ()))


def _unused_parameters(indexers, training):
    if training:
        return set()
    return {id(p) for indexer in indexers for p in indexer.parameters()}


def _validate_global_layers(layers, count):
    if sorted(record[0] for record in layers) != list(range(count)):
        raise ValueError('MFU requires each global decoder layer exactly once across pipeline stages/chunks.')


def hf_mfu_execution(config, model):
    config = text_config(config)
    if config.model_type not in (*DSA_TYPES, 'qwen4_exp_text', 'deepseek_v4'):
        return FlopsExecution(), set()
    layers = decoder_layers(model)
    _validate_global_layers([(i, False) for i in range(len(layers))], config.num_hidden_layers)
    indexers = []
    for layer in layers:
        attention = getattr(layer, 'self_attn', None)
        indexer = getattr(attention, 'indexer', None)
        if config.model_type == 'deepseek_v4':
            indexer = getattr(getattr(attention, 'compressor', None), 'indexer', None)
        if indexer is not None and not getattr(attention, 'skip_topk', False):
            indexers.append(indexer)
    if config.model_type in DSA_TYPES and not indexers:
        raise ValueError('MFU cannot identify the loaded decoder indexer schedule.')
    return FlopsExecution(indexer_layers=len(indexers)), _unused_parameters(indexers, False)


def megatron_attention_windows(config, backend_config, layer_numbers):
    if config.model_type in (*DSA_TYPES, 'deepseek_v4') or not hasattr(backend_config, 'window_size'):
        return None
    window = backend_config.window_size
    full = (None, ) * len(layer_numbers)
    if not window:
        return full
    freq = getattr(backend_config, 'window_attn_skip_freq', None)
    if freq is None:
        selected = (True, ) * len(layer_numbers)
    elif type(freq) is int and freq > 0:
        selected = tuple(layer % freq != 0 for layer in layer_numbers)
    elif isinstance(freq, list) and all(1 <= layer <= len(freq) for layer in layer_numbers):
        selected = tuple(bool(freq[layer - 1]) for layer in layer_numbers)
    else:
        raise ValueError('MFU requires a valid Megatron sliding-attention layer schedule.')
    if not any(selected):
        return full
    backend = getattr(backend_config, 'attention_backend', None)
    local = getattr(backend, 'name', backend) == 'local'
    if not local and tuple(window) in ((-1, 0), (-1, -1)):
        return full  # Transformer Engine's unbounded causal attention.
    if len(window) != 2 or type(window[0]) is not int or window[0] < 0 or (local and window[1] != 0):
        raise ValueError('MFU requires a supported causal Megatron attention window.')
    # Transformer Engine normalizes the right distance to 0 for causal masks.
    width = window[0] + 1  # Include the query position itself.
    return tuple(width if active else None for active in selected)


def megatron_mfu_execution(config, backend_config, models, gather_layers=None):
    config = text_config(config)
    layers_count = config.num_hidden_layers
    if getattr(backend_config, 'num_layers', layers_count) != layers_count:
        raise ValueError('MFU requires the Megatron runtime decoder depth to match the model configuration.')
    attention_windows = megatron_attention_windows(config, backend_config, range(1, layers_count + 1))
    shared_width, shared_gate = None, None
    top_k = getattr(backend_config, 'moe_router_topk', None)
    if hasattr(backend_config, 'moe_shared_expert_intermediate_size'):
        shared_width = backend_config.moe_shared_expert_intermediate_size or 0
    if shared_width == 0:
        shared_gate = False
    elif hasattr(backend_config, 'moe_shared_expert_gate'):
        shared_gate = bool(backend_config.moe_shared_expert_gate)
    if config.model_type not in (*MLA_TYPES, 'qwen4_exp_text', 'deepseek_v4'):
        return FlopsExecution(
            shared_expert_width=shared_width,
            shared_expert_gate=shared_gate,
            moe_top_k=top_k,
            attention_windows=attention_windows), set()
    has_indexer = config.model_type in (*DSA_TYPES, 'qwen4_exp_text', 'deepseek_v4')
    layers, indexers = [], []
    for model in models:
        for layer in decoder_layers(model):
            attention = getattr(layer, 'self_attention', None)
            core = getattr(attention, 'core_attention',
                           attention) if config.model_type in (*DSA_TYPES, 'deepseek_v4') else attention
            indexer = getattr(core, 'indexer', None) if has_indexer else None
            active = indexer is not None and not getattr(core, 'skip_topk', False)
            # Absorbed MLA deliberately has no expanded K/V hidden sizes; it
            # multiplies latent KV features in attention and expands V after AV.
            absorbed = (
                config.model_type in MLA_TYPES and hasattr(attention, 'linear_kv_up_proj')
                and hasattr(attention, 'key_hidden_size') and attention.key_hidden_size is None
                and getattr(attention, 'val_hidden_size', 0) is None)
            layers.append((layer.layer_number - 1, active, absorbed))
            if active:
                indexers.append(indexer)
    global_layers = gather_layers(layers) if gather_layers is not None else layers
    _validate_global_layers(global_layers, config.num_hidden_layers)
    if config.model_type in DSA_TYPES and not any(record[1] for record in global_layers):
        raise ValueError('MFU cannot identify an active decoder indexer.')
    training = has_indexer and (getattr(backend_config, 'dsa_indexer_loss_coeff', 0.) or 0.) > 0
    if training and config.model_type == 'deepseek_v4':
        raise ValueError('MFU DeepSeek-V4 auxiliary indexer training requires a separate compressed-gradient plan.')
    execution = FlopsExecution(
        indexer_layers=sum(record[1] for record in global_layers) if has_indexer else None,
        indexer_backward=training,
        indexer_inputs_detached=True,
        indexer_sparse_loss=bool(getattr(backend_config, 'dsa_indexer_use_sparse_loss', False)),
        csa_dense=bool(getattr(backend_config, 'csa_dense_mode', False)),
        mla_absorption=any(len(record) > 2 and record[2] for record in global_layers),
        shared_expert_width=shared_width,
        shared_expert_gate=shared_gate,
        moe_top_k=top_k,
        dsa_top_k=getattr(backend_config, 'dsa_indexer_topk', None) if config.model_type in DSA_TYPES else None,
        attention_windows=attention_windows)
    return execution, _unused_parameters(indexers, training)
