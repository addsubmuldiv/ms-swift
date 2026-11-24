# Copyright (c) ModelScope Contributors. All rights reserved.
"""Real CPU autograd reference, isolated from Swift's NPU model registration."""
import importlib.util
import logging
import sys
import torch
import transformers
from pathlib import Path
from peft import LoraConfig, get_peft_model
from torch.utils.flop_counter import FlopCounterMode
from types import ModuleType, SimpleNamespace

root = Path(__file__).resolve().parents[3]
# Load only the accounting modules, without installing Swift's global NPU
# model patches in this CPU reference subprocess.
for package in ('swift', 'swift.utils', 'swift.mfu'):
    module = ModuleType(package)
    module.__path__ = [str(root / 'swift/mfu')] if package == 'swift.mfu' else []
    sys.modules[package] = module
sys.modules['swift.utils'].get_logger = lambda: logging.getLogger('mfu_reference')
for name, path in [('swift.mfu.estimator', 'swift/mfu/estimator.py'), ('swift.mfu.execution', 'swift/mfu/execution.py'),
                   ('swift.mfu.adapters', 'swift/mfu/adapters.py'), ('swift.mfu.lora', 'swift/mfu/lora.py')]:
    spec = importlib.util.spec_from_file_location(name, root / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
core = sys.modules['swift.mfu.estimator']
Probe = sys.modules['swift.mfu.lora'].LoraFlopsProbe
torch.set_num_threads(1)

Qwen3Config = getattr(transformers, 'Qwen3Config', None)
Qwen3ForCausalLM = getattr(transformers, 'Qwen3ForCausalLM', None)
for target, forced_input, checkpoint, saved, keep in ([] if Qwen3Config is None or Qwen3ForCausalLM is None else [
    (['q_proj', 'v_proj'], True, False, None, 0),
    (['q_proj', 'v_proj'], False, False, None, 0),
    (['q_proj'], False, False, None, 0),
    (['v_proj'], False, False, None, 0),
    (['o_proj'], False, False, None, 0),
    (['gate_proj'], False, False, None, 0),
    (['lm_head'], False, False, None, 2),
    (['q_proj'], True, False, ['lm_head'], 2),
    (['q_proj', 'v_proj'], True, True, None, 0),
]):
    cfg = Qwen3Config(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32)
    cfg._attn_implementation = 'eager'
    model = get_peft_model(Qwen3ForCausalLM(cfg), LoraConfig(r=2, target_modules=target, modules_to_save=saved)).train()
    if forced_input:
        model.enable_input_require_grads()
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': True})
    probe = Probe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
    with FlopCounterMode(display=False) as counter:
        output = model(input_ids=torch.tensor([[1, 2, 3, 4]]), logits_to_keep=keep, use_cache=False)
        forward_counts = {name: dict(byop) for name, byop in counter.get_flop_counts().items()}
        output.logits.sum().backward()
    estimator = core.TransformerFlopsEstimator(cfg)
    estimator.lora = probe.finish()
    # Eager QK/AV execute the physical square. Using S² here isolates gradient
    # accounting; useful causal-pair arithmetic is tested independently.
    result = estimator.estimate(core.Workload(4, 4, 16, keep or 4))
    counts = counter.get_flop_counts()
    actual = sum(v for op, v in counts['Global'].items()
                 if op in (torch.ops.aten.mm, torch.ops.aten.addmm, torch.ops.aten.bmm))
    # Positional-frequency construction is outside the model GEMM convention.
    actual -= sum(v for name, byop in counts.items() if name.endswith('.rotary_emb') for op, v in byop.items()
                  if op in (torch.ops.aten.mm, torch.ops.aten.bmm))
    if checkpoint:
        # Reentrant checkpointing physically repeats each decoder forward.
        # Remove that measured forward, excluding the uncheckpointed head/RoPE.
        repeated = sum(forward_counts['Global'].values())
        repeated -= sum(v for name, byop in forward_counts.items() if name.endswith(('.lm_head', '.rotary_emb'))
                        for v in byop.values())
        actual -= repeated
    assert actual == result.total, (target, forced_input, checkpoint, actual, result, estimator.lora)
    assert probe.closed and not probe.handles
    print(
        'PASS',
        target,
        'input_grad',
        forced_input,
        'checkpoint',
        checkpoint,
        'head_tokens',
        keep or 4,
        'FLOPs',
        actual,
        flush=True)

mla = dict(
    n_routed_experts=4,
    n_shared_experts=1,
    num_experts_per_tok=2,
    first_k_dense_replace=1,
    moe_intermediate_size=6,
    q_lora_rank=3,
    kv_lora_rank=2,
    qk_nope_head_dim=2,
    qk_rope_head_dim=2,
    v_head_dim=3,
    n_group=1,
    topk_group=1)
hybrid = dict(
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=6,
    shared_expert_intermediate_size=6,
    linear_key_head_dim=2,
    linear_value_head_dim=4,
    linear_num_key_heads=1,
    linear_num_value_heads=2,
    linear_conv_kernel_dim=2,
    layer_types=['linear_attention', 'full_attention'])
for cfg_name, model_name, extra, targets in [
    ('Qwen3MoeConfig', 'Qwen3MoeForCausalLM', dict(num_experts=4, num_experts_per_tok=2,
                                                   moe_intermediate_size=6), ['q_proj', 'v_proj']),
    ('Qwen2MoeConfig', 'Qwen2MoeForCausalLM',
     dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=6,
          shared_expert_intermediate_size=6), ['q_proj', 'v_proj']),
    ('DeepseekV3Config', 'DeepseekV3ForCausalLM', mla, ['q_a_proj', 'kv_a_proj_with_mqa']),
    ('Qwen3NextConfig', 'Qwen3NextForCausalLM', hybrid, ['in_proj_qkvz', 'q_proj']),
    ('Qwen3_5MoeTextConfig', 'Qwen3_5MoeForCausalLM', hybrid, ['in_proj_qkv', 'q_proj']),
]:
    cfg_cls, model_cls = getattr(transformers, cfg_name, None), getattr(transformers, model_name, None)
    if cfg_cls is None or model_cls is None:
        continue
    cfg = cfg_cls(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        **extra)
    cfg._attn_implementation = 'eager'
    cfg._experts_implementation = 'eager'
    if cfg.model_type in core.MLA_TYPES:
        cfg.head_dim = cfg.qk_rope_head_dim
        cfg.num_key_value_heads = cfg.num_attention_heads
    model = get_peft_model(model_cls(cfg), LoraConfig(r=2, target_modules=targets)).train()
    model.enable_input_require_grads()
    execution, unused = sys.modules['swift.mfu.execution'].hf_mfu_execution(cfg, model)
    probe = Probe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64), unused)
    with FlopCounterMode(display=False) as counter:
        model(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits.sum().backward()
    estimator = core.TransformerFlopsEstimator(cfg, execution)
    estimator.lora = probe.finish()
    result = estimator.estimate(core.Workload(4, 4, 10, 4, sequence_lengths=4))
    expected = (
        result.projection + result.mlp + result.head + result.router + result.shared_expert + result.adapter
        + result.gradient + estimator.indexer_projection * 4)
    actual = sum(v for op, v in counter.get_flop_counts()['Global'].items()
                 if op in (torch.ops.aten.mm, torch.ops.aten.addmm))
    assert actual == expected, (cfg.model_type, actual, expected, result, estimator.lora)
    print('PASS', cfg.model_type, 'LoRA learned GEMMs', actual, flush=True)

# Modern PEFT all-linear also adapts 3D expert parameters by composing BA
# once per microbatch. Compare the whole physical matrix count, not 6rT.
for cfg_name, model_name, extra in [
    ('Qwen3MoeConfig', 'Qwen3MoeForCausalLM', dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=6)),
]:
    cls, model_cls = getattr(transformers, cfg_name, None), getattr(transformers, model_name, None)
    if cls is None or model_cls is None:
        continue
    cfg = cls(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        **extra)
    cfg._attn_implementation, cfg._experts_implementation = 'eager', 'eager'
    if cfg.model_type in core.MLA_TYPES:
        cfg.head_dim, cfg.num_key_value_heads = cfg.qk_rope_head_dim, cfg.num_attention_heads
    model = get_peft_model(model_cls(cfg), LoraConfig(r=2, target_modules='all-linear')).train()
    model.enable_input_require_grads()
    probe = Probe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
    with FlopCounterMode(display=False) as counter:
        model(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits.sum().backward()
    est = core.TransformerFlopsEstimator(cfg)
    est.lora = probe.finish()
    result = est.estimate(core.Workload(4, 4, 16, 4))
    counts = counter.get_flop_counts()
    actual = sum(v for op, v in counts['Global'].items()
                 if op in (torch.ops.aten.mm, torch.ops.aten.addmm, torch.ops.aten.bmm))
    actual -= sum(v for name, byop in counts.items() if name.endswith('.rotary_emb') for v in byop.values())
    assert actual == result.total, (cfg.model_type, actual, result, est.lora)
    print('PASS', cfg.model_type, 'all-linear including parameter composition', actual, flush=True)

cfg = transformers.MistralConfig(
    hidden_size=8,
    intermediate_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=4,
    vocab_size=32,
    sliding_window=2)
cfg._attn_implementation = 'eager'
model = get_peft_model(transformers.MistralForCausalLM(cfg), LoraConfig(r=2, target_modules=['q_proj'])).train()
probe = Probe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
model(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits.sum().backward()
plan = probe.finish()
assert plan.attention == 0 and plan.sliding_attention == -32, plan
print('PASS mistral partial gradients use sliding pairs', flush=True)
