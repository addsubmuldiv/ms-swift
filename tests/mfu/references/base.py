# Copyright (c) ModelScope Contributors. All rights reserved.
"""Isolated CPU reference: importing a Swift trainer can install global NPU kernels."""
import importlib.util
import sys
import torch
import transformers
from pathlib import Path
from torch.utils.flop_counter import FlopCounterMode

spec = importlib.util.spec_from_file_location('mfu_reference_core',
                                              Path(__file__).resolve().parents[3] / 'swift/mfu/estimator.py')
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
torch.set_num_threads(1)
cases = [
    ('Glm4Config', 'Glm4ForCausalLM', {}),
    ('Glm4MoeConfig', 'Glm4MoeForCausalLM',
     dict(
         n_routed_experts=4,
         num_experts_per_tok=2,
         n_shared_experts=1,
         first_k_dense_replace=1,
         moe_intermediate_size=6,
         n_group=1,
         topk_group=1)),
    ('Qwen3MoeConfig', 'Qwen3MoeForCausalLM',
     dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=6, mlp_only_layers=[0])),
    ('Qwen2MoeConfig', 'Qwen2MoeForCausalLM',
     dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=6, shared_expert_intermediate_size=10)),
    ('MixtralConfig', 'MixtralForCausalLM', dict(num_local_experts=4, num_experts_per_tok=2)),
    ('GemmaConfig', 'GemmaForCausalLM', {}),
    ('Gemma2Config', 'Gemma2ForCausalLM', dict(sliding_window=8)),
    ('Gemma3TextConfig', 'Gemma3ForCausalLM', dict(sliding_window=8)),
    ('PhiConfig', 'PhiForCausalLM', {}),
    ('Phi3Config', 'Phi3ForCausalLM', {}),
    ('GPTNeoXConfig', 'GPTNeoXForCausalLM', dict(rotary_pct=0.5)),
    ('GPT2Config', 'GPT2LMHeadModel', {}),
    ('Olmo2Config', 'Olmo2ForCausalLM', {}),
    ('OlmoeConfig', 'OlmoeForCausalLM', dict(num_experts=4, num_experts_per_tok=2)),
    ('GptOssConfig', 'GptOssForCausalLM', dict(num_local_experts=4, num_experts_per_tok=2, sliding_window=8)),
    ('MiniMaxM2Config', 'MiniMaxM2ForCausalLM', dict(num_local_experts=4, num_experts_per_tok=2)),
]
for cfg_name, model_name, extra in cases:
    cfg_cls = getattr(transformers, cfg_name, None)
    model_cls = getattr(transformers, model_name, None)
    if cfg_cls is None or model_cls is None:
        print(f'SKIP {cfg_name}: not available in Transformers {transformers.__version__}')
        continue
    cfg = cfg_cls(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=32,
        **extra)
    cfg._attn_implementation = 'eager'
    cfg._experts_implementation = 'eager'
    model = model_cls(cfg)
    with FlopCounterMode(display=False) as counter:
        model(input_ids=torch.tensor([[1, 2, 3, 4]])).logits.sum().backward()
    # Eager attention executes full-square bmm. Validate the linear GEMMs here;
    # causal useful pairs have separate hand-calculated tests.
    counts = counter.get_flop_counts()['Global']
    actual = sum(value for op, value in counts.items() if op in (torch.ops.aten.mm, torch.ops.aten.addmm))
    result = core.TransformerFlopsEstimator(cfg).estimate(core.Workload(4, 4, 10, 4, sliding_attention_pairs=10))
    expected = result.projection + result.mlp + result.head + result.router + result.shared_expert
    assert actual == expected, (cfg.model_type, actual, expected)
    print(cfg.model_type, actual)
