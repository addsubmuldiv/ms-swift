# Copyright (c) ModelScope Contributors. All rights reserved.
"""Compare adapter GEMMs with independent Torch forward/backward counters."""
import importlib.util
import logging
import sys
import torch
import transformers
from pathlib import Path
from peft import AdaLoraConfig, LoraConfig, get_peft_model
from torch.utils.flop_counter import FlopCounterMode
from types import ModuleType, SimpleNamespace

Qwen3Config = getattr(transformers, 'Qwen3Config', None)
Qwen3ForCausalLM = getattr(transformers, 'Qwen3ForCausalLM', None)
if Qwen3Config is None or Qwen3ForCausalLM is None:
    print('SKIP Qwen3 unavailable in installed transformers', flush=True)
    sys.exit(0)

root = Path(__file__).resolve().parents[3]
for package in ('swift', 'swift.utils', 'swift.mfu'):
    module = ModuleType(package)
    module.__path__ = [str(root / 'swift/mfu')] if package == 'swift.mfu' else []
    sys.modules[package] = module
sys.modules['swift.utils'].get_logger = lambda: logging.getLogger('mfu_reference')
for name in ('swift.mfu.estimator', 'swift.mfu.execution', 'swift.mfu.adapters', 'swift.mfu.lora'):
    spec = importlib.util.spec_from_file_location(name, root / (name.replace('.', '/') + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
core = sys.modules['swift.mfu.estimator']
Probe = sys.modules['swift.mfu.lora'].LoraFlopsProbe
torch.set_num_threads(1)

for target, variant, dropout in [
    (['q_proj', 'v_proj'], 'dora', 0.),
    (['q_proj', 'v_proj'], 'dora_no_input', 0.),
    (['q_proj', 'v_proj'], 'dora', 0.1),
    (['lm_head'], 'dora', 0.),
    (['embed_tokens'], 'embedding', 0.),
    (['embed_tokens'], 'dora', 0.),
    (['q_proj', 'v_proj'], 'adalora', 0.),
    (['lm_head'], 'adalora', 0.),
]:
    cfg = Qwen3Config(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        tie_word_embeddings=False)
    cfg._attn_implementation = 'eager'
    options = dict(target_modules=target, task_type='CAUSAL_LM', lora_dropout=dropout)
    adapter = (
        AdaLoraConfig(init_r=2, target_r=1, total_step=10, **options) if variant == 'adalora' else LoraConfig(
            r=2, use_dora=variant.startswith('dora'), **options))
    model = get_peft_model(Qwen3ForCausalLM(cfg), adapter).train()
    if variant != 'dora_no_input':
        model.enable_input_require_grads()
    probe = Probe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
    with FlopCounterMode(display=False) as counter:
        ids = torch.tensor([[1, 2, 3, 4]])
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    estimator = core.TransformerFlopsEstimator(cfg)
    estimator.lora = probe.finish()
    expected = estimator.estimate(core.Workload(4, 4, 16, 4)).total
    counts = counter.get_flop_counts()
    actual = sum(counts['Global'].values())
    actual -= sum(v for name, byop in counts.items() if name.endswith('.rotary_emb') for v in byop.values())
    assert actual == expected, (target, variant, dropout, actual, expected, estimator.lora)
    print('PASS', variant, target, 'dropout', dropout, 'FLOPs', actual, flush=True)
