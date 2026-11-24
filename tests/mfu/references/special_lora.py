# Copyright (c) ModelScope Contributors. All rights reserved.
"""Real CPU autograd reference, isolated from Swift's NPU model registration."""
import importlib.util
import logging
import sys
import tempfile
import torch
import torch.distributed as dist
import transformers
from pathlib import Path
from peft import LoraConfig, get_peft_model
from torch.utils.flop_counter import FlopCounterMode
from types import ModuleType, SimpleNamespace

DeepseekV4Config = getattr(transformers, 'DeepseekV4Config', None)
DeepseekV4ForCausalLM = getattr(transformers, 'DeepseekV4ForCausalLM', None)
if DeepseekV4Config is None or DeepseekV4ForCausalLM is None:
    print('SKIP DeepseekV4 unavailable in installed transformers', flush=True)
    sys.exit(0)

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


def verify_v4(device='cpu'):
    cfg = DeepseekV4Config(
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=6,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        q_lora_rank=3,
        o_groups=1,
        o_lora_rank=2,
        hc_mult=2,
        hc_sinkhorn_iters=2,
        sliding_window=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=1,
        vocab_size=32,
        max_position_embeddings=32,
        partial_rotary_factor=.5,
        layer_types=['sliding_attention', 'compressed_sparse_attention', 'heavily_compressed_attention'],
        compress_rates={
            'compressed_sparse_attention': 2,
            'heavily_compressed_attention': 4
        },
        mlp_layer_types=['moe'] * 3,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2)
    cfg._attn_implementation = 'eager'
    cfg._experts_implementation = 'eager'

    for length, forced, targets, kinds in [
        (8, True, 'all-linear', cfg.layer_types),
        (9, True, 'all-linear', cfg.layer_types),
        (11, True, 'all-linear', cfg.layer_types),
        (9, False, 'all-linear', cfg.layer_types),
        (9, False, ['q_b_proj'], ['compressed_sparse_attention', 'heavily_compressed_attention', 'sliding_attention']),
        (9, False, r'.*layers\.0\.self_attn\.compressor\.(kv_proj|gate_proj)',
         ['compressed_sparse_attention', 'heavily_compressed_attention', 'sliding_attention']),
    ]:
        cfg.layer_types = kinds
        model = get_peft_model(DeepseekV4ForCausalLM(cfg), LoraConfig(r=2, target_modules=targets)).to(device).train()
        if forced:
            model.enable_input_require_grads()
        execution, unused = sys.modules['swift.mfu.execution'].hf_mfu_execution(cfg, model)
        probe = Probe([model], cfg, SimpleNamespace(device=device, dtype=torch.float64), unused, execution=execution)
        with FlopCounterMode(display=False) as counter:
            model(
                input_ids=torch.arange(length, device=device).unsqueeze(0) % 30 + 1,
                use_cache=False).logits.sum().backward()
        est = core.TransformerFlopsEstimator(cfg, execution)
        est.lora = probe.finish()
        work = core.Workload(
            length,
            length,
            length * (length + 1) // 2,
            length,
            sliding_attention_pairs=2 * length - 1,
            sequence_lengths=length)
        out = est.estimate(work)
        counts = counter.get_flop_counts()
        ops = (torch.ops.aten.mm, torch.ops.aten.addmm)
        actual = sum(v for op, v in counts['Global'].items() if op in ops)
        actual += sum(v for name, byop in counts.items() if name.endswith('.o_a_proj') for op, v in byop.items()
                      if op == torch.ops.aten.bmm)
        for weights, ratio in est.compressor_weights:
            correction = sum(d.base_backward for d in est.lora.compressed if d.ratio == ratio)
            actual -= (2 * weights + correction) * (length - length // ratio * ratio)
        for domain in est.lora.compressed:
            actual -= domain.adapter_backward * (length - length // domain.ratio * domain.ratio)
        mixing = est.residual_mixing * length + est.lora.residual_mixing_correction * length
        csa_pairs = sum(min((i + 1) // 2, cfg.index_topk) for i in range(length))
        hca_pairs = sum((i + 1) // 4 for i in range(length))
        attention_correction = (
            est.lora.sliding_attention * (2 * length - 1) + est.lora.compressed_csa_attention * csa_pairs
            + est.lora.compressed_hca_attention * hca_pairs)
        expected = (
            out.projection + out.mlp + out.head + out.router + out.shared_expert + out.residual + out.adapter
            + out.gradient + est.indexer_projection * length - mixing - attention_correction)
        print(
            'V4 LoRA',
            length,
            'input_grad',
            forced,
            'target',
            targets,
            'measured',
            actual,
            'estimated',
            expected,
            flush=True)
        assert actual == expected, (actual, expected, out, est.lora)


def verify_dsa():
    from megatron.core.transformer.experimental_attention_variant.dsa import FusedDSAIndexerLoss
    with tempfile.NamedTemporaryFile() as file:
        dist.init_process_group('gloo', init_method='file://' + file.name, rank=0, world_size=1)
        pg = SimpleNamespace(tp=dist.group.WORLD, cp=dist.group.WORLD)

        class IndexerModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.indexer = torch.nn.ModuleDict(
                    dict(
                        q_proj=torch.nn.Linear(3, 8, bias=False),
                        k_proj=torch.nn.Linear(8, 4, bias=False),
                        weights_proj=torch.nn.Linear(8, 2, bias=False)))

            def forward(self, x, qr, sparse):
                q = self.indexer['q_proj'](qr.detach()).reshape(4, 1, 2, 4)
                k = self.indexer['k_proj'](x.detach())
                w = self.indexer['weights_proj'](x.detach())
                teacher = torch.randn(4, 1, 2, 4)
                mask = torch.full((4, 4), float('-inf')).triu(1)
                return FusedDSAIndexerLoss.apply(q, w, k, teacher, teacher, .5, 2, .1, mask, sparse, pg)[1]

        for sparse in (False, True):
            for targets in (['q_proj'], ['q_proj', 'k_proj', 'weights_proj']):
                model = get_peft_model(IndexerModel(), LoraConfig(r=2, target_modules=targets)).train()
                cfg = SimpleNamespace(model_type='deepseek_v32', num_hidden_layers=0)
                execution = core.FlopsExecution(indexer_backward=True, indexer_inputs_detached=True)
                probe = Probe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64), execution=execution)
                with FlopCounterMode(display=False) as counter:
                    loss = model(torch.randn(4, 1, 8), torch.randn(4, 1, 3), sparse)
                    loss.backward()
                plan = probe.finish()
                measured = sum(v for op, v in counter.get_flop_counts()['Global'].items()
                               if op in (torch.ops.aten.mm, torch.ops.aten.addmm))
                expected = (4 * (3 * 8 + 8 * 4 + 8 * 2) + plan.indexer_projection + plan.indexer_adapter) * 4
                assert measured == expected, (targets, sparse, measured, expected, plan)
                print('DSA auxiliary LoRA', targets, 'sparse', sparse, 'projection GEMMs', measured, flush=True)
        dist.destroy_process_group()


if __name__ == '__main__':
    verify_v4('cuda' if '--cuda' in sys.argv else 'cpu')
    if '--v4-only' not in sys.argv:
        verify_dsa()
