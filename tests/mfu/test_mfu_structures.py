# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from types import SimpleNamespace

from swift.mfu.estimator import TransformerFlopsEstimator, Workload
from swift.mfu.session import build_mfu_session, capture_workload


def config(model_type='qwen3_moe', **kwargs):
    values = dict(
        model_type=model_type,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        hidden_act='silu',
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        use_sliding_window=False)
    values.update(kwargs)
    return SimpleNamespace(**values)


class TestMoeFlops(unittest.TestCase):

    def test_top_k_experts_and_router(self):
        result = TransformerFlopsEstimator(config()).estimate(Workload(5, 8, 9, 5))
        self.assertEqual(result.mlp, 34560)
        self.assertEqual(result.router, 3840)
        self.assertEqual(result.shared_expert, 0)
        self.assertEqual(result.total, result.projection + result.mlp + result.head + result.attention + result.router)

    def test_total_experts_only_changes_router_at_fixed_top_k(self):
        a = TransformerFlopsEstimator(config()).estimate(Workload(5, 8, 9, 5))
        b = TransformerFlopsEstimator(config(num_experts=8)).estimate(Workload(5, 8, 9, 5))
        self.assertEqual(a.mlp, b.mlp)
        self.assertEqual(b.router, 2 * a.router)

    def test_top_k_changes_expert_work_only(self):
        a = TransformerFlopsEstimator(config()).estimate(Workload(5, 8, 9, 5))
        b = TransformerFlopsEstimator(config(num_experts_per_tok=1)).estimate(Workload(5, 8, 9, 5))
        self.assertEqual(a.mlp, 2 * b.mlp)
        self.assertEqual(a.router, b.router)

    def test_sparse_frequency_and_dense_overrides(self):
        result = TransformerFlopsEstimator(config(decoder_sparse_step=2,
                                                  mlp_only_layers=[1])).estimate(Workload(1, 1, 1, 1))
        self.assertEqual(result.mlp, 8640)  # three dense layers and one top-2 MoE layer
        self.assertEqual(result.router, 192)

    def test_qwen2_shared_expert_and_scalar_gate(self):
        result = TransformerFlopsEstimator(config('qwen2_moe',
                                                  shared_expert_intermediate_size=10)).estimate(Workload(5, 8, 9, 5))
        self.assertEqual(result.mlp, 34560)
        self.assertEqual(result.shared_expert, 29760)
        zero_shared = TransformerFlopsEstimator(config('qwen2_moe', shared_expert_intermediate_size=0)).estimate(
            Workload(5, 8, 9, 5))
        # HF Qwen2MoeSparseMoeBlock still executes shared_expert_gate even at zero width.
        self.assertEqual(zero_shared.shared_expert, 6 * 8 * 4 * 5)

    def test_mixtral_uses_intermediate_size_for_each_expert(self):
        values = vars(config('mixtral')).copy()
        values.pop('num_experts')
        values['num_local_experts'] = 4
        result = TransformerFlopsEstimator(SimpleNamespace(**values)).estimate(Workload(5, 8, 9, 5))
        self.assertEqual(result.mlp, 92160)
        self.assertEqual(result.router, 3840)

    def test_invalid_top_k_is_rejected(self):
        for k in (0, 5):
            with self.assertRaises(ValueError):
                TransformerFlopsEstimator(config(num_experts_per_tok=k))

    def test_capacity_routing_requires_runtime_assignments(self):
        template = SimpleNamespace(
            task_type='causal_lm', padding_free=False, model_info=SimpleNamespace(is_multimodal=False))
        runtime = SimpleNamespace(device=torch.device('cpu'))
        model = torch.nn.Linear(1, 1)
        for options in ({'moe_expert_capacity_factor': 1.}, {'moe_pad_expert_input_to_capacity': True}):
            args = SimpleNamespace(tuner_type='full', **options)
            with self.assertRaisesRegex(ValueError, 'expert-assignment'):
                build_mfu_session(args, config(), model, template, runtime)


class TestMlaFlops(unittest.TestCase):

    def mla_config(self, **kwargs):
        return config(
            'deepseek_v3',
            n_routed_experts=4,
            n_shared_experts=2,
            first_k_dense_replace=1,
            q_lora_rank=kwargs.get('q_lora_rank', 3),
            kv_lora_rank=2,
            qk_nope_head_dim=2,
            qk_rope_head_dim=2,
            v_head_dim=3)

    def test_mla_low_rank_projections_and_shared_experts(self):
        result = TransformerFlopsEstimator(self.mla_config()).estimate(Workload(5, 8, 9, 5))
        self.assertEqual(result.projection, 17760)
        self.assertEqual(result.attention, 3024)
        self.assertEqual(result.mlp, 37440)
        self.assertEqual(result.router, 2880)
        self.assertEqual(result.shared_expert, 25920)

    def test_mla_without_query_compression(self):
        result = TransformerFlopsEstimator(self.mla_config(q_lora_rank=None)).estimate(Workload(5, 8, 9, 5))
        self.assertEqual(result.projection, 19680)


class TestSlidingAttention(unittest.TestCase):

    def test_window_pairs_for_padding_and_packed_samples(self):
        batch = {
            'input_ids': torch.zeros(2, 5, dtype=torch.long),
            'attention_mask': torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        }
        work = capture_workload(batch, sliding_window=2)
        self.assertEqual(work.attention_pairs, 21)
        self.assertEqual(work.sliding_attention_pairs, 14)
        packed = capture_workload({'input_ids': torch.zeros(1, 5, dtype=torch.long)},
                                  torch.tensor([[0, 1, 2, 0, 1]]),
                                  padding_free=True,
                                  sliding_window=2)
        self.assertEqual(packed.sliding_attention_pairs, 8)

    def test_mixed_full_and_window_attention(self):
        c = config(
            'qwen3', use_sliding_window=True, sliding_window=2, layer_types=['full_attention', 'sliding_attention'] * 2)
        est = TransformerFlopsEstimator(c)
        result = est.estimate(Workload(8, 10, 21, 8, sliding_attention_pairs=14))
        self.assertEqual(result.attention, 12 * 8 * (2 * 21 + 2 * 14))
        with self.assertRaises(ValueError):
            est.estimate(Workload(8, 10, 21, 8))


class TestExecutedProjectionFlops(unittest.TestCase):

    def test_transformers_linear_forward_backward_matches_structure(self):
        import subprocess
        import sys
        from pathlib import Path
        result = subprocess.run([sys.executable, str(Path(__file__).parent / 'references' / 'base.py')],
                                text=True,
                                capture_output=True,
                                timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
