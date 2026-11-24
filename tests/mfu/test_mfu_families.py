# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from types import SimpleNamespace

from swift.mfu.estimator import TransformerFlopsEstimator, Workload
from swift.mfu.session import build_mfu_session, capture_workload


def config(kind, **kwargs):
    values = dict(
        model_type=kind,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        hidden_act='silu',
        n_routed_experts=4,
        n_shared_experts=1,
        first_k_dense_replace=1,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        q_lora_rank=3,
        kv_lora_rank=2,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=3,
        linear_key_head_dim=2,
        linear_value_head_dim=3,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_conv_kernel_dim=4,
        layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
        num_experts=4,
        shared_expert_intermediate_size=6,
        index_head_dim=4,
        index_n_heads=2,
        index_topk=2)
    values.update(kwargs)
    return SimpleNamespace(**values)


class TestModelFamilies(unittest.TestCase):

    def test_mainstream_dense_mlp_shapes(self):
        for kind, activation, matrices in [('gemma', 'gelu_pytorch_tanh', 3), ('gemma2', 'gelu_pytorch_tanh', 3),
                                           ('gemma3_text', 'gelu_pytorch_tanh', 3), ('phi', 'gelu_new', 2),
                                           ('phi3', 'silu', 3), ('gpt_neox', 'gelu', 2), ('olmo2', 'silu', 3)]:
            est = TransformerFlopsEstimator(config(kind, hidden_act=activation, layer_types=None))
            self.assertEqual(est.mlp, 6 * matrices * 8 * 16 * 4)

    def test_mainstream_moe_uses_active_experts(self):
        for kind in ('gpt_oss', 'minimax_m2', 'qwen3_vl_moe_text'):
            est = TransformerFlopsEstimator(config(kind, num_local_experts=4, layer_types=None))
            width = 6 if kind == 'qwen3_vl_moe_text' else 16
            self.assertEqual(est.mlp, 18 * 8 * width * 2 * 4)
            self.assertEqual(est.router, 6 * 8 * 4 * 4)

    def test_gpt_mha_ignores_unused_gqa_configuration_fields(self):
        for kind in ('gpt2', 'gpt_neox'):
            est = TransformerFlopsEstimator(config(kind, layer_types=None, num_key_value_heads=1))
            self.assertEqual(est.projection, 6 * 4 * 4 * 8 * 8)

    def test_deepseek4_shared_kv_compression_and_hyper_connections(self):
        cfg = config(
            'deepseek_v4',
            num_hidden_layers=3,
            o_groups=1,
            o_lora_rank=2,
            hc_mult=2,
            sliding_window=2,
            layer_types=['sliding_attention', 'compressed_sparse_attention', 'heavily_compressed_attention'],
            compress_rates={
                'compressed_sparse_attention': 2,
                'heavily_compressed_attention': 4
            },
            index_topk=1)
        result = TransformerFlopsEstimator(cfg).estimate(
            Workload(8, 8, 36, 8, sliding_attention_pairs=15, sequence_lengths=8))
        self.assertEqual(result.projection, 6 * (3 * 112 + 4 * 8 * 4 + 2 * 8 * 4) * 8)
        self.assertEqual(result.attention, 96 * (3 * 15 + 7 + 6))
        self.assertEqual(result.indexer, 2 * (4 * 8 * 4 + 3 * 2 * 4 + 8 * 2) * 8 + 2 * 2 * 5 * 16)
        self.assertEqual(result.shared_expert, 3 * 18 * 8 * 16 * 8)
        self.assertEqual(result.residual, 6 * (2 * 3 * 8 * 4 * 4 + 8 * 4 + 2 * 3 * 8 * 4) * 8)

    def test_glm_dense_and_moe_attention_types(self):
        for kind in ('glm4', 'glm4_moe', 'glm4_moe_lite'):
            cfg = config(kind, layer_types=None)
            if kind == 'glm4_moe_lite':
                cfg.mlp_layer_types = ['dense', 'sparse', 'dense', 'sparse']
            est = TransformerFlopsEstimator(cfg)
            self.assertEqual(est.moe_layers, {'glm4': 0, 'glm4_moe': 3, 'glm4_moe_lite': 2}[kind])
            result = est.estimate(Workload(5, 8, 15, 5))
            self.assertEqual(result.attention, 336 * 15 if kind.endswith('lite') else 384 * 15)

    def test_qwen_hybrid_gates_conv_and_recurrence(self):
        for kind in ('qwen3_next', 'qwen3_5_text', 'qwen3_5_moe_text'):
            est = TransformerFlopsEstimator(config(kind))
            result = est.estimate(Workload(5, 8, 15, 5))
            # Three GDN layers: in(qkv,z,b,a), out; one gated GQA layer.
            self.assertEqual(result.projection, 6 * 8 * (3 * (4 + 18 + 4) + (16 + 8 + 8)) * 5)
            self.assertEqual(result.convolution, 6 * (4 + 6) * 4 * 3 * 5)
            self.assertEqual(result.recurrence, 15 * 2 * 3 * 2 * 3 * 5)
            self.assertEqual(result.attention, 96 * 15)
            self.assertEqual(est.moe_layers, 0 if kind == 'qwen3_5_text' else 4)

    def test_composite_config_and_missing_dense_width(self):
        text = config('qwen3_5_moe_text')
        del text.intermediate_size
        root = SimpleNamespace(model_type='qwen3_5_moe', text_config=text)
        est = TransformerFlopsEstimator(root)
        self.assertEqual(est.moe_layers, 4)
        self.assertGreater(est.estimate(Workload(5, 5, 15, 5)).total, 0)

    def test_qwen35_moe_executes_experts_in_every_layer(self):
        # Unlike Qwen3-Next, this model's DecoderLayer always constructs MoE;
        # legacy extra configuration fields do not alter its execution.
        est = TransformerFlopsEstimator(config('qwen3_5_moe_text', mlp_only_layers=[0], decoder_sparse_step=2))
        self.assertEqual(est.moe_layers, 4)

    def test_dsa_sparse_pairs_and_forward_only_shared_indexers(self):
        for kind in ('glm_moe_dsa', 'deepseek_v32'):
            cfg = config(kind, layer_types=None, indexer_types=['full', 'shared', 'full', 'shared'])
            if kind == 'deepseek_v32':
                del cfg.indexer_types
            est = TransformerFlopsEstimator(cfg)
            work = Workload(5, 8, 15, 5, sequence_lengths=5)
            result = est.estimate(work)
            self.assertEqual(result.attention, 336 * 9)  # 1+2+2+2+2 visible selected keys
            count = 2 if kind == 'glm_moe_dsa' else 4
            # No autograd through integer top-k. Projection and two score GEMMs run forward only.
            self.assertEqual(result.indexer, count * (2 * (3 * 2 * 4 + 8 * 4 + 8 * 2) * 5 + 2 * 2 * (4 + 1) * 15))

    def test_qsa_compressed_blocks_residual_and_ngram_projections(self):
        cfg = config(
            'qwen4_exp_text',
            indexer_budget=4,
            indexer_compress_ratio=2,
            indexer_head_dim=4,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            hc_count=4,
            hc_lowrank=3,
            ple_embed_dim=8,
            ple_layer_ids=[2],
            ple_conv_kernel_size=3)
        est = TransformerFlopsEstimator(cfg)
        result = est.estimate(Workload(7, 8, 28, 7, sequence_lengths=7))
        # Selected prefix lengths 1,2,3,4,5,4,5; complete block counts 0,1,1,2,2,3,3.
        self.assertEqual(result.attention, 96 * 24)
        self.assertEqual(result.indexer, 2 * 8 * (2 + 1) * 4 * 7 + 2 * 2 * 4 * 12)
        self.assertEqual(result.residual, 6 * ((2 * 4 + 1) * 2 * 32 * 3 + 2 * 4 * 32 * 4) * 7)
        self.assertEqual(result.ngram, 6 * 8 * (32 + 8) * 7)
        self.assertEqual(result.convolution, (6 * 10 * 4 * 3 + 6 * 32 * 3) * 7)

    def test_sparse_closed_form_matches_prefix_enumeration(self):
        from swift.mfu.estimator import _sparse_pairs
        for ratio in (1, 2, 4):
            for budget in (ratio, ratio * 3):
                for length in range(1, 25):
                    selected, indexed = _sparse_pairs(
                        Workload(length, length, 0, length, sequence_lengths=length), budget, ratio)
                    self.assertEqual(
                        selected,
                        sum(ratio * min(t // ratio, budget // ratio) + t % ratio for t in range(1, length + 1)))
                    self.assertEqual(indexed, sum(t // ratio for t in range(1, length + 1)))

    def test_invalid_schedules_fail_explicitly(self):
        for options in ({'layer_types': ['linear_attention']}, {'layer_types': ['unknown'] * 4}):
            with self.assertRaises(ValueError):
                TransformerFlopsEstimator(config('qwen3_5_text', **options))
        with self.assertRaises(ValueError):
            TransformerFlopsEstimator(config('glm_moe_dsa', indexer_types=['shared'] * 4))

    def test_sparse_counts_ignore_padding_and_reset_packed_samples(self):
        est = TransformerFlopsEstimator(config('glm_moe_dsa', layer_types=None))
        padded = capture_workload({
            'input_ids': torch.zeros(2, 5, dtype=torch.long),
            'attention_mask': torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        })
        packed = capture_workload({
            'input_ids': torch.zeros(1, 10, dtype=torch.long),
            'seq_lens': [5, 3]
        },
                                  torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3]]),
                                  padding_free=True)
        self.assertEqual(est.estimate(padded), est.estimate(packed))
        self.assertEqual(est.estimate(padded).attention, 336 * (9 + 5))

    def test_media_inputs_are_never_silently_omitted(self):
        for key in ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'inputs_embeds'):
            with self.assertRaisesRegex(ValueError, 'text execution only'):
                capture_workload({'input_ids': torch.zeros(1, 4, dtype=torch.long), key: torch.zeros(1)})

    def test_indexer_execution_requires_decoder_layer_metadata(self):
        args = SimpleNamespace(tuner_type='full')
        template = SimpleNamespace(
            task_type='causal_lm', padding_free=False, model_info=SimpleNamespace(is_multimodal=False))
        with self.assertRaisesRegex(ValueError, 'global decoder'):
            build_mfu_session(args, config('glm_moe_dsa', layer_types=None, indexer_types=['full', 'shared'] * 2),
                              torch.nn.Linear(8, 8), template, SimpleNamespace(device=torch.device('cpu')))


if __name__ == '__main__':
    unittest.main()
