# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from types import SimpleNamespace

from swift.mfu.estimator import FlopsExecution, TransformerFlopsEstimator, Workload
from swift.mfu.execution import hf_mfu_execution, megatron_mfu_execution


def config():
    return SimpleNamespace(
        model_type='glm_moe_dsa',
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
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
        index_head_dim=4,
        index_n_heads=2,
        index_topk=2,
        indexer_types=['full', 'shared', 'full', 'shared'])


def indexer():
    # Arbitrary class names: identify structure and layer position, not a class-name string.
    return torch.nn.Linear(8, 4)


def hf_model():
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList()
    for i in range(4):
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.indexer = indexer() if i % 2 == 0 else None
        model.model.layers.append(layer)
    return model


def mg_model(ids):
    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList()
    for i in ids:
        layer = torch.nn.Module()
        layer.layer_number = i + 1
        layer.self_attention = torch.nn.Module()
        layer.self_attention.core_attention = torch.nn.Module()
        core = layer.self_attention.core_attention
        core.indexer = indexer() if i % 2 == 0 else None
        core.skip_topk = i % 2 != 0
        model.decoder.layers.append(layer)
    return model


class TestExecutionPlans(unittest.TestCase):

    def test_megatron_uses_runtime_causal_window_selection(self):
        cfg = SimpleNamespace(
            model_type='qwen3',
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32)
        work = Workload(8, 8, 36, 8, sliding_attention_pairs=26, sequence_lengths=8)
        for freq, expected in ((None, 2 * 26), (2, 26 + 36), ([0, 1], 36 + 26), (1, 2 * 36)):
            backend = SimpleNamespace(window_size=(3, 0), window_attn_skip_freq=freq, num_layers=2)
            plan, _ = megatron_mfu_execution(cfg, backend, [])
            result = TransformerFlopsEstimator(cfg, plan).estimate(work)
            self.assertEqual(result.attention, 96 * expected)

    def test_megatron_normalizes_te_causal_windows_only_on_active_layers(self):
        cfg = SimpleNamespace(model_type='qwen3', num_hidden_layers=3)
        for window, expected in (((-1, 0), (None, ) * 3), ((-1, -1), (None, ) * 3), ((3, 2), (4, None, 4))):
            backend = SimpleNamespace(
                window_size=window, window_attn_skip_freq=2, attention_backend=SimpleNamespace(name='auto'))
            plan, _ = megatron_mfu_execution(cfg, backend, [])
            self.assertEqual(plan.attention_windows, expected)
        backend = SimpleNamespace(window_size=(3, 2), window_attn_skip_freq=1, attention_backend='local')
        plan, _ = megatron_mfu_execution(cfg, backend, [])
        self.assertEqual(plan.attention_windows, (None, ) * 3)
        backend.window_attn_skip_freq = 2
        with self.assertRaisesRegex(ValueError, 'causal Megatron attention window'):
            megatron_mfu_execution(cfg, backend, [])

    def test_megatron_rejects_unmapped_runtime_decoder_depth(self):
        cfg = SimpleNamespace(model_type='qwen3', num_hidden_layers=2)
        with self.assertRaisesRegex(ValueError, 'runtime decoder depth'):
            megatron_mfu_execution(cfg, SimpleNamespace(num_layers=1), [])

    def test_megatron_dsa_uses_runtime_topk_for_attention_and_sparse_loss(self):
        cfg = config()
        backend = SimpleNamespace(dsa_indexer_topk=4, dsa_indexer_loss_coeff=0.1, dsa_indexer_use_sparse_loss=True)
        plan, _ = megatron_mfu_execution(cfg, backend, [mg_model(range(cfg.num_hidden_layers))])
        estimate = TransformerFlopsEstimator(cfg, plan).estimate(Workload(5, 5, 15, 5, sequence_lengths=5))
        self.assertEqual(estimate.attention, 4704)
        self.assertEqual(estimate.auxiliary, 448)

    def test_hf_uses_actual_schedule_without_concrete_class_names(self):
        plan, unused = hf_mfu_execution(config(), hf_model())
        self.assertEqual(plan.indexer_layers, 2)
        self.assertFalse(plan.indexer_backward)
        self.assertEqual(len(unused), 4)

    def test_hf_older_backend_counts_actual_unshared_indexers(self):
        model = hf_model()
        for layer in model.model.layers:
            layer.self_attn.indexer = indexer()
        plan, _ = hf_mfu_execution(config(), model)
        self.assertEqual(plan.indexer_layers, 4)

    def test_mcore_pp_reports_global_layers_and_keeps_gradient_semantics(self):
        cfg = SimpleNamespace(dsa_indexer_loss_coeff=0.1, dsa_indexer_use_sparse_loss=True)
        plan, unused = megatron_mfu_execution(
            config(), cfg, [mg_model([0, 1])], gather_layers=lambda local: local + [(2, True), (3, False)])
        self.assertEqual(plan.indexer_layers, 2)
        self.assertTrue(plan.indexer_backward)
        self.assertTrue(plan.indexer_inputs_detached)
        self.assertTrue(plan.indexer_sparse_loss)
        self.assertEqual(unused, set())

    def test_interleaved_chunks_count_each_global_layer_once(self):
        plan, _ = megatron_mfu_execution(config(), SimpleNamespace(dsa_indexer_loss_coeff=0.),
                                         [mg_model([0, 2]), mg_model([1, 3])])
        self.assertEqual(plan.indexer_layers, 2)

    def test_mtp_reusing_dsa_indices_keeps_sparse_attention_only(self):
        cfg = config()
        cfg.num_hidden_layers = cfg.first_k_dense_replace = 1
        cfg.indexer_types = ['full']
        work = Workload(5, 5, 15, 5, sequence_lengths=5)
        own_index = TransformerFlopsEstimator(cfg, FlopsExecution(indexer_layers=1)).estimate(work)
        shared = TransformerFlopsEstimator(cfg, FlopsExecution(indexer_layers=0)).estimate(work)
        self.assertEqual(shared.attention, own_index.attention)
        self.assertGreater(shared.attention, 0)
        self.assertEqual(shared.indexer, 0)

    def test_missing_and_duplicate_global_layers_are_rejected(self):
        for models in ([mg_model([0, 1])], [mg_model([0, 1, 2, 3]), mg_model([0])]):
            with self.assertRaisesRegex(ValueError, 'global decoder'):
                megatron_mfu_execution(config(), SimpleNamespace(dsa_indexer_loss_coeff=0.), models)

    def test_auxiliary_gradient_and_teacher_attention_are_separate(self):
        work = Workload(5, 8, 15, 5, sequence_lengths=5)
        inference = TransformerFlopsEstimator(config(), FlopsExecution(indexer_layers=2)).estimate(work)
        trained = TransformerFlopsEstimator(
            config(),
            FlopsExecution(
                indexer_layers=2, indexer_backward=True, indexer_inputs_detached=True,
                indexer_sparse_loss=True)).estimate(work)
        # Detached x/qr: index projection forward + dW, but no dX.
        self.assertEqual(trained.indexer - inference.indexer, 2 * 2 * (3 * 2 * 4 + 8 * 4 + 8 * 2) * 5 + 2 * 4 * 2 *
                         (4 + 1) * 9)
        # Teacher QK only: forward-only, selected keys for sparse auxiliary loss.
        self.assertEqual(trained.auxiliary, 2 * 2 * 2 * 4 * 9)
        self.assertEqual(inference.attention, trained.attention)

    def test_runtime_indexer_count_overrides_checkpoint_metadata(self):
        est = TransformerFlopsEstimator(config(), FlopsExecution(indexer_layers=4))
        reference = TransformerFlopsEstimator(config(), FlopsExecution(indexer_layers=2))
        work = Workload(5, 5, 15, 5, sequence_lengths=5)
        self.assertEqual(est.estimate(work).indexer, 2 * reference.estimate(work).indexer)

    def test_auxiliary_default_uses_configured_shared_schedule(self):
        a = TransformerFlopsEstimator(config(), FlopsExecution(indexer_backward=True))
        b = TransformerFlopsEstimator(config(), FlopsExecution(indexer_layers=2, indexer_backward=True))
        work = Workload(5, 5, 15, 5, sequence_lengths=5)
        self.assertEqual(a.estimate(work), b.estimate(work))

    def test_current_transformers_sparse_attention_layer_labels(self):
        cfg = config()
        cfg.layer_types = ['indexed_attention'] * cfg.num_hidden_layers
        result = TransformerFlopsEstimator(cfg).estimate(Workload(5, 5, 15, 5, sequence_lengths=5))
        self.assertEqual(result.attention, 336 * 9)

    def test_absorbed_mla_uses_latent_attention_and_teacher_dimensions(self):
        model = mg_model([0, 1, 2, 3])
        for layer in model.decoder.layers:
            attn = layer.self_attention
            attn.linear_kv_up_proj = torch.nn.Linear(2, 10)
            attn.key_hidden_size = None
            attn.val_hidden_size = None
        plan, _ = megatron_mfu_execution(config(), SimpleNamespace(dsa_indexer_loss_coeff=.1), [model])
        self.assertTrue(plan.mla_absorption)
        result = TransformerFlopsEstimator(config(), plan).estimate(Workload(5, 5, 15, 5, sequence_lengths=5))
        self.assertEqual(result.attention, 6 * 2 * (2 * 2 + 2) * 4 * 9)
        self.assertEqual(result.auxiliary, 2 * 2 * (2 + 2) * 2 * 15)

    def test_absorbed_mla_works_for_non_dsa_mla_models(self):
        cfg = config()
        cfg.model_type = 'deepseek_v3'
        model = mg_model([0, 1, 2, 3])
        for layer in model.decoder.layers:
            attn = layer.self_attention
            attn.linear_kv_up_proj = torch.nn.Linear(2, 10)
            attn.key_hidden_size = None
            attn.val_hidden_size = None
        plan, unused = megatron_mfu_execution(cfg, SimpleNamespace(dsa_indexer_loss_coeff=0.), [model])
        self.assertTrue(plan.mla_absorption)
        self.assertIsNone(plan.indexer_layers)
        self.assertEqual(unused, set())
        result = TransformerFlopsEstimator(cfg, plan).estimate(Workload(5, 5, 15, 5))
        self.assertEqual(result.attention, 6 * 2 * (2 * 2 + 2) * 4 * 15)

    def test_megatron_zero_width_shared_expert_omits_shared_gate(self):
        cfg = SimpleNamespace(
            model_type='qwen2_moe',
            hidden_size=8,
            intermediate_size=16,
            moe_intermediate_size=6,
            shared_expert_intermediate_size=0,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            mlp_only_layers=[])
        work = Workload(5, 5, 15, 5)
        hf_result = TransformerFlopsEstimator(cfg).estimate(work)
        self.assertEqual(hf_result.shared_expert, 2 * 6 * 8 * 5)
        for width in (None, 0):
            plan, _ = megatron_mfu_execution(
                cfg, SimpleNamespace(moe_shared_expert_intermediate_size=width, moe_shared_expert_gate=True), [])
            self.assertEqual(plan.shared_expert_width, 0)
            self.assertFalse(plan.shared_expert_gate)
            mg_result = TransformerFlopsEstimator(cfg, plan).estimate(work)
            self.assertEqual(mg_result.shared_expert, 0)
        plan_no_gate, _ = megatron_mfu_execution(
            cfg, SimpleNamespace(moe_shared_expert_intermediate_size=6, moe_shared_expert_gate=False), [])
        self.assertEqual(plan_no_gate.shared_expert_width, 6)
        self.assertFalse(plan_no_gate.shared_expert_gate)
        self.assertEqual(TransformerFlopsEstimator(cfg, plan_no_gate).estimate(work).shared_expert, 8640)
        plan_with_gate, _ = megatron_mfu_execution(
            cfg, SimpleNamespace(moe_shared_expert_intermediate_size=6, moe_shared_expert_gate=True), [])
        self.assertTrue(plan_with_gate.shared_expert_gate)
        self.assertEqual(TransformerFlopsEstimator(cfg, plan_with_gate).estimate(work).shared_expert, 9120)
        plan_override, _ = megatron_mfu_execution(
            cfg, SimpleNamespace(moe_shared_expert_intermediate_size=10, moe_shared_expert_gate=False), [])
        self.assertEqual(
            TransformerFlopsEstimator(cfg, plan_override).estimate(work).shared_expert, 2 * 18 * 8 * 10 * 5)

        plan_top_k, _ = megatron_mfu_execution(cfg, SimpleNamespace(moe_router_topk=1), [])
        self.assertEqual(TransformerFlopsEstimator(cfg, plan_top_k).estimate(work).mlp * 2, hf_result.mlp)


if __name__ == '__main__':
    unittest.main()
