# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from peft import LoraConfig, get_peft_model
from torch.utils.flop_counter import FlopCounterMode
from types import SimpleNamespace

from swift.mfu.estimator import LoraFlops, TransformerFlopsEstimator, Workload
from swift.mfu.lora import LoraFlopsProbe
from swift.mfu.session import MfuSession


def config():
    return SimpleNamespace(
        model_type='qwen3',
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32)


class TestLoraFlops(unittest.TestCase):

    def test_forward_only_indexer_base_matches_the_estimator_baseline(self):
        model = torch.nn.Module()
        model.indexer = torch.nn.Linear(8, 4)
        runtime = SimpleNamespace(device='cpu', dtype=torch.float64)
        probe = LoraFlopsProbe([model], config(), runtime, require_adapter=False)
        with torch.no_grad():
            model.indexer(torch.randn(2, 8))
        self.assertEqual(probe.finish().indexer_projection, 0)

    def test_gpt_lora_observes_first_attention(self):
        from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM

        cases = (
            (GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=16, n_head=2, vocab_size=32)), 'c_attn'),
            (GPTNeoXForCausalLM(
                GPTNeoXConfig(
                    num_hidden_layers=1, hidden_size=16, intermediate_size=32, num_attention_heads=2,
                    vocab_size=32)), 'query_key_value'),
        )
        for model, target in cases:
            with self.subTest(model=model.config.model_type):
                model = get_peft_model(model, LoraConfig(r=2, target_modules=[target]))
                probe = LoraFlopsProbe([model], model.config, SimpleNamespace(device='cpu'))
                try:
                    self.assertEqual(len(probe.attentions), 1)
                    self.assertEqual(len(probe.input_modules), 1)
                finally:
                    probe.close()

    def test_frozen_weight_still_computes_input_gradient(self):
        est = TransformerFlopsEstimator(config())
        work = Workload(5, 8, 15, 2)
        full = est.estimate(work)
        est.lora = LoraFlops(adapter=6 * 2 * (8 + 8))
        actual = est.estimate(work)
        self.assertEqual(actual.projection, full.projection * 2 / 3)
        self.assertEqual(actual.mlp, full.mlp * 2 / 3)
        self.assertEqual(actual.head, full.head * 2 / 3)
        self.assertEqual(actual.attention, full.attention)
        self.assertEqual(actual.adapter, 6 * 2 * (8 + 8) * 5)

    def test_head_adapters_use_selected_output_tokens(self):
        est = TransformerFlopsEstimator(config())
        work = Workload(5, 8, 15, 2)
        est.lora = LoraFlops(
            adapter=24,
            head_adapter=48,
            weight_gradient=10,
            head_weight_gradient=20,
            missing_input_gradient=3,
            head_missing_input_gradient=4)
        result = est.estimate(work)
        self.assertEqual(result.adapter, 24 * 5 + 48 * 2)
        self.assertEqual(result.gradient, 2 * (10 - 3) * 5 + 2 * (20 - 4) * 2)


class TestLoraProbe(unittest.TestCase):

    def probe(self, input_grad, modules_to_save=None):
        model = get_peft_model(
            torch.nn.Sequential(torch.nn.Linear(3, 4, bias=False), torch.nn.Linear(4, 2, bias=False)),
            LoraConfig(r=2, target_modules=['0'], modules_to_save=modules_to_save))
        probe = LoraFlopsProbe([model], config(), SimpleNamespace(device='cpu', dtype=torch.float64))
        x = torch.randn(5, 3, requires_grad=input_grad)
        with FlopCounterMode(display=False) as counter:
            model(x).sum().backward()
        plan = probe.finish()
        actual = sum(counter.get_flop_counts()['Global'].values())
        expected = (4 * (3 * 4 + 4 * 2) + 2 * (plan.weight_gradient - plan.missing_input_gradient) + plan.adapter) * 5
        self.assertEqual(actual, expected)
        self.assertEqual(sum(len(m._forward_hooks) for m in model.modules()), 0)
        return plan

    def test_no_forced_embedding_gradient_counts_lora_a_dW_without_dX(self):
        plan = self.probe(False)
        self.assertEqual(plan.missing_input_gradient, 3 * 4)
        self.assertEqual(plan.adapter, 4 * 3 * 2 + 6 * 2 * 4)

    def test_forced_input_gradient_counts_both_adapter_factors_in_full(self):
        self.assertEqual(self.probe(True).adapter, 6 * (3 * 2 + 2 * 4))

    def test_modules_to_save_restores_base_weight_gradient_once(self):
        self.assertEqual(self.probe(True, ['1']).weight_gradient, 4 * 2)

    def test_expert_not_hit_in_first_batch_still_has_a_logical_adapter(self):

        class Experts(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.experts = torch.nn.ModuleList([torch.nn.Linear(3, 4, bias=False) for _ in range(2)])

            def forward(self, x):
                return self.experts[0](x)

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.mlp = Experts()

            def forward(self, x):
                return self.mlp(x)

        model = get_peft_model(Model(), LoraConfig(r=2, target_modules=['experts.0', 'experts.1']))
        cfg = config()
        cfg.num_experts, cfg.num_experts_per_tok = 2, 1
        for input_grad in (False, True):
            probe = LoraFlopsProbe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
            with FlopCounterMode(display=False) as counter:
                model(torch.randn(5, 3, requires_grad=input_grad)).sum().backward()
            plan = probe.finish()
            expected = (4 * 3 * 4 - 2 * plan.missing_input_gradient + plan.adapter) * 5
            self.assertEqual(sum(counter.get_flop_counts()['Global'].values()), expected)
        self.assertEqual(plan.adapter, 6 * (3 * 2 + 2 * 4))

    def test_inactive_adapter_does_not_add_work(self):
        model = get_peft_model(
            torch.nn.Sequential(torch.nn.Linear(3, 4, bias=False)), LoraConfig(r=2, target_modules=['0']))
        model.add_adapter('inactive', LoraConfig(r=5, target_modules=['0']))
        probe = LoraFlopsProbe([model], config(), SimpleNamespace(device='cpu', dtype=torch.float64))
        model(torch.randn(5, 3, requires_grad=True)).sum().backward()
        self.assertEqual(probe.finish().adapter, 6 * (3 * 2 + 2 * 4))

    def test_parallel_embedding_lookup_is_not_a_frozen_dense_matrix(self):

        class Embedding(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.num_embeddings, self.embedding_dim = 8, 3
                self.weight = torch.nn.Parameter(torch.randn(8, 3))

            def forward(self, x):
                return torch.nn.functional.embedding(x, self.weight)

        model = get_peft_model(
            torch.nn.Sequential(Embedding(), torch.nn.Linear(3, 4, bias=False)), LoraConfig(r=2, target_modules=['1']))
        probe = LoraFlopsProbe([model], config(), SimpleNamespace(device='cpu', dtype=torch.float64))
        model(torch.tensor([1, 2, 3])).sum().backward()
        self.assertEqual(probe.finish().missing_input_gradient, 3 * 4)

    def test_parameter_lora_counts_weight_composition_per_microbatch(self):

        class Experts(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(2, 4, 3))

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight[0])

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.experts = Experts()

            def forward(self, x):
                return self.experts(x)

        cfg = config()
        cfg.num_experts, cfg.num_experts_per_tok = 2, 1
        try:
            adapter_config = LoraConfig(r=2, target_modules=[], target_parameters=['experts.weight'])
        except TypeError as exc:
            self.skipTest(f'PEFT target_parameters is unavailable: {exc}')
        model = get_peft_model(Model(), adapter_config)
        probe = LoraFlopsProbe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
        with FlopCounterMode(display=False) as counter:
            model(torch.randn(5, 3, requires_grad=True)).sum().backward()
        plan = probe.finish()
        self.assertEqual(plan.weight_gradient, 4 * 3)
        self.assertEqual(plan.parameter_adapter, 6 * 2 * 4 * 3 * 2)
        self.assertEqual(sum(counter.get_flop_counts()['Global'].values()), 6 * 5 * 4 * 3 + plan.parameter_adapter)

    def test_text_plan_excludes_dummy_vision_execution(self):

        class LanguageModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Linear(3, 3, bias=False)
                self.layers = torch.nn.ModuleList([layer])

            def forward(self, x):
                return self.layers[0].self_attn(x)

        class Composite(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.language_model = LanguageModel()
                self.visual = torch.nn.Linear(3, 3, bias=False)
                self.lm_head = torch.nn.Linear(3, 2, bias=False)

            def forward(self, x):
                self.visual(torch.zeros_like(x))
                return self.lm_head(self.language_model(x))

        model = get_peft_model(Composite(), LoraConfig(r=2, target_modules=['self_attn']))
        cfg = SimpleNamespace(model_type='qwen3_5', text_config=config())
        probe = LoraFlopsProbe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
        model(torch.randn(5, 3, requires_grad=True)).sum().backward()
        self.assertEqual(probe.finish().missing_input_gradient, 0)

    def test_first_training_scope_finalizes_plan_before_estimating_work(self):
        try:
            from .test_mfu_session import FakeRuntime
        except ImportError:
            from test_mfu_session import FakeRuntime
        runtime = FakeRuntime()
        model = get_peft_model(
            torch.nn.Sequential(torch.nn.Linear(3, 4, bias=False)), LoraConfig(r=2, target_modules=['0']))
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        probe = LoraFlopsProbe([model], config(), runtime)
        session.lora_probe = probe
        session.resume()
        with session.training_microbatch():
            session.capture({'input_ids': torch.zeros(1, 5, dtype=torch.long), 'attention_mask': torch.ones(1, 5)})
            model(torch.randn(5, 3)).sum().backward()
        self.assertIsNotNone(session.estimator.lora)
        self.assertTrue(probe.closed)
        session.end_update()
        runtime.now = 1
        self.assertGreater(session.consume_metrics()['perf/mfu'], 0)

    def test_block_sparse_moe_watches_unhit_sequential_experts(self):
        cfg = config()
        cfg.model_type = 'mixtral'
        cfg.num_local_experts = 2
        cfg.num_experts_per_tok = 1

        class BlockSparseMoe(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.experts = torch.nn.ModuleList(
                    [torch.nn.Linear(3, 4, bias=False),
                     torch.nn.Linear(3, 4, bias=False)])

            def forward(self, x):
                # Only expert 0 receives tokens in the first batch.
                return self.experts[0](x)

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.block_sparse_moe = BlockSparseMoe()

            def forward(self, x):
                return self.block_sparse_moe(x)

        model = get_peft_model(Model(), LoraConfig(r=2, target_modules=['0', '1']))
        probe = LoraFlopsProbe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
        model(torch.randn(5, 3, requires_grad=True)).sum().backward()
        plan = probe.finish()
        # Both experts scale by top_k / experts = 1/2, so total adapter FLOPs equals one active expert.
        self.assertEqual(plan.adapter, 6 * 2 * (3 + 4))

        # Auxiliary no_grad calls (out-of-scope rollout/eval OR in-scope ref/KL forward) hitting
        # expert 1 must not prevent expert 1 from inheriting the grad-enabled parent path.
        try:
            from .test_mfu_session import FakeRuntime
        except ImportError:
            from test_mfu_session import FakeRuntime
        from swift.mfu.estimator import TransformerFlopsEstimator
        from swift.mfu.session import MfuSession

        class RoutedMoe(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.experts = torch.nn.ModuleList(
                    [torch.nn.Linear(3, 4, bias=False),
                     torch.nn.Linear(3, 4, bias=False)])

            def forward(self, x, expert_idx=0):
                return self.experts[expert_idx](x)

        class TwoPathModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.block_sparse_moe = RoutedMoe()

            def forward(self, x, expert_idx=0):
                return self.block_sparse_moe(x, expert_idx=expert_idx)

        model2 = get_peft_model(TwoPathModel(), LoraConfig(r=2, target_modules=['0', '1']))
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        probe2 = LoraFlopsProbe([model2], cfg, runtime, session=session)
        session.lora_probe = probe2
        # Out-of-scope no_grad call (e.g. eval_on_start / exclude()) must be ignored completely.
        with torch.no_grad():
            model2(torch.randn(4, 3), expert_idx=1)
        self.assertEqual(probe2.states, {})
        # In-scope no_grad call hits expert 1; grad-enabled training call hits only expert 0.
        with session.training_microbatch():
            with torch.no_grad():
                model2(torch.randn(4, 3), expert_idx=1)
            model2(torch.randn(5, 3, requires_grad=True), expert_idx=0).sum().backward()
        self.assertEqual(session.estimator.lora.adapter, 6 * 2 * (3 + 4))
        self.assertEqual(session.estimator.lora.missing_input_gradient, 0)

        # Unhit expert down_proj inherits sibling expert's input_grad=True even when layer input has no grad.
        class TwoStageExpert(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.up_proj = torch.nn.Linear(3, 4, bias=False)
                self.down_proj = torch.nn.Linear(4, 3, bias=False)

            def forward(self, x):
                return self.down_proj(self.up_proj(x))

        class TwoStageMoe(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.experts = torch.nn.ModuleList([TwoStageExpert(), TwoStageExpert()])

            def forward(self, x):
                return self.experts[0](x)

        class TwoStageModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.block_sparse_moe = TwoStageMoe()

            def forward(self, x):
                return self.block_sparse_moe(x)

        model3 = get_peft_model(TwoStageModel(), LoraConfig(r=2, target_modules=['up_proj', 'down_proj']))
        probe3 = LoraFlopsProbe([model3], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
        model3(torch.randn(5, 3, requires_grad=False)).sum().backward()
        plan3 = probe3.finish()
        # up_proj has no input grad (missing = 3*4); down_proj receives grad from up_proj LoRA (missing = 0).
        self.assertEqual(plan3.missing_input_gradient, 3 * 4)
        self.assertEqual(plan3.adapter, (4 * 2 * 3 + 6 * 2 * 4) + (6 * 2 * 4 + 6 * 2 * 3))

        # Megatron SequentialMLP nests `.experts.local_experts.<idx>.` — sibling lookup must strip <idx>.
        from swift.mfu.adapters import expert_location

        k0 = '0.decoder.layers.0.mlp.experts.local_experts.0.linear_fc2.base_layer'
        k1 = '0.decoder.layers.0.mlp.experts.local_experts.1.linear_fc2.base_layer'
        self.assertEqual(expert_location(k0), ('0.decoder.layers.0.mlp', 'linear_fc2.base_layer'))
        self.assertEqual(expert_location(k0), expert_location(k1))

    def test_real_transformer_forward_backward_reference(self):
        import subprocess
        import sys
        from pathlib import Path
        result = subprocess.run([sys.executable, str(Path(__file__).parent / 'references' / 'lora.py')],
                                capture_output=True,
                                text=True,
                                timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
