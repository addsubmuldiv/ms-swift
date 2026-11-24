# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from peft import AdaLoraConfig, LoraConfig, get_peft_model

try:
    from .test_mfu_lora import config
except ImportError:
    from test_mfu_lora import config

from torch.utils.flop_counter import FlopCounterMode
from types import SimpleNamespace

from swift.mfu.adapters import matrix_elements
from swift.mfu.lora import LoraFlopsProbe
from swift.mfu.session import mfu_compute_dtype


class TestAdapterVariants(unittest.TestCase):

    def measure(self, model, inputs, base_weights, tuner_forward=False):
        probe = LoraFlopsProbe([model], config(), SimpleNamespace(device='cpu', dtype=torch.float64))
        with FlopCounterMode(display=False) as counter:
            output = model.base_model(inputs) if tuner_forward else model(inputs)
            loss = output.loss if hasattr(output, 'loss') else output.sum()
            loss.backward()
        plan = probe.finish()
        expected = inputs.shape[0] * (4 * base_weights + 2 * (plan.weight_gradient - plan.missing_input_gradient)
                                      + plan.adapter) + plan.parameter_adapter
        self.assertEqual(sum(counter.get_flop_counts()['Global'].values()), expected)
        self.assertFalse(probe.handles)
        return plan

    def test_dora_detached_direction_and_token_projections(self):
        for dropout in (0., 0.1):
            with self.subTest(dropout=dropout):
                model = get_peft_model(
                    torch.nn.Sequential(torch.nn.Linear(3, 4, bias=False)),
                    LoraConfig(r=2, target_modules=['0'], use_dora=True, lora_dropout=dropout))
                self.measure(model, torch.randn(5, 3, requires_grad=True), 3 * 4)

    def test_embedding_lora_lookup_then_low_rank_projection(self):
        model = get_peft_model(
            torch.nn.Sequential(torch.nn.Embedding(16, 3), torch.nn.Linear(3, 4, bias=False)),
            LoraConfig(r=2, target_modules=['0']))
        plan = self.measure(model, torch.tensor([1, 3, 4, 1, 2]), 3 * 4)
        self.assertEqual(plan.adapter, 6 * 2 * 3)

    def test_dora_without_input_gradient_and_with_checkpoint(self):
        from torch.utils.checkpoint import checkpoint
        for input_gradient in (False, True):
            model = get_peft_model(
                torch.nn.Sequential(torch.nn.Linear(3, 4, bias=False)),
                LoraConfig(r=2, target_modules=['0'], use_dora=True))
            self.measure(model, torch.randn(5, 3, requires_grad=input_gradient), 3 * 4)
            probe = LoraFlopsProbe([model], config(), SimpleNamespace(device='cpu', dtype=torch.float64))
            checkpoint(model, torch.randn(5, 3, requires_grad=True), use_reentrant=True).sum().backward()
            plan = probe.finish()
            self.assertEqual(plan.adapter, 6 * 2 * (3 + 4))
            self.assertEqual(plan.parameter_adapter, 2 * 3 * 2 * (3 + 4))

    def test_embedding_dora_materializes_direction_once(self):
        model = get_peft_model(
            torch.nn.Sequential(torch.nn.Embedding(16, 3), torch.nn.Linear(3, 4, bias=False)),
            LoraConfig(r=2, target_modules=['0'], use_dora=True))
        layer = model.base_model.model[0]
        if not getattr(layer, 'use_dora', {}).get('default', False):
            self.skipTest('This PEFT version has no embedding DoRA.')
        plan = self.measure(model, torch.tensor([1, 3, 4, 1, 2]), 3 * 4)
        self.assertGreater(plan.parameter_adapter, 0)

    def test_zero3_placeholder_preserves_logical_matrix(self):
        from swift.mfu.lora import _matrix_parameters

        layer = torch.nn.Linear(8, 16, bias=False)
        layer.weight.ds_shape = layer.weight.shape
        layer.weight.ds_numel = layer.weight.numel()
        layer.weight.data = torch.empty(0)
        self.assertEqual(_matrix_parameters(layer), [('weight', layer.weight)])
        self.assertEqual(matrix_elements(layer, layer.weight), 128)

    def test_qlora_uses_logical_weight_shape_and_compute_precision(self):
        weight = torch.nn.Parameter(torch.empty(12, 1, dtype=torch.uint8), requires_grad=False)
        weight.quant_state = object()
        self.assertEqual(matrix_elements(SimpleNamespace(in_features=8, out_features=3), weight), 24)
        cfg = SimpleNamespace(quantization_config={
            'quant_method': 'bitsandbytes',
            'load_in_4bit': True,
            'bnb_4bit_compute_dtype': 'bfloat16'
        })
        self.assertEqual(mfu_compute_dtype(cfg, torch.float32), torch.bfloat16)
        cfg.quantization_config['quant_method'] = 'gptq'
        with self.assertRaisesRegex(ValueError, 'bitsandbytes'):
            mfu_compute_dtype(cfg, torch.bfloat16)

    def test_adalora_dense_rank_and_orthogonal_regularizer(self):

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(3, 4, bias=False)

            def forward(self, x, with_loss=True):
                y = self.proj(x)
                return SimpleNamespace(loss=y.square().mean() if with_loss else None, logits=y)

        model = get_peft_model(Model(), AdaLoraConfig(init_r=2, target_r=1, total_step=10, target_modules=['proj']))
        # Generic PeftModel delegates to the base model, while causal-LM
        # wrappers invoke AdaLoraModel.forward (including its regularizer).
        plain = self.measure(model, torch.randn(5, 3, requires_grad=True), 3 * 4)
        self.assertEqual(plain.parameter_adapter, 0)
        plan = self.measure(model, torch.randn(5, 3, requires_grad=True), 3 * 4, tuner_forward=True)
        self.assertEqual(plan.adapter, 6 * 2 * (3 + 4))
        self.assertEqual(plan.parameter_adapter, 6 * 2 * 2 * (3 + 4))
        probe = LoraFlopsProbe([model], config(), SimpleNamespace(device='cpu'))
        student = model.base_model(torch.randn(5, 3, requires_grad=True))
        with torch.no_grad():
            model.base_model(torch.randn(3, 3), with_loss=False)
        student.loss.backward()
        self.assertEqual(probe.finish().parameter_adapter, plan.parameter_adapter)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if 'lora_E' in name:
                    parameter.zero_()
        masked = self.measure(model, torch.randn(5, 3, requires_grad=True), 3 * 4, tuner_forward=True)
        self.assertEqual(masked.adapter, plan.adapter)
        self.assertEqual(masked.parameter_adapter, plan.parameter_adapter)

        from swift.mfu.estimator import TransformerFlopsEstimator
        from swift.mfu.session import MfuSession, capture_workload
        from tests.mfu.test_mfu_session import FakeRuntime

        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        session.lora_probe = LoraFlopsProbe([model], config(), runtime, session=session)
        batch = {'input_ids': torch.ones(1, 5, dtype=torch.long), 'attention_mask': torch.ones(1, 5)}
        inputs = torch.randn(5, 3, requires_grad=True)
        for with_loss, use_loss in ((True, False), (True, True), (False, False)):
            with self.subTest(with_loss=with_loss, use_loss=use_loss):
                session.resume()
                with session.training_microbatch(), FlopCounterMode(display=False) as counter:
                    session.capture(batch)
                    output = model.base_model(inputs, with_loss=with_loss)
                    loss = output.logits.sum()
                    if use_loss:
                        loss = loss + output.loss
                    loss.backward()
                session.end_update()
                runtime.now += 1
                text_flops = session.estimator.estimate(capture_workload(batch)).total
                counted = sum(counter.get_flop_counts()['Global'].values())
                regularizer = counted - (4 * 3 * 4 + plan.adapter) * len(inputs)
                self.assertEqual(session.consume_metrics()['perf/model_flops'] - text_flops, regularizer)
        session.close()
        self.assertFalse(model.base_model._forward_hooks)

    def test_fsdp1_resharded_variants_keep_logical_dimensions(self):
        # FSDP1 reshards parameters to 1D FlatParameter shards without ds_shape/ds_numel
        # before AdapterVariants.finish() runs. Captured logical dimensions must survive.
        dora_model = get_peft_model(
            torch.nn.Sequential(torch.nn.Linear(3, 4, bias=False)),
            LoraConfig(r=2, target_modules=['0'], use_dora=True))
        probe = LoraFlopsProbe([dora_model], config(), SimpleNamespace(device='cpu', dtype=torch.float64))
        dora_model(torch.randn(5, 3, requires_grad=True)).sum().backward()
        for param in dora_model.parameters():
            param.data = torch.empty(1)
        plan = probe.finish()
        self.assertEqual(plan.adapter, 6 * 2 * (3 + 4))
        self.assertEqual(plan.parameter_adapter, 2 * 3 * 2 * (3 + 4))

        emb_model = get_peft_model(
            torch.nn.Sequential(torch.nn.Embedding(16, 3), torch.nn.Linear(3, 4, bias=False)),
            LoraConfig(r=2, target_modules=['0']))
        emb_probe = LoraFlopsProbe([emb_model], config(), SimpleNamespace(device='cpu', dtype=torch.float64))
        emb_model(torch.tensor([1, 3, 4, 1, 2])).sum().backward()
        for param in emb_model.parameters():
            param.data = torch.empty(1)
        self.assertEqual(emb_probe.finish().adapter, 6 * 2 * 3)

    def test_direct_dora_multi_forward_does_not_misclassify_as_eye(self):
        from swift.mfu.adapters import AdapterVariants, DirectionAdapter
        from swift.mfu.estimator import adapter_direction_flops

        variants = AdapterVariants(lambda *a: 1., lambda *a: 1.)
        variants.calls['a'] = []
        variants.directions.append(DirectionAdapter('k', 'a', 2, 3, 4, 1., None, False))
        # Two ordinary non-square activation forwards (e.g. GRPO multi-chunk) with direct B @ A DoRA.
        variants.observe('a', (torch.randn(1, 5, 3), ), True)
        variants.observe('a', (torch.randn(1, 7, 3), ), True)
        values = {'parameter_adapter': 0., 'parameter_adapter_forward': 0.}
        variants.finish({'k': (True, True, True)}, values)
        self.assertEqual(values['parameter_adapter'], adapter_direction_flops(2, 3, 4))

    def test_dora_dropout_detects_training_mode_switched_after_install(self):
        # Installing LoraFlopsProbe while model is in eval() (e.g. after evaluate() before next train())
        # must still count DoRA's repeated base projection once training_step() calls model.train().
        model = get_peft_model(
            torch.nn.Sequential(torch.nn.Linear(3, 4, bias=False)),
            LoraConfig(r=2, target_modules=['0'], use_dora=True, lora_dropout=0.1))
        model.eval()
        probe = LoraFlopsProbe([model], config(), SimpleNamespace(device='cpu', dtype=torch.float64))
        model.train()
        with FlopCounterMode(display=False) as counter:
            model(torch.randn(5, 3, requires_grad=True)).sum().backward()
        plan = probe.finish()
        expected = 5 * (4 * 3 * 4 + 2 *
                        (plan.weight_gradient - plan.missing_input_gradient) + plan.adapter) + plan.parameter_adapter
        self.assertEqual(sum(counter.get_flop_counts()['Global'].values()), expected)

    def test_transformer_adapter_reference(self):
        import subprocess
        import sys
        from pathlib import Path
        result = subprocess.run(
            [sys.executable, str(Path(__file__).parent / 'references' / 'adapters.py')],
            capture_output=True,
            text=True,
            timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
