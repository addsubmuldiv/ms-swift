# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest

try:
    from .test_mfu_lora import config
    from .test_mfu_session import FakeRuntime
except ImportError:
    from test_mfu_lora import config
    from test_mfu_session import FakeRuntime

from swift.mfu.estimator import TransformerFlopsEstimator
from swift.mfu.session import MfuSession


class TestMfuExecutionPaths(unittest.TestCase):

    def test_hf_uses_compute_precision_and_ignores_eval_metadata(self):
        from types import SimpleNamespace

        from swift.mfu.hf import ModelWorkObserver, hf_mfu_precision

        trainer = SimpleNamespace(accelerator=SimpleNamespace(mixed_precision='bf16'))
        policy = SimpleNamespace(config=config(), dtype=torch.float32)
        self.assertEqual(hf_mfu_precision(trainer, policy), torch.bfloat16)
        session = MfuSession(TransformerFlopsEstimator(config()), FakeRuntime())
        observer = ModelWorkObserver(session)
        session.model_observer = observer
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'text_position_ids': torch.arange(4)[None]}
        observer.remember(batch)
        self.assertFalse(observer.inputs)
        with session.training_microbatch():
            observer.remember(batch)
            self.assertIn(id(batch['input_ids']), observer.inputs)
        self.assertFalse(observer.inputs)

    def test_sparse_pairs_keep_precision_at_small_topk(self):
        from swift.mfu.estimator import Workload, _sparse_pairs

        length, topk = 262143, 8
        work = Workload(length, length, 0, 0, sequence_lengths=torch.tensor([length], dtype=torch.float32))
        pairs, _ = _sparse_pairs(work, topk)
        self.assertEqual(pairs.item(), topk * (topk + 1) // 2 + (length - topk) * topk)

    def test_gate_only_delta_rule_matches_autograd_matrix_work(self):
        from torch.utils.flop_counter import FlopCounterMode

        from swift.mfu.estimator import gdn_recurrent_flops

        def matmul(a, b, **kwargs):
            batch, m, k = a
            return batch * m * b[-1] * (1 if k == 1 else 2 * k)

        tokens, key, value = 4, 2, 3
        for mode in ('full', 'gates', 'forward'):
            q, k, v = [torch.randn(tokens, 1, size, requires_grad=mode == 'full') for size in (key, key, value)]
            gates = torch.randn(tokens, 1, requires_grad=mode != 'forward')
            beta = torch.randn(tokens, 1, requires_grad=mode != 'forward')
            state = torch.zeros(1, key, value, requires_grad=mode != 'forward')
            with FlopCounterMode(display=False, custom_mapping={torch.ops.aten.bmm: matmul}) as counter:
                outputs = []
                for i in range(tokens):
                    state = state * gates[i].exp().unsqueeze(-1)
                    delta = (v[i] - torch.bmm(k[i].unsqueeze(1), state).squeeze(1)) * beta[i]
                    state = state + torch.bmm(k[i].unsqueeze(-1), delta.unsqueeze(1))
                    outputs.append(torch.bmm(q[i].unsqueeze(1), state))
                if mode != 'forward':
                    torch.stack(outputs).sum().backward()
            self.assertEqual(
                sum(counter.get_flop_counts()['Global'].values()), gdn_recurrent_flops(key, value, 1, tokens, mode))

    def test_frozen_gdn_convolution_has_same_plan_when_called_functionally(self):
        from peft import LoraConfig, get_peft_model
        from types import SimpleNamespace

        from swift.mfu.lora import LoraFlopsProbe

        class GatedAttention(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.in_proj_qkv = torch.nn.Linear(4, 4, bias=False)
                self.in_proj_b = torch.nn.Linear(4, 4, bias=False)
                self.conv1d = torch.nn.Conv1d(4, 4, 3, padding=1, groups=4, bias=False)

            def forward(self, x, functional=False):
                qkv = self.in_proj_qkv(x).transpose(1, 2)
                conv = (
                    torch.nn.functional.conv1d(qkv, self.conv1d.weight, padding=1, groups=4)
                    if functional else self.conv1d(qkv))
                return conv.transpose(1, 2) * self.in_proj_b(x)

        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.layers[0].linear_attn = GatedAttention()
        model = get_peft_model(model, LoraConfig(r=2, target_modules=['in_proj_b']))
        cfg = config()
        cfg.model_type = 'qwen3_5_text'
        for functional in (False, True):
            with self.subTest(functional=functional):
                probe = LoraFlopsProbe([model], cfg, SimpleNamespace(device='cpu'))
                model.base_model.model.layers[0].linear_attn(torch.randn(1, 5, 4), functional).sum().backward()
                plan = probe.finish()
                self.assertEqual(plan.gate_only_gdn, 1)
                self.assertEqual(plan.missing_input_gradient, 2 * 4 * 4 + 3 * 4)

    def test_compressor_lora_uses_full_forward_and_complete_block_backward(self):
        from peft import LoraConfig, get_peft_model
        from torch.utils.flop_counter import FlopCounterMode
        from types import SimpleNamespace

        from swift.mfu.lora import LoraFlopsProbe

        class Compressed(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.compressor = torch.nn.Module()
                self.compressor.kv_proj = torch.nn.Linear(3, 4, bias=False)

            def forward(self, x):
                return self.compressor.kv_proj(x)[:, :x.shape[1] // 2 * 2]

        cfg = config()
        cfg.model_type = 'deepseek_v4'
        cfg.compress_rates = {'compressed_sparse_attention': 2, 'heavily_compressed_attention': 4}
        cfg.layer_types = ['compressed_sparse_attention']
        for length in (4, 5, 7):
            for input_grad in (False, True):
                model = get_peft_model(Compressed(), LoraConfig(r=2, target_modules=['kv_proj']))
                probe = LoraFlopsProbe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))
                with FlopCounterMode(display=False) as count:
                    model(torch.randn(1, length, 3, requires_grad=input_grad)).sum().backward()
                plan = probe.finish()
                domain, = plan.compressed
                usable = length // 2 * 2
                # Useful backward removes zero-gradient tail rows, although
                # eager GEMMs still execute these rows physically.
                measured = sum(count.get_flop_counts()['Global'].values())
                physical_backward = domain.adapter_backward + 2 * 3 * 4 * input_grad
                expected = measured - physical_backward * (length - usable)
                actual = 2 * 3 * 4 * length + 2 * 3 * 4 * usable
                actual += domain.base_backward * usable
                actual += domain.adapter_forward * length + domain.adapter_backward * usable
                self.assertEqual(actual, expected)
        with self.assertRaisesRegex(ValueError, 'ordinary activation LoRA'):
            model = get_peft_model(Compressed(), LoraConfig(r=2, target_modules=['kv_proj'], use_dora=True))
            LoraFlopsProbe([model], cfg, SimpleNamespace(device='cpu', dtype=torch.float64))

    def test_interleaved_pipeline_chunks_do_not_multiply_logical_batches(self):
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        batch = {'input_ids': torch.ones(1, 5, dtype=torch.long), 'attention_mask': torch.ones(1, 5)}
        session.resume()
        with session.training_microbatch():
            for chunk in (0, 1, 0, 1):
                session.capture(batch, chunk=chunk)
        session.end_update()
        runtime.now = 1
        metrics = session.consume_metrics()
        self.assertEqual(metrics['perf/model_flops'],
                         2 * session.estimator.estimate(session.workload_capture(batch)).total)

    def test_mtp_concatenation_decoder_and_shared_head_match_autograd(self):
        from dataclasses import replace
        from torch.utils.flop_counter import FlopCounterMode

        from swift.mfu.estimator import MtpFlopsEstimator, Workload
        cfg = config()
        cfg.num_hidden_layers = 1
        primary = TransformerFlopsEstimator(cfg)
        aux = TransformerFlopsEstimator(cfg)
        aux.projection += 6 * 2 * cfg.hidden_size**2
        aux.head = 0
        work = Workload(3, 3, 0, 3)
        for detached in (False, True):
            layers = [
                torch.nn.Linear(i, o, bias=False)
                for i, o in ((16, 8), (8, 8), (8, 4), (8, 4), (8, 8), (8, 16), (8, 16), (16, 8), (8, 32))
            ]
            x = torch.randn(3, 8, requires_grad=True)
            with FlopCounterMode(display=False) as count:
                y = layers[0](torch.cat((x, x), -1))
                q, k, v = [layer(y) for layer in layers[1:4]]
                y = layers[4](q + torch.cat((k, v), -1))
                y = layers[7](layers[5](y) * layers[6](y))
                torch.nn.functional.linear(
                    y, layers[8].weight.detach() if detached else layers[8].weight).sum().backward()
            estimator = MtpFlopsEstimator(primary, [aux], detached)
            self.assertEqual(
                estimator.estimate(work).total - primary.estimate(work).total,
                sum(count.get_flop_counts()['Global'].values()))

    def test_mtp_head_detaches_base_but_preserves_actual_lora_gradients(self):
        from torch.nn.functional import linear
        from torch.utils.flop_counter import FlopCounterMode
        from types import SimpleNamespace

        from swift.mfu.estimator import FlopsBreakdown, LoraFlops, MtpFlopsEstimator, Workload

        cfg = config()
        width, vocab, rank = cfg.hidden_size, cfg.vocab_size, 2
        base = torch.randn(vocab, width, requires_grad=True)
        a = torch.randn(rank, width)
        b = torch.randn(vocab, rank, requires_grad=True)
        x = torch.randn(3, width, requires_grad=True)
        with FlopCounterMode(display=False) as counter:
            (linear(x, base.detach()) + linear(linear(x, a), b)).sum().backward()
        self.assertIsNone(base.grad)
        self.assertIsNotNone(b.grad)
        primary = TransformerFlopsEstimator(cfg)
        primary.lora = LoraFlops(
            head_weight_gradient=base.numel(),
            head_adapter=4 * a.numel() + 6 * b.numel(),
            head_adapter_forward=2 * (a.numel() + b.numel()))
        # Isolate the head from the auxiliary decoder, whose arithmetic is
        # checked separately against autograd.
        decoder = SimpleNamespace(sliding_window=None, estimate=lambda *a, **kw: FlopsBreakdown(0, 0, 0, 0))
        estimator = MtpFlopsEstimator(primary, [decoder], detach_head=True)
        work = Workload(3, 3, 0, 3)
        self.assertEqual(estimator.estimate(work).auxiliary, sum(counter.get_flop_counts()['Global'].values()))

    def test_mtp_execution_probe_follows_actual_mtp_calls(self):
        from peft import LoraConfig, get_peft_model

        from swift.mfu.estimator import MtpFlopsEstimator
        from swift.mfu.lora import LoraFlopsProbe
        try:
            from swift.mfu.megatron import MtpExecutionProbe
        except ImportError as exc:
            self.skipTest(f'Megatron-Core is unavailable: {exc}')

        class DecoderLayer(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Linear(8, 8, bias=False)

            def forward(self, x):
                return self.self_attn(x)

        class MtpBlock(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([DecoderLayer()])

            def forward(self, x):
                return self.layers[0](x)

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.mtp = MtpBlock()

        cfg = config()
        cfg.num_hidden_layers = 1
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'attention_mask': torch.ones(1, 4)}

        # Case 1: MTP configured but skipped (e.g. GKD/GRPO without labels) — LoRA probe must not fail,
        # FLOPs must exclude MTP, and an unexpected later MTP call invalidates the window.
        model = Model()
        mtp_view = get_peft_model(model.mtp, LoraConfig(r=2, target_modules=['self_attn']))
        runtime = FakeRuntime()
        primary = TransformerFlopsEstimator(cfg)
        aux = TransformerFlopsEstimator(cfg)
        aux.head = 0
        mtp_est = MtpFlopsEstimator(primary, [aux], active=False)
        session = MfuSession(mtp_est, runtime)
        mtp_probe = LoraFlopsProbe([mtp_view], cfg, runtime, require_adapter=False)
        exec_probe = MtpExecutionProbe(session, mtp_est, [model], [(aux, mtp_probe)])
        session.component_probes.append(exec_probe)
        session.resume()
        with session.training_microbatch():
            session.capture(batch)
        self.assertTrue(exec_probe.closed)
        self.assertTrue(mtp_probe.closed)
        self.assertFalse(mtp_est.active)
        self.assertIsNone(aux.lora)
        session.end_update()
        runtime.now = 1
        expected_primary = primary.estimate(session.workload_capture(batch)).total
        self.assertEqual(session.consume_metrics()['perf/model_flops'], expected_primary)
        session.resume()
        with session.training_microbatch():
            session.capture(batch)
            model.mtp(torch.randn(1, 4, 8, requires_grad=True))
        session.end_update()
        runtime.now = 2
        self.assertEqual(session.consume_metrics(), {})
        exec_probe.close()

        # Case 2: MTP actually executes — estimator activates on step 1, omits step 2 if MTP
        # is skipped, and resumes reporting when MTP executes again on step 3.
        model2 = Model()
        runtime2 = FakeRuntime()
        primary2 = TransformerFlopsEstimator(cfg)
        aux2 = TransformerFlopsEstimator(cfg)
        aux2.head = 0
        mtp_est2 = MtpFlopsEstimator(primary2, [aux2], active=False)
        session2 = MfuSession(mtp_est2, runtime2)
        exec_probe2 = MtpExecutionProbe(session2, mtp_est2, [model2], [])
        session2.component_probes.append(exec_probe2)
        session2.resume()
        with session2.training_microbatch():
            session2.capture(batch)
            model2.mtp(torch.randn(1, 4, 8, requires_grad=True))
        self.assertTrue(exec_probe2.closed)
        self.assertTrue(mtp_est2.active)
        session2.end_update()
        runtime2.now = 1
        expected_mtp = mtp_est2.estimate(session2.workload_capture(batch)).total
        self.assertEqual(session2.consume_metrics()['perf/model_flops'], expected_mtp)
        # Step 2: MTP skipped after previously executing -> omit window instead of overcounting.
        session2.resume()
        with session2.training_microbatch():
            session2.capture(batch)
        session2.end_update()
        runtime2.now = 2
        self.assertEqual(session2.consume_metrics(), {})
        # Step 3: Mixed within one logging window (1 MTP call for 2 model calls) -> omit window.
        session2.resume()
        with session2.training_microbatch():
            session2.capture(batch)
            model2.mtp(torch.randn(1, 4, 8, requires_grad=True))
        with session2.training_microbatch():
            session2.capture(batch)
        session2.end_update()
        runtime2.now = 3
        self.assertEqual(session2.consume_metrics(), {})
        # Step 4: MTP executes consistently again -> normal reporting resumes.
        session2.resume()
        with session2.training_microbatch():
            session2.capture(batch)
            model2.mtp(torch.randn(1, 4, 8, requires_grad=True))
        session2.end_update()
        runtime2.now = 4
        self.assertEqual(session2.consume_metrics()['perf/model_flops'], expected_mtp)
        exec_probe2.close()

    def test_mtp_multimodal_discovers_language_model_mtp(self):
        from swift.mfu.estimator import MtpFlopsEstimator
        try:
            from swift.mfu.megatron import MtpExecutionProbe, _mtp_module
        except ImportError as exc:
            self.skipTest(f'Megatron-Core is unavailable: {exc}')

        class MultimodalMtpModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.language_model = torch.nn.Module()
                self.language_model.decoder = torch.nn.Module()
                self.language_model.decoder.layers = torch.nn.ModuleList()
                self.language_model.mtp = torch.nn.Module()
                self.language_model.mtp.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8, bias=False)])
                self.language_model.mtp.forward = lambda x: self.language_model.mtp.layers[0](x)
                self.visual = torch.nn.Linear(8, 8, bias=False)

        model = MultimodalMtpModel()
        self.assertIs(_mtp_module(model), model.language_model.mtp)
        cfg = config()
        cfg.num_hidden_layers = 1
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'attention_mask': torch.ones(1, 4)}
        runtime = FakeRuntime()
        primary = TransformerFlopsEstimator(cfg)
        aux = TransformerFlopsEstimator(cfg)
        aux.head = 0
        mtp_est = MtpFlopsEstimator(primary, [aux], active=False)
        session = MfuSession(mtp_est, runtime)
        exec_probe = MtpExecutionProbe(session, mtp_est, [model], [])
        session.component_probes.append(exec_probe)
        session.resume()
        with session.training_microbatch():
            session.capture(batch)
            model.language_model.mtp(torch.randn(1, 4, 8, requires_grad=True))
        session.end_update()
        runtime.now = 1
        self.assertTrue(mtp_est.active)
        self.assertEqual(session.consume_metrics()['perf/model_flops'],
                         mtp_est.estimate(session.workload_capture(batch)).total)
        exec_probe.close()

    def test_megatron_observer_tracks_later_pp_stage_lora(self):
        from contextlib import contextmanager
        from types import SimpleNamespace

        from swift.mfu.estimator import LoraFlops
        try:
            from swift.mfu.megatron import MegatronModelWorkObserver
        except ImportError as exc:
            self.skipTest(f'Megatron-Core is unavailable: {exc}')

        class Stage0Model(torch.nn.Module):

            def forward(self, input_ids, **kwargs):
                return input_ids.float()

        class DummyPeftWrapper:

            def __init__(self):
                self.disabled = False

            @contextmanager
            def disable_adapter(self):
                self.disabled = True
                try:
                    yield
                finally:
                    self.disabled = False

        cfg = config()
        cfg.num_hidden_layers = 1
        runtime = FakeRuntime()
        estimator = TransformerFlopsEstimator(cfg)
        estimator.lora = LoraFlops(head_adapter=1000., head_adapter_forward=400.)
        session = MfuSession(estimator, runtime)
        model = Stage0Model()
        ref_model = Stage0Model()
        peft_wrapper = DummyPeftWrapper()
        trainer = SimpleNamespace(
            args=SimpleNamespace(mcore_ref_adapter=None, ref_adapters=None),
            unwrapped_models=[model],
            ref_models=[ref_model],
            peft_models=[peft_wrapper])
        observer = MegatronModelWorkObserver(session, trainer)
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'attention_mask': torch.ones(1, 4)}
        work = session.workload_capture(batch)
        session.resume()
        with session.training_microbatch():
            # 1. No-grad policy call (e.g. KTO KL forward) with LoRA only on later PP stage -> adapters=True.
            observer.bind(batch, observer.prepare(batch, 0))
            with torch.no_grad():
                model(**batch)
            # 2. Reference call inside disable_adapter() -> adapters=False.
            with peft_wrapper.disable_adapter():
                with torch.no_grad():
                    model(**batch)
            # 3. Separate ref_model call -> adapters=False.
            with torch.no_grad():
                ref_model(**batch)
        session.end_update()
        runtime.now = 1
        expected = (
            estimator.estimate(work, forward_only=True, adapters=True).total
            + 2 * estimator.estimate(work, forward_only=True, adapters=False).total)
        self.assertEqual(session.consume_metrics()['perf/model_flops'], expected)
        session.model_observer = observer
        session.close()
        self.assertNotIn('disable_adapter', peft_wrapper.__dict__)
        self.assertEqual(len(model._forward_pre_hooks), 0)
        self.assertEqual(len(ref_model._forward_pre_hooks), 0)
        # Reusing the same model for a second session must not stack wrappers or hooks.
        session2 = MfuSession(estimator, FakeRuntime())
        observer2 = MegatronModelWorkObserver(session2, trainer)
        session2.model_observer = observer2
        self.assertEqual(len(model._forward_pre_hooks), 1)
        session2.close()
        self.assertNotIn('disable_adapter', peft_wrapper.__dict__)
        self.assertEqual(len(model._forward_pre_hooks), 0)

    def test_mtp_ref_only_first_batch_omits_window_without_crashing_lora_probe(self):
        from peft import LoraConfig, get_peft_model

        from swift.mfu.estimator import MtpFlopsEstimator
        from swift.mfu.lora import LoraFlopsProbe
        try:
            from swift.mfu.megatron import MtpExecutionProbe
        except ImportError as exc:
            self.skipTest(f'Megatron-Core is unavailable: {exc}')

        class MtpModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Linear(8, 8, bias=False)
                self.mtp = torch.nn.Module()
                self.mtp.layers = torch.nn.ModuleList([layer])
                self.mtp.forward = lambda x: self.mtp.layers[0].self_attn(x)

        cfg = config()
        cfg.num_hidden_layers = 1
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'attention_mask': torch.ones(1, 4)}
        for mode in ('separate_ref', 'policy_no_grad'):
            policy = MtpModel()
            ref = MtpModel()
            mtp_view = get_peft_model(policy.mtp, LoraConfig(r=2, target_modules=['self_attn']))
            runtime = FakeRuntime()
            primary = TransformerFlopsEstimator(cfg)
            aux = TransformerFlopsEstimator(cfg)
            aux.head = 0
            mtp_est = MtpFlopsEstimator(primary, [aux], active=False)
            session = MfuSession(mtp_est, runtime)
            mtp_probe = LoraFlopsProbe([mtp_view], cfg, runtime, require_adapter=False)
            exec_probe = MtpExecutionProbe(session, mtp_est, [policy], [(aux, mtp_probe)], ref_models=[ref])
            session.component_probes.append(exec_probe)
            session.resume()
            with session.training_microbatch():
                session.capture(batch)
                if mode == 'separate_ref':
                    with torch.no_grad():
                        ref.mtp(torch.randn(1, 4, 8))
                else:
                    with torch.no_grad():
                        policy.mtp(torch.randn(1, 4, 8))
            self.assertTrue(exec_probe.closed)
            self.assertTrue(mtp_probe.closed)
            self.assertFalse(mtp_est.active)
            self.assertIsNone(aux.lora)
            session.end_update()
            runtime.now = 1
            self.assertEqual(session.consume_metrics(), {})
            session.close()

    def test_repeated_train_sessions_and_exception_safe_cleanup(self):
        from peft import LoraConfig, get_peft_model
        from types import SimpleNamespace
        from unittest.mock import patch

        from swift.mfu.hf import ModelWorkObserver
        from swift.mfu.session import build_mfu_session
        from swift.trainers.mixin import SwiftMixin

        # 1. Repeated _mfu_session() on the same trainer creates a fresh active session each run.
        class ToyModel(torch.nn.Module):

            def forward(self, input_ids, **kwargs):
                return input_ids.float()

        policy = ToyModel()
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'attention_mask': torch.ones(1, 4)}

        def make_session(trainer):
            rt = FakeRuntime()
            sess = MfuSession(TransformerFlopsEstimator(config()), rt)
            obs = ModelWorkObserver(sess)
            obs.watch(policy, sess.estimator)
            sess.model_observer = obs
            return sess

        trainer = SimpleNamespace(args=SimpleNamespace(callbacks=['perf_log_model']), _mfu=None)
        with patch('swift.mfu.hf.create_hf_mfu_session', side_effect=make_session):
            for _ in range(2):
                with SwiftMixin._mfu_session(trainer):
                    self.assertIsNotNone(trainer._mfu)
                    self.assertEqual(len(policy._forward_pre_hooks), 1)
                    trainer._mfu.resume()
                    with trainer._mfu.training_microbatch():
                        policy(**batch)
                    trainer._mfu.end_update()
                    trainer._mfu.runtime.now = 1
                    metrics = trainer._mfu.consume_metrics()
                    self.assertGreater(metrics['perf/model_flops'], 0)
                self.assertIsNone(trainer._mfu)
                self.assertEqual(len(policy._forward_pre_hooks), 0)

        # 2. build_mfu_session rolls back LoRA hooks when later vision validation fails.
        class BadComposite(torch.nn.Module):

            def __init__(self):
                super().__init__()
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Linear(8, 8, bias=False)
                self.language_model = torch.nn.Module()
                self.language_model.layers = torch.nn.ModuleList([layer])
                self.visual = torch.nn.Linear(8, 8, bias=False)  # Missing blocks/patch_embed.

        bad_model = get_peft_model(BadComposite(), LoraConfig(r=2, target_modules=['self_attn']))
        bad_cfg = SimpleNamespace(model_type='qwen3_5', text_config=config())
        bad_args = SimpleNamespace(tuner_type='lora', rlhf_type=None)
        bad_template = SimpleNamespace(
            task_type='causal_lm', padding_free=False, model_info=SimpleNamespace(is_multimodal=True))
        with self.assertRaisesRegex(ValueError, 'vision encoder'):
            build_mfu_session(bad_args, bad_cfg, bad_model, bad_template, FakeRuntime())
        self.assertEqual(sum(len(m._forward_hooks) for m in bad_model.modules()), 0)

        # 3. close() does not depend on device sync and still closes later probes/observers on error.
        class FailingSyncRuntime(FakeRuntime):

            def synchronize(self):
                raise RuntimeError('device error')

        class BrokenProbe:

            def close(self):
                raise RuntimeError('probe error')

        class GoodObserver:

            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        failing_session = MfuSession(TransformerFlopsEstimator(config()), FailingSyncRuntime())
        failing_session.active_since = 1.0
        failing_session.component_probes.append(BrokenProbe())
        good_observer = GoodObserver()
        failing_session.model_observer = good_observer
        with self.assertRaisesRegex(RuntimeError, 'probe error'):
            failing_session.close()
        self.assertIsNone(failing_session.active_since)
        self.assertTrue(good_observer.closed)

        # 4. Megatron finalize_training closes _mfu even when on_train_end raises.
        try:
            from swift.megatron.trainers.trainer import MegatronTrainer
        except ImportError:
            return

        class FakeSession:

            def __init__(self):
                self.closed = False

            def close(self, *, training_error=None):
                self.closed = True
                raise ValueError('session failed to close')

        fake_session = FakeSession()
        mg_trainer = object.__new__(MegatronTrainer)
        mg_trainer._mfu = fake_session
        mg_trainer._pre_hook_enabled = False
        mg_trainer.args = SimpleNamespace(async_save=False)
        with patch.object(mg_trainer, 'call_event', side_effect=RuntimeError('callback failed')), \
                patch('swift.megatron.trainers.base.maybe_finalize_async_save') as finish_save:
            with self.assertRaisesRegex(RuntimeError, 'callback failed'):
                mg_trainer.finalize_training()
            finish_save.assert_called_once_with(mg_trainer.args, blocking=True, terminate=True)
        self.assertTrue(fake_session.closed)
        self.assertIsNone(mg_trainer._mfu)

    def test_megatron_rollout_cached_step_does_not_exclude_or_sync(self):
        from types import SimpleNamespace

        try:
            from swift.megatron.trainers.rollout_mixin import MegatronRolloutMixin
        except ImportError as exc:
            self.skipTest(f'Megatron-Core is unavailable: {exc}')

        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        session.resume()
        self.assertEqual(runtime.syncs, 1)

        class DummyRollout(MegatronRolloutMixin):

            def __init__(self):
                self._mfu = session
                self.unwrapped_models = [SimpleNamespace(training=True)]
                self._step = 0
                self.steps_per_generation = 2
                self._buffered_inputs = None

            def _build_rollout_buffer(self, data_iterator):
                runtime.now += 50
                return [[{'step': 0}], [{'step': 1}]]

        trainer = DummyRollout()
        # Step 0 triggers rollout generation -> pauses and resumes (2 syncs), excludes 50s.
        trainer._replace_data_iterator(iter([]))
        self.assertEqual(runtime.syncs, 3)
        self.assertEqual(session.seconds, 0)
        # Step 1 reuses buffered rollout -> must NOT pause/resume or sync.
        runtime.now += 5
        trainer._replace_data_iterator(iter([]))
        self.assertEqual(runtime.syncs, 3)
        session.pause()
        self.assertEqual(session.seconds, 5)

    def test_ppo_times_contiguous_optimization_without_syncing_each_batch(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        from swift.mfu.hf import ppo_optimization_scope

        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        batch = {'input_ids': torch.ones(1, 5, dtype=torch.long), 'attention_mask': torch.ones(1, 5)}
        args = SimpleNamespace(
            local_mini_batch_size=2, per_device_train_batch_size=1, num_ppo_epochs=2, num_mini_batches=1)
        trainer = SimpleNamespace(_mfu=session, accelerator=SimpleNamespace(accumulate=nullcontext), args=args)
        with ppo_optimization_scope(trainer):
            for _ in range(2):
                runtime.now += 100
                for _ in range(4):
                    with trainer.accelerator.accumulate():
                        session.capture(batch)
                        runtime.now += 1
                session.end_update()
                runtime.now += 50
                self.assertEqual(session.consume_metrics()['perf/train_seconds'], 4)
        self.assertEqual(runtime.syncs, 4)

    def test_model_observer_counts_actual_policy_and_reference_calls(self):
        from swift.mfu.hf import ModelWorkObserver
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        model = torch.nn.Module()
        model.forward = lambda inputs_embeds, **kwargs: inputs_embeds.sum()

        def encode(module, args, kwargs):
            kwargs = dict(kwargs)
            kwargs['inputs_embeds'] = kwargs.pop('input_ids').float().unsqueeze(-1)
            return args, kwargs

        existing = model.register_forward_pre_hook(encode, with_kwargs=True)
        observer = ModelWorkObserver(session)
        observer.watch(model, session.estimator)
        batch = {'input_ids': torch.ones(1, 5, dtype=torch.long), 'attention_mask': torch.ones(1, 5)}
        model(**batch)  # Evaluation/precomputation outside the training scope.
        session.resume()
        with session.training_microbatch():
            with torch.no_grad():
                model(**batch)
            model(**batch)
        session.end_update()
        runtime.now = 1
        self.assertEqual(session.consume_metrics()['perf/model_flops'],
                         4 / 3 * session.estimator.estimate(session.workload_capture(batch)).total)
        observer.close()
        self.assertEqual(len(model._forward_pre_hooks), 1)
        existing.remove()

    def test_rlhf_observer_preserves_packed_text_positions_before_mrope(self):
        from swift.mfu.estimator import Workload
        from swift.mfu.hf import ModelWorkObserver
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime, padding_free=True)
        model = torch.nn.Module()
        model.forward = lambda **kwargs: None
        observer = ModelWorkObserver(session)
        observer.watch(model, session.estimator)
        batch = {
            'input_ids': torch.ones(1, 5, dtype=torch.long),
            'text_position_ids': torch.tensor([[0, 1, 0, 1, 2]]),
            'position_ids': torch.zeros(3, 1, 5, dtype=torch.long)
        }
        session.resume()
        with session.training_microbatch():
            observer.remember(batch)
            batch.pop('text_position_ids')
            model(**batch)
        session.end_update()
        runtime.now = 1
        expected = session.estimator.estimate(Workload(5, 5, 9, 5)).total
        self.assertEqual(session.consume_metrics()['perf/model_flops'], expected)
        observer.close()

    def test_changed_input_gradients_omit_window_instead_of_reusing_wrong_plan(self):
        from peft import LoraConfig, get_peft_model

        from swift.mfu.lora import LoraFlopsProbe

        class Attention(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(8, 8, bias=False)

            def forward(self, x):
                return self.q_proj(x)

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                layer = torch.nn.Module()
                layer.self_attn = Attention()
                self.layers = torch.nn.ModuleList([layer])

            def forward(self, x):
                return self.layers[0].self_attn(x)

        cfg = config()
        cfg.num_hidden_layers = 1
        model = get_peft_model(Model(), LoraConfig(r=2, target_modules=['q_proj']))
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(cfg), runtime)
        session.lora_probe = LoraFlopsProbe([model], cfg, runtime)
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'attention_mask': torch.ones(1, 4)}
        for gradients in (True, False, True):
            session.resume()
            with session.training_microbatch():
                session.capture(batch)
                model(torch.randn(1, 4, 8, requires_grad=gradients)).sum().backward()
            session.end_update()
            runtime.now += 1
            metrics = session.consume_metrics()
            self.assertEqual(bool(metrics), gradients)

        model = get_peft_model(Model(), LoraConfig(r=2, target_modules=['q_proj']))
        session = MfuSession(TransformerFlopsEstimator(cfg), FakeRuntime())
        session.lora_probe = LoraFlopsProbe([model], cfg, session.runtime)
        with self.assertRaisesRegex(ValueError, 'matching LoRA input-gradient paths'):
            with session.training_microbatch():
                for gradients in (True, False):
                    session.capture(batch)
                    model(torch.randn(1, 4, 8, requires_grad=gradients)).sum().backward()
        self.assertFalse(session.lora_probe.handles)

    def test_reference_forward_is_counted_without_a_backward(self):
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        batch = {'input_ids': torch.ones(2, 5, dtype=torch.long), 'attention_mask': torch.ones(2, 5)}
        session.resume()
        with session.training_microbatch():
            session.capture(batch)
            session.capture(batch, forward_only=True, adapters=False)
        session.end_update()
        runtime.now = 1
        metrics = session.consume_metrics()
        self.assertEqual(metrics['perf/model_flops'],
                         session.estimator.estimate(session.workload_capture(batch)).total * 4 / 3)

    def test_rollout_scope_excludes_work_and_elapsed_time(self):
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        batch = {'input_ids': torch.ones(1, 5, dtype=torch.long), 'attention_mask': torch.ones(1, 5)}
        session.resume()
        with session.training_microbatch():
            with session.exclude():
                session.capture(batch)
                runtime.now = 50
            session.capture(batch)
        session.end_update()
        runtime.now = 51
        metrics = session.consume_metrics()
        self.assertEqual(metrics['perf/train_seconds'], 1)

    def test_hf_precision_ppo_remainder_and_tail_pause(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        from swift.callbacks.perf_log_model import ModelPerfMetricsLogCallback
        from swift.mfu.hf import hf_mfu_precision, ppo_optimization_scope

        policy = SimpleNamespace(config=SimpleNamespace(model_type='qwen3'), dtype=torch.float32)
        trainer_amp = SimpleNamespace(
            accelerator=SimpleNamespace(mixed_precision='no'), args=SimpleNamespace(bf16=True, fp16=False))
        self.assertEqual(hf_mfu_precision(trainer_amp, policy), torch.bfloat16)
        trainer_fp8 = SimpleNamespace(
            accelerator=SimpleNamespace(mixed_precision='fp8'), args=SimpleNamespace(bf16=False, fp16=False))
        self.assertIsNone(hf_mfu_precision(trainer_fp8, policy))

        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        batch = {'input_ids': torch.ones(1, 5, dtype=torch.long), 'attention_mask': torch.ones(1, 5)}
        # local_batch_size=5 with local_mini_batch_size=2 runs 3 mini-batches (6 microbatches), not 2 (4).
        args = SimpleNamespace(
            local_batch_size=5,
            local_mini_batch_size=2,
            per_device_train_batch_size=1,
            num_ppo_epochs=1,
            num_mini_batches=2)
        ppo_trainer = SimpleNamespace(_mfu=session, accelerator=SimpleNamespace(accumulate=nullcontext), args=args)
        with ppo_optimization_scope(ppo_trainer):
            for _ in range(6):
                with ppo_trainer.accelerator.accumulate():
                    session.capture(batch)
                    runtime.now += 1
            self.assertIsNone(session.active_since)
            runtime.now += 50
            session.end_update()
            self.assertEqual(session.consume_metrics()['perf/train_seconds'], 6)

        callback = ModelPerfMetricsLogCallback(SimpleNamespace(), SimpleNamespace(_mfu=session))
        session.resume()
        runtime.now += 3
        callback.on_train_end(None, None, None)
        self.assertIsNone(session.active_since)
        self.assertEqual(session.seconds, 3)

    def test_mtp_rejects_hyper_connection_and_compressed_attention_models(self):
        from types import SimpleNamespace

        try:
            from swift.mfu.megatron import install_mtp
        except ImportError as exc:
            self.skipTest(f'Megatron-Core is unavailable: {exc}')

        for model_type in ('deepseek_v4', 'qwen4_exp_text'):
            trainer = SimpleNamespace(
                template=SimpleNamespace(config=SimpleNamespace(model_type=model_type)),
                config=SimpleNamespace(mtp_num_layers=1))
            with self.assertRaisesRegex(ValueError, 'dedicated MTP plan'):
                install_mtp(SimpleNamespace(), trainer, {})

    def test_ppo_error_restores_accumulation_without_synchronizing(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch

        from swift.mfu.hf import ppo_optimization_scope

        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        args = SimpleNamespace(
            local_mini_batch_size=1, per_device_train_batch_size=1, num_mini_batches=1, num_ppo_epochs=1)
        trainer = SimpleNamespace(_mfu=session, accelerator=SimpleNamespace(accumulate=nullcontext), args=args)
        session.resume()
        with patch.object(runtime, 'synchronize', side_effect=RuntimeError('pausing failed')) as sync:
            with self.assertRaisesRegex(ValueError, 'optimization failed'):
                with ppo_optimization_scope(trainer):
                    raise ValueError('optimization failed')
        sync.assert_not_called()
        self.assertIs(trainer.accelerator.accumulate, nullcontext)

    def test_model_observer_keeps_remembered_tensor_reference_until_reset(self):
        import weakref

        from swift.mfu.hf import ModelWorkObserver

        session = MfuSession(TransformerFlopsEstimator(config()), FakeRuntime())
        observer = ModelWorkObserver(session)
        session.model_observer = observer
        with session.training_microbatch():
            ids = torch.ones(1, 4, dtype=torch.long)
            ref = weakref.ref(ids)
            observer.remember({'input_ids': ids, 'text_position_ids': torch.arange(4).unsqueeze(0)})
            del ids
            self.assertIsNotNone(ref())
        self.assertEqual(observer.inputs, {})

    def test_megatron_observer_keeps_bound_tensor_and_mtp_hybrid_config_sets_layer_types(self):
        import weakref
        from types import SimpleNamespace

        try:
            from swift.mfu.megatron import MegatronModelWorkObserver, _mtp_config
        except ImportError as exc:
            self.skipTest(f'Megatron-Core is unavailable: {exc}')

        # 1. MegatronModelWorkObserver.bind() retains strong reference to input_ids until reset().
        class DummyModel(torch.nn.Module):

            def forward(self, input_ids, **kwargs):
                return input_ids.float()

        session = MfuSession(TransformerFlopsEstimator(config()), FakeRuntime())
        model = DummyModel()
        trainer = SimpleNamespace(
            args=SimpleNamespace(mcore_ref_adapter=None, ref_adapters=None),
            unwrapped_models=[model],
            ref_models=[],
            peft_models=[])
        observer = MegatronModelWorkObserver(session, trainer)
        session.model_observer = observer
        with session.training_microbatch():
            ids = torch.ones(1, 4, dtype=torch.long)
            ref = weakref.ref(ids)
            batch = {'input_ids': ids, 'attention_mask': torch.ones(1, 4)}
            observer.bind(batch, observer.prepare(batch, 0))
            del ids, batch
            self.assertIsNotNone(ref())
        self.assertEqual(observer.prepared, {})
        observer.close()

        # 2. _mtp_config sets explicit layer_types on HYBRID_TYPES even when config.layer_types is None.
        hybrid_cfg = SimpleNamespace(
            model_type='qwen3_5_text',
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=32,
            full_attention_interval=4,
            layer_types=None,
            linear_key_head_dim=2,
            linear_value_head_dim=4,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_conv_kernel_dim=2)
        mtp_cfg = _mtp_config(hybrid_cfg, dict(moe=False, linear=False))
        self.assertEqual(mtp_cfg.layer_types, ['full_attention'])
        est = TransformerFlopsEstimator(mtp_cfg)
        self.assertEqual(est.recurrence, 0)
        self.assertGreater(est.attention, 0)


if __name__ == '__main__':
    unittest.main()
