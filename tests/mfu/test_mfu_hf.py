# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

try:
    from .test_mfu_session import FakeRuntime
except ImportError:
    from test_mfu_session import FakeRuntime

from swift.callbacks.perf_log_model import ModelPerfMetricsLogCallback
from swift.mfu.estimator import TransformerFlopsEstimator
from swift.mfu.hf import create_hf_mfu_session, hf_mfu_precision
from swift.mfu.session import MfuSession, build_mfu_session, validate_mfu_request


def _config(**kwargs):
    values = dict(
        model_type='qwen3',
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32)
    values.update(kwargs)
    return SimpleNamespace(**values)


class TestMfuHfAdapter(unittest.TestCase):

    def test_hf_precision_selection(self):
        policy = SimpleNamespace(config=_config(), dtype=torch.float32)
        trainer_bf16 = SimpleNamespace(
            accelerator=SimpleNamespace(mixed_precision='bf16'), args=SimpleNamespace(bf16=False, fp16=False))
        self.assertEqual(hf_mfu_precision(trainer_bf16, policy), torch.bfloat16)
        trainer_amp = SimpleNamespace(
            accelerator=SimpleNamespace(mixed_precision='no'), args=SimpleNamespace(bf16=True, fp16=False))
        self.assertEqual(hf_mfu_precision(trainer_amp, policy), torch.bfloat16)
        trainer_fp16 = SimpleNamespace(
            accelerator=SimpleNamespace(mixed_precision='no'), args=SimpleNamespace(bf16=False, fp16=True))
        self.assertEqual(hf_mfu_precision(trainer_fp16, policy), torch.float16)
        trainer_fp8 = SimpleNamespace(
            accelerator=SimpleNamespace(mixed_precision='fp8'), args=SimpleNamespace(bf16=False, fp16=False))
        self.assertIsNone(hf_mfu_precision(trainer_fp8, policy))
        trainer_fp32 = SimpleNamespace(
            accelerator=SimpleNamespace(mixed_precision='no'), args=SimpleNamespace(bf16=False, fp16=False))
        self.assertEqual(hf_mfu_precision(trainer_fp32, policy), torch.float32)

    def test_callback_step_and_train_end(self):
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(_config()), runtime)
        callback = ModelPerfMetricsLogCallback(SimpleNamespace(), SimpleNamespace(_mfu=session))
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'attention_mask': torch.ones(1, 4)}
        session.resume()
        with session.training_microbatch():
            session.capture(batch)
        callback.on_step_end(None, None, None)
        self.assertEqual(session.window_updates, 1)
        runtime.now = 3.0
        callback.on_train_end(None, None, None)
        self.assertIsNone(session.active_since)
        self.assertEqual(session.seconds, 3.0)

    def test_validate_mfu_request_mutual_exclusion(self):
        self.assertFalse(validate_mfu_request(SimpleNamespace(callbacks=['perf_log'])))
        self.assertTrue(validate_mfu_request(SimpleNamespace(callbacks=['perf_log_model'])))
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            validate_mfu_request(SimpleNamespace(callbacks=['perf_log', 'perf_log_model']))

    def test_build_mfu_session_fail_closed_boundaries(self):
        cfg = _config()
        model = torch.nn.Linear(2, 2)
        runtime = FakeRuntime()
        template = SimpleNamespace(
            task_type='causal_lm', padding_free=False, model_info=SimpleNamespace(is_multimodal=False))

        # LoRA / non-full tuner rejected
        with self.assertRaisesRegex(ValueError, 'full, unfrozen training'):
            build_mfu_session(SimpleNamespace(tuner_type='lora'), cfg, model, template, runtime)

        # Frozen parameter rejected
        frozen = torch.nn.Linear(2, 2).requires_grad_(False)
        with self.assertRaisesRegex(ValueError, 'full, unfrozen training'):
            build_mfu_session(SimpleNamespace(tuner_type='full'), cfg, frozen, template, runtime)

        # RLHF / non-causal_lm rejected
        with self.assertRaisesRegex(ValueError, 'causal_lm SFT'):
            build_mfu_session(SimpleNamespace(tuner_type='full', rlhf_type='dpo'), cfg, model, template, runtime)
        seq_cls = SimpleNamespace(
            task_type='seq_cls', padding_free=False, model_info=SimpleNamespace(is_multimodal=False))
        with self.assertRaisesRegex(ValueError, 'causal_lm SFT'):
            build_mfu_session(SimpleNamespace(tuner_type='full'), cfg, model, seq_cls, runtime)

        # Quantized / low-precision / fused kernel / multimodal rejected
        with self.assertRaisesRegex(ValueError, 'Quantized'):
            build_mfu_session(
                SimpleNamespace(tuner_type='full'), _config(quantization_config={'load_in_4bit': True}), model,
                template, runtime)
        with self.assertRaisesRegex(ValueError, 'Low-precision'):
            build_mfu_session(SimpleNamespace(tuner_type='full', fp8=True), cfg, model, template, runtime)
        with self.assertRaisesRegex(ValueError, 'Fused'):
            build_mfu_session(SimpleNamespace(tuner_type='full', use_liger_kernel=True), cfg, model, template, runtime)
        with self.assertRaisesRegex(ValueError, 'Fused'):
            build_mfu_session(
                SimpleNamespace(tuner_type='full', tuner_backend='unsloth'), cfg, model, template, runtime)
        mm_template = SimpleNamespace(
            task_type='causal_lm', padding_free=False, model_info=SimpleNamespace(is_multimodal=True))
        with self.assertRaisesRegex(ValueError, 'Multimodal'):
            build_mfu_session(SimpleNamespace(tuner_type='full'), cfg, model, mm_template, runtime)

    def test_create_hf_mfu_session_rejects_unsupported_trainers_and_layouts(self):
        from swift.template import Template
        from swift.trainers.seq2seq_trainer import Seq2SeqTrainer

        # Non-Seq2SeqTrainer rejected
        with self.assertRaisesRegex(ValueError, 'dedicated perf_log_model execution adapter'):
            create_hf_mfu_session(SimpleNamespace())

        # DataParallel (n_gpu > 1) rejected
        trainer = object.__new__(Seq2SeqTrainer)
        trainer.args = SimpleNamespace(n_gpu=2)
        with self.assertRaisesRegex(ValueError, 'one process per device'):
            create_hf_mfu_session(trainer)

        # Multi-device hf_device_map rejected
        model = torch.nn.Linear(2, 2)
        model.hf_device_map = {'a': 0, 'b': 1}
        trainer.args = SimpleNamespace(n_gpu=1)
        trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
        trainer.model = model
        with self.assertRaisesRegex(ValueError, 'device_map'):
            create_hf_mfu_session(trainer)

        # Custom compute_sft_loss rejected
        model.hf_device_map = {'a': 0}

        class CustomTemplate(Template):

            def compute_sft_loss(self, *args, **kwargs):
                return super().compute_sft_loss(*args, **kwargs)

        trainer.template = object.__new__(CustomTemplate)
        with self.assertRaisesRegex(ValueError, 'compute_sft_loss'):
            create_hf_mfu_session(trainer)

    def test_swift_mixin_mfu_session_lifecycle_and_rollback(self):
        from swift.trainers.mixin import SwiftMixin

        closed = []

        class FakeSession:

            def close(self, *, training_error=None):
                closed.append(training_error)

        class BaseTrainer:

            def train(self, *args, **kwargs):
                return 'ok'

        class DummyTrainer(SwiftMixin, BaseTrainer):
            pass

        removed = []
        trainer = object.__new__(DummyTrainer)
        trainer._mfu = None
        trainer.args = SimpleNamespace(callbacks=['perf_log_model'], gradient_checkpointing=True, output_dir='/tmp')
        trainer.model_meta = SimpleNamespace(is_multimodal=False)
        trainer.model = torch.nn.Linear(2, 2)
        trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
        trainer.template = SimpleNamespace(
            get_base_model=lambda m: m, remove_post_encode_hook=lambda: removed.append(True))
        trainer.hub = SimpleNamespace(patch_hub=nullcontext)
        trainer._save_initial_model = lambda output_dir: None
        trainer._prepare_gradient_checkpointing = lambda model: setattr(trainer.args, 'gradient_checkpointing', False)
        trainer._fix_grad_norm_nan = nullcontext
        trainer._patch_skip_first_batches = nullcontext
        trainer._patch_deepspeed_load_checkpoint = nullcontext

        # Repeated train() runs open/close cleanly and restore gradient_checkpointing
        with patch('swift.mfu.hf.create_hf_mfu_session', side_effect=[FakeSession(), FakeSession()]):
            self.assertEqual(trainer.train(), 'ok')
            self.assertIsNone(trainer._mfu)
            self.assertTrue(trainer.args.gradient_checkpointing)
            self.assertEqual(trainer.train(), 'ok')
            self.assertIsNone(trainer._mfu)
        self.assertEqual(len(closed), 2)
        self.assertEqual(len(removed), 2)

        # Init failure still removes hooks and restores gradient_checkpointing
        with patch('swift.mfu.hf.create_hf_mfu_session', side_effect=ValueError('init failed')):
            with self.assertRaisesRegex(ValueError, 'init failed'):
                trainer.train()
        self.assertIsNone(trainer._mfu)
        self.assertTrue(trainer.args.gradient_checkpointing)
        self.assertEqual(len(removed), 3)


if __name__ == '__main__':
    unittest.main()
