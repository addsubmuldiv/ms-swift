# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import unittest

try:
    from .test_mfu_lora import config
    from .test_mfu_session import FakeRuntime
except ImportError:
    from test_mfu_lora import config
    from test_mfu_session import FakeRuntime

from torch.utils.flop_counter import FlopCounterMode

from swift.mfu.estimator import TransformerFlopsEstimator
from swift.mfu.session import MfuSession


class TestVisionMfu(unittest.TestCase):

    def test_text_only_placeholder_keeps_metadata_and_excludes_vision_work(self):
        from types import SimpleNamespace

        from swift.mfu.vision import install_vision
        from swift.template.base import Template

        class Vision(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.patch_embed = torch.nn.Linear(4, 4, bias=False)
                self.blocks = torch.nn.ModuleList()
                self.config = SimpleNamespace(hidden_size=4)
                self.dtype = torch.float32

            def forward(self, pixels, grid_thw):
                return self.patch_embed(pixels)

        class Qwen(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.visual = Vision()
                self.processor = SimpleNamespace(image_processor=lambda **kwargs: media)

            def forward(self, input_ids, attention_mask, **inputs):
                hidden = torch.zeros(1, input_ids.shape[1], 4, requires_grad=True)
                return Template._get_inputs_embeds_hf(hidden, dict(input_ids=input_ids, **inputs), self.visual,
                                                      self.processor, cfg)

        cfg = SimpleNamespace(model_type='qwen3_5', image_token_id=1, video_token_id=2)
        media = {'pixel_values': torch.ones(4, 4), 'image_grid_thw': torch.tensor([[1, 2, 2]])}
        model = Qwen()
        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        install_vision(session, cfg, [model])
        batch = {'input_ids': torch.ones(1, 4, dtype=torch.long), 'attention_mask': torch.ones(1, 4)}
        for inputs, patches in ((batch, 0), (dict(batch, **media), 4), (batch, 0)):
            session.resume()
            with session.training_microbatch():
                session.capture(inputs)
                model(**inputs).sum().backward()
            session.end_update()
            runtime.now += 1
            text = session.estimator.estimate(session.workload_capture(inputs)).total
            metrics = session.consume_metrics()
            self.assertEqual(metrics['perf/model_flops'], text + patches * 64)
            self.assertTrue(session.component_probes[0].closed)
        session.close()

    def test_pure_text_microbatches_do_not_sync_vision_probe(self):
        from swift.mfu.vision import VisionWorkProbe

        class DummyVision(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.patch_embed = torch.nn.Linear(4, 4, bias=False)
                self.blocks = torch.nn.ModuleList()

        runtime = FakeRuntime()
        session = MfuSession(TransformerFlopsEstimator(config()), runtime)
        probe = VisionWorkProbe(session, [DummyVision()])
        calls = 0
        original_finish = probe.finish

        def count_finish():
            nonlocal calls
            calls += 1
            return original_finish()

        probe.finish = count_finish
        session.component_probes.append(probe)
        batch = {'input_ids': torch.ones(1, 3, dtype=torch.long), 'attention_mask': torch.ones(1, 3)}
        session.resume()
        for _ in range(3):
            with session.training_microbatch():
                session.capture(batch)
        self.assertEqual(calls, 0)
        self.assertFalse(probe.closed)
        session.end_update()
        runtime.now = 1
        metrics = session.consume_metrics()
        self.assertEqual(calls, 1)
        self.assertIsNone(probe.plan)
        self.assertEqual(metrics['perf/model_flops'],
                         3 * session.estimator.estimate(session.workload_capture(batch)).total)
        probe.close()

    def test_image_video_and_frozen_encoder_match_real_autograd(self):
        try:
            from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        except ImportError as exc:
            self.skipTest(f'Qwen3-VL is unavailable in this Transformers version: {exc}')
        from swift.mfu.vision import VisionWorkProbe
        for mode, checkpoint in (('full', False), ('frozen', False), ('lora', False), ('full', True)):
            cfg = Qwen3VLVisionConfig(
                depth=2,
                hidden_size=16,
                intermediate_size=32,
                num_heads=2,
                out_hidden_size=8,
                patch_size=2,
                temporal_patch_size=2,
                spatial_merge_size=2,
                num_position_embeddings=16,
                deepstack_visual_indexes=[0])
            cfg._attn_implementation = 'eager'
            model = Qwen3VLVisionModel(cfg).train()
            if mode == 'frozen':
                model.requires_grad_(False)
            if mode == 'lora':
                from peft import LoraConfig, get_peft_model
                model = get_peft_model(model, LoraConfig(r=2, target_modules=['qkv']))
            if checkpoint:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': True})
            session = MfuSession(TransformerFlopsEstimator(config()), FakeRuntime())
            probe = VisionWorkProbe(session, [model])
            session.component_probes.append(probe)
            grids = torch.tensor([[1, 2, 2]]), torch.tensor([[1, 2, 2], [2, 2, 4]])
            calls = [grids, grids[::-1]] if checkpoint else [(grid, ) for grid in grids]
            for image_grids in calls:
                batch = {'input_ids': torch.ones(1, 3, dtype=torch.long), 'attention_mask': torch.ones(1, 3)}
                session.resume()
                with session.training_microbatch(), FlopCounterMode(display=False) as count:
                    session.capture(batch)
                    loss = 0.
                    for grid in image_grids:
                        patches = int(grid.prod(-1).sum())
                        pixels = torch.randn(patches, 3 * 2 * 2 * 2)
                        output = model(pixels, grid_thw=grid)
                        loss = loss + output.pooler_output.sum() + sum(x.sum() for x in output.deepstack_features)
                    repeated = sum(
                        sum(by_op.values()) for name, by_op in count.get_flop_counts().items()
                        if name.endswith(('.blocks.0', '.blocks.1'))) if checkpoint else 0
                    if mode != 'frozen':
                        loss.backward()
                session.end_update()
                session.runtime.now += 1
                measured = sum(count.get_flop_counts()['Global'].values()) - repeated
                main = session.estimator.estimate(session.workload_capture(batch)).total
                self.assertEqual(session.consume_metrics()['perf/model_flops'] - main, measured)
            if mode == 'lora':
                session.resume()
                with session.training_microbatch(), torch.no_grad(), model.disable_adapter(), \
                        FlopCounterMode(display=False) as count:
                    session.capture(batch)
                    model(pixels, grid_thw=grid)
                session.end_update()
                session.runtime.now += 1
                measured = sum(count.get_flop_counts()['Global'].values())
                main = session.estimator.estimate(session.workload_capture(batch)).total
                self.assertEqual(session.consume_metrics()['perf/model_flops'] - main, measured)
                session.resume()
                with session.training_microbatch(), model.disable_adapter():
                    session.capture(batch)
                    model(pixels, grid_thw=grid)
                session.end_update()
                session.runtime.now += 1
                self.assertEqual(session.consume_metrics(), {})
            self.assertTrue(probe.closed)
            probe.close()


if __name__ == '__main__':
    unittest.main()
