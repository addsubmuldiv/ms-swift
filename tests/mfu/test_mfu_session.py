# Copyright (c) ModelScope Contributors. All rights reserved.
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import unittest
from datetime import timedelta
from types import SimpleNamespace

from swift.mfu.estimator import TransformerFlopsEstimator
from swift.mfu.session import MfuSession, TorchMfuRuntime, build_mfu_session, capture_workload


class FakeRuntime:
    device = torch.device('cpu')
    peak = 200.0
    device_count = 1

    def __init__(self):
        self.now = 0.0
        self.syncs = 0

    def clock(self):
        return self.now

    def synchronize(self):
        self.syncs += 1

    def reduce(self, values, seconds):
        return values.tolist(), seconds, self.peak, self.device_count


class TestMfuCapture(unittest.TestCase):

    def test_padding_and_suffix_head_selection(self):
        batch = {
            'input_ids': torch.zeros(2, 5, dtype=torch.long),
            'attention_mask': torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]),
            'logits_to_keep': 2
        }
        work = capture_workload(batch)
        self.assertEqual(work.valid_tokens, 8)
        self.assertEqual(work.allocated_tokens, 10)
        self.assertEqual(work.attention_pairs, 21)
        self.assertEqual(work.lm_head_tokens, 2)

    def test_packed_boundaries_and_head_mask(self):
        positions = torch.tensor([[0, 1, 2, 0, 1]])
        batch = {
            'input_ids': torch.zeros(1, 5, dtype=torch.long),
            'logits_to_keep': torch.tensor([False, True, True, False, True])
        }
        work = capture_workload(batch, positions, padding_free=True)
        self.assertEqual(work.attention_pairs, 9)
        self.assertEqual(work.valid_tokens, 5)
        self.assertEqual(work.lm_head_tokens, 3)

    def test_unknown_mask_is_not_guessed(self):
        with self.assertRaises(ValueError):
            capture_workload({'input_ids': torch.zeros(2, 5), 'attention_mask': torch.ones(2, 1, 5, 5)})

    def test_packed_alignment_padding_is_not_an_extra_sample(self):
        batch = {
            'input_ids': torch.zeros(1, 8, dtype=torch.long),
            'seq_lens': [3, 2],
            'position_ids': torch.tensor([[0, 1, 2, 0, 1, 0, 0, 0]])
        }
        work = capture_workload(batch, padding_free=True)
        self.assertEqual(work.valid_tokens, 5)
        self.assertEqual(work.allocated_tokens, 8)
        self.assertEqual(work.attention_pairs, 9)

    def test_context_parallel_padding_inside_each_packed_sample(self):
        batch = {
            'input_ids': torch.zeros(1, 8, dtype=torch.long),
            'seq_lens': [3, 2],
            'position_ids': torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
        }
        work = capture_workload(batch, padding_free=True, sliding_window=2)
        self.assertEqual(work.valid_tokens, 5)
        self.assertEqual(work.attention_pairs, 9)
        self.assertEqual(work.sliding_attention_pairs, 8)


class TestMfuSession(unittest.TestCase):

    def setUp(self):
        config = SimpleNamespace(
            model_type='qwen3',
            hidden_size=4,
            intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            vocab_size=8)
        self.runtime = FakeRuntime()
        self.session = MfuSession(TransformerFlopsEstimator(config), self.runtime)
        self.batch = {'input_ids': torch.zeros(1, 3, dtype=torch.long), 'attention_mask': torch.ones(1, 3)}

    def execute(self):
        self.session.resume()
        with self.session.training_microbatch():
            self.session.capture(self.batch)
        self.session.end_update()

    def test_exclude_does_not_synchronize_after_rollout_error(self):
        from unittest.mock import patch

        self.session.resume()
        with patch.object(self.runtime, 'synchronize', side_effect=[None, RuntimeError('resuming failed')]) as sync:
            with self.assertRaisesRegex(ValueError, 'rollout failed'):
                with self.session.exclude():
                    raise ValueError('rollout failed')
        sync.assert_called_once()
        self.assertIsNone(self.session.active_since)

    def test_query_deduplication_and_eval_capture(self):
        self.session.capture(self.batch)  # outside training scope: evaluation is not counted
        self.execute()
        self.runtime.now = 1
        metrics = self.session.consume_metrics()
        self.assertGreater(metrics['perf/model_flops'], 0)
        self.assertEqual(self.session.consume_metrics(), {})

    def test_skipped_work_keeps_elapsed_time(self):
        self.session.resume()
        with self.session.training_microbatch():
            self.session.capture(self.batch)
            with self.session.without_workload():
                self.runtime.now = 2
                self.session.capture(self.batch)
        self.session.end_update()
        self.runtime.now = 3
        metrics = self.session.consume_metrics()
        self.assertEqual(metrics['perf/train_seconds'], 3)
        self.assertEqual(metrics['perf/model_flops'],
                         self.session.estimator.estimate(capture_workload(self.batch)).total)

    def test_cleanup_error_preserves_training_error_and_runs_remaining_cleanup(self):
        from swift.mfu.session import mfu_cleanup

        cleaned = []

        def broken_cleanup():
            raise RuntimeError('probe cleanup error')

        with self.assertRaisesRegex(ValueError, 'original training error'):
            with mfu_cleanup(broken_cleanup, lambda: cleaned.append(True)):
                raise ValueError('original training error')
        self.assertEqual(cleaned, [True])

    def test_pause_excludes_save_time(self):
        self.execute()
        self.runtime.now = 1
        self.session.pause()
        self.runtime.now = 101
        self.session.resume()
        self.runtime.now = 102
        metrics = self.session.consume_metrics()
        self.assertEqual(metrics['perf/train_seconds'], 2)

    def test_invalid_time_drops_only_one_window(self):
        self.execute()
        self.assertEqual(self.session.consume_metrics(), {})
        self.execute()
        self.runtime.now = 2
        metrics = self.session.consume_metrics()
        self.assertEqual(metrics['perf/mfu'], metrics['perf/mfu_avg'])

    def test_failed_microbatch_is_not_committed(self):
        with self.assertRaises(RuntimeError):
            with self.session.training_microbatch():
                self.session.capture(self.batch)
                raise RuntimeError('training failure')
        self.assertEqual(self.session.consume_metrics(), {})

    def test_first_update_is_reported_and_included_in_cumulative_mfu(self):
        self.execute()
        self.runtime.now = 2
        first = self.session.consume_metrics()
        self.assertEqual(first['perf/train_seconds'], 2)
        self.assertEqual(first['perf/mfu'], first['perf/mfu_avg'])
        self.runtime.now = 102
        self.execute()
        self.runtime.now = 103
        second = self.session.consume_metrics()
        self.assertEqual(second['perf/train_seconds'], 1)
        expected = (first['perf/model_flops'] + second['perf/model_flops']) / (3 * self.runtime.peak)
        self.assertEqual(second['perf/mfu_avg'], expected)
        self.assertEqual(self.session.accumulator.windows, 2)


def _distributed_worker(rank, init_file):
    dist.init_process_group(
        'gloo', init_method=f'file://{init_file}', rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        runtime = TorchMfuRuntime('cpu', torch.bfloat16)
        runtime.peak = 200.
        values = torch.tensor([100. + rank * 200, 10., 20., 0.], dtype=torch.float64)
        work, seconds, peak, devices = runtime.reduce(values, rank + 1.)
        assert work == [400., 20., 40., 0.]
        assert (seconds, peak, devices) == (2., 400., 2)
        # An unsupported execution on only one rank must omit the window on both.
        config = SimpleNamespace(
            model_type='qwen3',
            hidden_size=4,
            intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            vocab_size=8)
        session = MfuSession(TransformerFlopsEstimator(config), runtime)
        session.resume()
        with session.training_microbatch():
            session.capture({
                'input_ids': torch.zeros(1, 3, dtype=torch.long),
                'attention_mask': torch.ones(1, 3) if rank else torch.ones(1, 1, 3, 3)
            })
        session.end_update()
        assert session.consume_metrics() == {}
        assert session.consume_metrics() == {}
        first = torch.nn.Linear(2, 2)
        later = torch.nn.Linear(2, 2).requires_grad_(bool(rank))
        template = SimpleNamespace(
            task_type='causal_lm', padding_free=False, model_info=SimpleNamespace(is_multimodal=False))
        try:
            build_mfu_session(
                SimpleNamespace(tuner_type='full'), config, first, template, runtime, local_models=[first, later])
        except ValueError as error:
            assert 'full, unfrozen training' in str(error)
        else:
            raise AssertionError('Both ranks must reject a frozen parameter on a later chunk.')
    finally:
        dist.destroy_process_group()


class TestMfuDistributed(unittest.TestCase):

    def test_global_scope_and_one_rank_missing_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_distributed_worker, args=(directory + '/init', ), nprocs=2, join=True)


if __name__ == '__main__':
    unittest.main()
