# Copyright (c) ModelScope Contributors. All rights reserved.
import unittest
from types import SimpleNamespace

from swift.mfu.estimator import TransformerFlopsEstimator, WindowAccumulator, Workload


class TestModelFlops(unittest.TestCase):

    def setUp(self):
        self.config = SimpleNamespace(
            model_type='qwen3',
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936)
        self.estimator = TransformerFlopsEstimator(self.config)

    def test_qwen3_padding_example(self):
        workload = Workload(160, 200, 6880, 160)
        result = self.estimator.estimate(workload)
        self.assertEqual(result.projection, 1449551462400)
        self.assertEqual(result.mlp, 5218385264640)
        self.assertEqual(result.head, 597436661760)
        self.assertEqual(result.attention, 12173967360)
        self.assertEqual(result.total, 7277547356160)

    def test_padding_does_not_change_useful_flops(self):
        a = self.estimator.estimate(Workload(160, 200, 6880, 160))
        b = self.estimator.estimate(Workload(160, 400, 6880, 160))
        self.assertEqual(a, b)

    def test_equal_tokens_have_different_attention_work(self):
        a = self.estimator.estimate(Workload(200, 200, 20100, 200))
        b = self.estimator.estimate(Workload(200, 200, 10100, 200))
        self.assertEqual(a.projection, b.projection)
        self.assertGreater(a.attention, b.attention)

    def test_head_selection_only_changes_head(self):
        a = self.estimator.estimate(Workload(160, 200, 6880, 160))
        b = self.estimator.estimate(Workload(160, 200, 6880, 80))
        self.assertEqual(a.projection, b.projection)
        self.assertEqual(a.attention, b.attention)
        self.assertEqual(a.head, 2 * b.head)

    def test_unknown_structure_is_not_silently_estimated(self):
        self.config.model_type = 'custom_model'
        with self.assertRaises(ValueError):
            TransformerFlopsEstimator(self.config)

    def test_configured_but_disabled_sliding_window_is_dense(self):
        self.config.sliding_window = 32768
        self.config.use_sliding_window = False
        self.assertEqual(TransformerFlopsEstimator(self.config).attention, self.estimator.attention)

    def test_window_without_layer_schedule_is_rejected(self):
        self.config.sliding_window = 128
        self.config.use_sliding_window = True
        with self.assertRaises(ValueError):
            TransformerFlopsEstimator(self.config)


class TestMfuWindows(unittest.TestCase):

    def test_weighted_cumulative_average(self):
        meter = WindowAccumulator()
        first = meter.consume(100, 10, 20, 1, 200, 2)
        self.assertEqual(first['perf/mfu'], 0.5)
        self.assertEqual(first['perf/padding_ratio'], 0.5)
        second = meter.consume(100, 10, 10, 3, 200, 2)
        self.assertEqual(second['perf/mfu_avg'], 0.25)
        self.assertEqual(meter.windows, 2)

    def test_unknown_peak_keeps_throughput(self):
        metrics = WindowAccumulator().consume(100, 10, 10, 1, None, 2)
        self.assertNotIn('perf/mfu', metrics)
        self.assertAlmostEqual(metrics['perf/model_tflops_per_device'], 50e-12)

    def test_invalid_window_cannot_pollute_cumulative_average(self):
        meter = WindowAccumulator()
        with self.assertRaises(ValueError):
            meter.consume(100, 10, 10, 0, 200, 2)
        self.assertEqual(meter.windows, 0)


if __name__ == '__main__':
    unittest.main()
