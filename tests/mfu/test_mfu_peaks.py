# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from swift.mfu.peaks import DEVICE_PEAKS, lookup_device_peak
from swift.mfu.session import TorchMfuRuntime


class TestDevicePeaks(unittest.TestCase):

    def test_a100_dense_peak_and_precision(self):
        for name in ('NVIDIA A100-SXM4-80GB', 'NVIDIA A100-PCIE-40GB'):
            with self.subTest(name=name):
                self.assertEqual(lookup_device_peak('cuda', name, 'bfloat16').tflops, 312)
        self.assertIsNone(lookup_device_peak('cuda', 'NVIDIA A100-SXM4-80GB', 'float32'))

    def test_hopper_form_factors_are_not_interchangeable(self):
        for name, expected in (('NVIDIA H100 80GB HBM3', 989.4), ('NVIDIA H100 PCIe', 756), ('NVIDIA H100 NVL', 835.5),
                               ('NVIDIA H200 SXM', 989.5), ('NVIDIA H200 NVL', 835.5), ('NVIDIA H200 NVL 141GB HBM3e',
                                                                                        835.5)):
            with self.subTest(name=name):
                self.assertEqual(lookup_device_peak('cuda', name, 'float16').tflops, expected)
        for name in ('NVIDIA H100', 'NVIDIA H200', 'NVIDIA H200 141GB HBM3e', 'NVIDIA H100 PCIe HBM3'):
            self.assertIsNone(lookup_device_peak('cuda', name, 'float16'))

    def test_blackwell_gpu_is_not_a_whole_superchip_or_rack(self):
        self.assertEqual(lookup_device_peak('cuda', 'NVIDIA B200', 'bfloat16').tflops, 2200)
        self.assertEqual(lookup_device_peak('cuda', 'NVIDIA GB200', 'bfloat16').tflops, 2500)
        self.assertIsNone(lookup_device_peak('cuda', 'GB200 NVL72', 'bfloat16'))

    def test_amd_partition_does_not_use_full_gpu_peak(self):
        self.assertEqual(lookup_device_peak('cuda', 'AMD Instinct MI300X', 'bfloat16', 304).tflops, 1307.4)
        self.assertIsNone(lookup_device_peak('cuda', 'AMD Instinct MI300X', 'bfloat16', 38))
        self.assertIsNone(lookup_device_peak('cuda', 'AMD Instinct MI300X CPX', 'bfloat16', 304))

    def test_ascend_variants_keep_the_vendor_reference_provenance(self):
        peak = lookup_device_peak('npu', 'Ascend910B3', 'bfloat16')
        self.assertEqual(peak.tflops, 294.91)
        self.assertEqual(peak.source_kind, 'vendor_reference')
        self.assertIn('huaweicloud', peak.source)
        self.assertIsNone(lookup_device_peak('npu', 'Ascend910B', 'bfloat16'))

    def test_910c_is_counted_per_runtime_die(self):
        peak = lookup_device_peak('npu', 'Ascend910C', 'bfloat16', 24)
        self.assertEqual(peak.tflops, 376)
        self.assertEqual(2 * peak.tflops, 752)
        self.assertIsNone(lookup_device_peak('npu', 'Ascend910C', 'bfloat16'))
        self.assertIsNone(lookup_device_peak('npu', 'Ascend910C', 'bfloat16', 48))

    def test_950dt_cube_profiles_are_not_cube_plus_vector_totals(self):
        for cores, expected in ((36, 486), (32, 432), (28, 378)):
            with self.subTest(cores=cores):
                self.assertEqual(lookup_device_peak('npu', 'Ascend950DT', 'bfloat16', cores).tflops, expected)
        self.assertIsNone(lookup_device_peak('npu', 'Ascend950DT', 'bfloat16'))
        self.assertIsNone(lookup_device_peak('npu', 'Ascend950DT', 'bfloat16', 8))

    def test_950pr_has_its_own_published_core_profiles(self):
        for name, cores, expected in (('Ascend950PR', 32, 432), ('Ascend950PR_957b', 28, 378)):
            self.assertEqual(lookup_device_peak('npu', name, 'float16', cores).tflops, expected)
        self.assertIsNone(lookup_device_peak('npu', 'Ascend950PR', 'float16', 36))
        self.assertIsNone(lookup_device_peak('npu', 'Ascend950PR', 'float16'))

    def test_950_names_do_not_alias_unsupported_precision_or_unknown_models(self):
        for name in ('Ascend950', 'Ascend950DT2', 'Ascend950PR_UNKNOWN', 'Ascend910_9391'):
            self.assertIsNone(lookup_device_peak('npu', name, 'bfloat16', 32))
        self.assertIsNone(lookup_device_peak('npu', 'Ascend950DT', 'float8_e4m3fn', 32))

    def test_unknown_or_partitioned_devices_are_not_guessed(self):
        for name in ('MIG A100-SXM4-80GB 1g.10gb', 'NVIDIA A1000', 'NVIDIA H800', 'Ascend910B30'):
            self.assertIsNone(lookup_device_peak('cuda', name, 'bfloat16'))
        self.assertIsNone(lookup_device_peak('cpu', 'NVIDIA A100', 'bfloat16'))

    def test_every_record_has_units_and_source(self):
        self.assertGreaterEqual(len(DEVICE_PEAKS), 15)
        for peak in DEVICE_PEAKS:
            self.assertGreater(peak.tflops, 0)
            self.assertTrue(peak.source.startswith('https://'))
            self.assertTrue(peak.note)


class TestRuntimePeakSelection(unittest.TestCase):

    @patch.dict(os.environ, {}, clear=True)
    def test_npu_runtime_uses_cube_count_instead_of_vector_count(self):
        runtime = object.__new__(TorchMfuRuntime)
        runtime.device = SimpleNamespace(type='npu')
        backend = SimpleNamespace(
            get_device_name=lambda device: 'Ascend950DT',
            get_device_properties=lambda device: SimpleNamespace(cube_core_num=32, multi_processor_count=64))
        with patch.object(torch, 'npu', backend, create=True):
            self.assertEqual(runtime._get_peak(torch.bfloat16), 432e12)

    @patch.dict(os.environ, {}, clear=True)
    def test_npu_missing_cube_count_does_not_guess_a_profile(self):
        runtime = object.__new__(TorchMfuRuntime)
        runtime.device = SimpleNamespace(type='npu')
        with patch.object(torch, 'npu', SimpleNamespace(get_device_name=lambda device: 'Ascend950DT'), create=True):
            self.assertIsNone(runtime._get_peak(torch.bfloat16))

    @patch.dict(os.environ, {}, clear=True)
    def test_runtime_uses_npu_device_name_and_reports_reference_source(self):
        runtime = object.__new__(TorchMfuRuntime)
        runtime.device = SimpleNamespace(type='npu')
        with patch.object(torch, 'npu', SimpleNamespace(get_device_name=lambda device: 'Ascend910B3'), create=True):
            self.assertEqual(runtime._get_peak(torch.bfloat16), 294.91e12)

    def test_manual_override_has_priority_and_is_validated(self):
        with patch.dict(os.environ, {'DEVICE_TFLOPS': '123.5'}):
            self.assertEqual(TorchMfuRuntime('cpu', torch.bfloat16).peak, 123.5e12)
        for value in ('0', '-1', 'nan', 'inf'):
            with self.subTest(value=value), patch.dict(os.environ, {'DEVICE_TFLOPS': value}):
                with self.assertRaises(ValueError):
                    TorchMfuRuntime('cpu', torch.bfloat16)


if __name__ == '__main__':
    unittest.main()
