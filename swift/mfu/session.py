# Copyright (c) ModelScope Contributors. All rights reserved.
"""MFU input/runtime adaptation. Model arithmetic lives in swift.mfu.estimator."""
import math
import os
import time
import torch
import torch.distributed as dist
from contextlib import contextmanager

from swift.utils import get_logger
from .estimator import TransformerFlopsEstimator, WindowAccumulator, Workload
from .peaks import lookup_device_peak

logger = get_logger()


def capture_workload(inputs, text_position_ids=None, padding_free=False, sliding_window=None):
    for key in ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw', 'image_embeds',
                'inputs_embeds', 'images', 'videos', 'audio_values', 'input_features'):
        if inputs.get(key) is not None:
            raise ValueError(
                'MFU currently counts text execution only; media/embedding inputs need a dedicated adapter.')
    ids = inputs.get('input_ids')
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
        raise ValueError('MFU requires two-dimensional text input_ids.')
    dtype = torch.float32 if ids.device.type == 'npu' else torch.float64
    mask = inputs.get('attention_mask_2d')
    if mask is None:
        mask = inputs.get('attention_mask')
    sliding_pairs = None
    if padding_free:
        positions = text_position_ids
        if positions is None:
            positions = inputs.get('text_position_ids')
        if positions is None:
            positions = inputs.get('position_ids')
        if positions is None or positions.shape != ids.shape or ids.shape[0] != 1:
            raise ValueError('MFU requires unpartitioned text positions for padding-free inputs.')
        positions = positions.to(device=ids.device)
        valid_mask = positions >= 0
        if inputs.get('seq_lens') is not None:
            lengths = torch.as_tensor(inputs['seq_lens'], device=ids.device)
            if lengths.numel() == 0:
                raise ValueError('MFU requires nonempty packed sample lengths.')
            segments = (positions == 0).long().cumsum(-1) - 1
            limits = lengths[segments.clamp(min=0, max=lengths.numel() - 1)]
            valid_mask = valid_mask & (segments >= 0) & (segments < lengths.numel()) & (positions < limits)
        # Canonical packed text positions reset to zero at each sample. Summing
        # position + 1 counts causal pairs without a synchronizing nonzero().
        pairs = ((positions.to(dtype) + 1) * valid_mask).sum()
        if sliding_window is not None:
            sliding_pairs = ((positions.to(dtype) + 1).clamp(max=sliding_window) * valid_mask).sum()
    else:
        if mask is None or mask.shape != ids.shape:
            raise ValueError('MFU requires the original two-dimensional validity mask.')
        valid_mask = mask.to(dtype=torch.bool, device=ids.device)
        lengths = valid_mask.sum(dim=-1, dtype=dtype)
        pairs = (lengths * (lengths + 1) / 2).sum()
        if sliding_window is not None:
            prefix = lengths.clamp(max=sliding_window)
            sliding_pairs = (prefix * (prefix + 1) / 2 + (lengths - prefix) * sliding_window).sum()
    tokens = valid_mask.sum(dtype=dtype)
    keep = inputs.get('logits_to_keep', 0)
    if isinstance(keep, int):
        head_mask = valid_mask[:, -keep:] if keep > 0 else valid_mask
    elif isinstance(keep, torch.Tensor) and keep.dtype == torch.bool and keep.shape == ids.shape[1:]:
        head_mask = valid_mask & keep.to(device=ids.device).unsqueeze(0)
    else:
        raise ValueError('MFU does not support this logits_to_keep selector.')
    return Workload(tokens, ids.numel(), pairs, head_mask.sum(dtype=dtype), sliding_pairs)


class TorchMfuRuntime:

    def __init__(self, device, dtype):
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == 'npu' else torch.float64
        self.device_count = dist.get_world_size() if dist.is_initialized() else 1
        self.peak = self._get_peak(dtype)

    def _get_peak(self, dtype):
        override = os.environ.get('DEVICE_TFLOPS')
        if override is not None:
            value = float(override)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('DEVICE_TFLOPS must be positive and finite.')
            logger.info(f'MFU peak source=DEVICE_TFLOPS, per_device={value} TFLOPs/s, dtype={dtype}')
            return value * 1e12
        if self.device.type in ('cuda', 'npu') and dtype in (torch.float16, torch.bfloat16):
            backend = getattr(torch, self.device.type)
            name = backend.get_device_name(self.device)
            compute_units = None
            if self.device.type == 'cuda' and torch.version.hip:
                compute_units = backend.get_device_properties(self.device).multi_processor_count
            if self.device.type == 'npu' and hasattr(backend, 'get_device_properties'):
                compute_units = getattr(backend.get_device_properties(self.device), 'cube_core_num', None)
            peak = lookup_device_peak(self.device.type, name, str(dtype).removeprefix('torch.'), compute_units)
            if peak is not None:
                message = (f'MFU peak source={peak.source_kind}, device={name}, '
                           f'per_device={peak.tflops} TFLOPs/s, dtype={dtype}, sparsity=dense, '
                           f'reference={peak.source}, note={peak.note}')
                if peak.source_kind != 'specification':
                    logger.warning(message)
                else:
                    logger.info(message)
                return peak.tflops * 1e12
        logger.warning('MFU device peak is unknown; reporting model TFLOPS without MFU. '
                       'Set the existing DEVICE_TFLOPS to an appropriate per-device theoretical peak if known.')
        return None

    @staticmethod
    def clock():
        return time.perf_counter()

    def synchronize(self):
        if self.device.type != 'cpu':
            from swift.utils import synchronize
            synchronize(self.device)

    def reduce(self, values, seconds):
        # All ranks participate, including model-parallel ranks contributing zero work.
        values = values.clone()
        duration = torch.tensor(seconds, device=self.device, dtype=self.dtype)
        peak = torch.tensor([self.peak or 0., float(self.peak is None)], device=self.device, dtype=self.dtype)
        if dist.is_initialized():
            dist.all_reduce(values)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            dist.all_reduce(peak)
        peak_value, unknown = peak.tolist()
        return values.tolist(), duration.item(), None if unknown else peak_value, self.device_count


class MfuSession:
    """A trainer-owned session. Only explicit training scopes can record work."""

    def __init__(self, estimator, runtime, padding_free=False, representative=True, workload_capture=capture_workload):
        self.estimator = estimator
        self.runtime = runtime
        self.padding_free = padding_free
        self.representative = representative
        self.workload_capture = workload_capture
        self.accumulator = WindowAccumulator()
        self.window_updates = 0
        self.active_since = None
        self.seconds = 0.
        self._pending = None
        self.unmarked_microbatches = 0
        # FLOPs, valid tokens, allocated tokens, unsupported-execution flag.
        self._values = torch.zeros(4, dtype=getattr(runtime, 'dtype', torch.float64), device=runtime.device)

    @property
    def in_training_scope(self):
        return self._pending is not None

    def resume(self):
        if self.active_since is None:
            self.runtime.synchronize()
            self.active_since = self.runtime.clock()

    def pause(self):
        if self.active_since is not None:
            self.runtime.synchronize()
            self.seconds += self.runtime.clock() - self.active_since
            self.active_since = None

    @contextmanager
    def without_workload(self):
        """Suppress logical work for a forward while keeping its time in the window."""
        pending = self._pending
        self._pending = None
        try:
            yield
        finally:
            self._pending = pending

    @contextmanager
    def exclude(self):
        active = self.active_since is not None
        self.pause()
        with self.without_workload():
            yield
        if active:
            self.resume()

    @contextmanager
    def training_microbatch(self):
        if self._pending is not None:
            raise RuntimeError('Nested MFU training scopes are not supported.')
        self._pending = []
        try:
            yield
            for values in self._pending:
                self._values += values
            self.unmarked_microbatches += 1
        except BaseException as error:
            self.close(training_error=error)
            raise
        finally:
            self._pending = None

    def mark_window_invalid(self, reason=None):
        if reason:
            logger.warning_once(f'MFU window omitted: {reason}')
        if self._pending is not None:
            self._pending.append(self._values.new_tensor([0, 0, 0, 1]))
        else:
            self._values[3] += 1

    def capture(self, inputs, text_position_ids=None, *, chunk=0):
        # Each virtual pipeline chunk reads the same logical microbatch.
        # Physical PP/TP/CP ownership is supplied by representative.
        if self._pending is None or not self.representative or chunk != 0:
            return
        try:
            work = self.workload_capture(inputs, text_position_ids, self.padding_free, self.estimator.sliding_window)
        except ValueError as error:
            self.mark_window_invalid(error)
            return
        self.record_workload(work)

    def record_workload(self, work):
        if self._pending is None or not self.representative:
            return
        self._pending.append(self._work_values(work))

    def _work_values(self, work):
        estimate = self.estimator.estimate(work)
        values = torch.stack((estimate.total, work.valid_tokens, work.valid_tokens.new_tensor(work.allocated_tokens),
                              work.valid_tokens.new_zeros(())))
        return values.to(device=self.runtime.device, dtype=self._values.dtype)

    def end_update(self):
        if self.unmarked_microbatches:
            self.window_updates += 1
            self.unmarked_microbatches = 0

    def consume_metrics(self):
        if not self.window_updates:
            return {}
        self.pause()
        values, seconds, peak, devices = self.runtime.reduce(self._values, self.seconds)
        self._values.zero_()
        self.seconds = 0.
        self.window_updates = 0
        flops, tokens, allocated, unsupported = values
        if unsupported or flops <= 0:
            logger.warning_once('MFU window omitted: incomplete input statistics across training ranks.')
            return {}
        try:
            return self.accumulator.consume(flops, tokens, allocated, seconds, peak, devices)
        except ValueError as error:
            logger.warning_once(f'MFU window omitted: {error}')
            return {}

    def close(self, *, training_error=None):
        self.active_since = None


def run_mfu_cleanups(*cleanups, training_error=None):
    first_error = None
    for cleanup in cleanups:
        try:
            cleanup()
        except Exception as error:
            if training_error is not None or first_error is not None:
                logger.error('Error while cleaning up the MFU training scope.', exc_info=True)
            else:
                first_error = error
    if first_error is not None:
        raise first_error


@contextmanager
def mfu_cleanup(*cleanups):
    try:
        yield
    except BaseException as error:
        run_mfu_cleanups(*cleanups, training_error=error)
        raise
    else:
        run_mfu_cleanups(*cleanups)


def validate_mfu_request(args):
    enabled = 'perf_log_model' in args.callbacks
    if enabled and 'perf_log' in args.callbacks:
        raise ValueError('perf_log_model and perf_log are mutually exclusive.')
    return enabled


def validate_moe_execution(config):
    if (getattr(config, 'moe_expert_capacity_factor', None) is not None
            or getattr(config, 'moe_pad_expert_input_to_capacity', False)):
        raise ValueError('Capacity-limited or capacity-padded MoE requires actual expert-assignment statistics.')


def validate_mfu_ranks(invalid, device, message):
    if dist.is_initialized():
        flag = torch.tensor(int(invalid), dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        invalid = bool(flag.item())
    if invalid:
        raise ValueError(message)


def build_mfu_session(args,
                      config,
                      model,
                      template,
                      runtime,
                      representative=True,
                      workload_capture=capture_workload,
                      local_models=None):
    if getattr(args, 'rlhf_type', None) or template.task_type != 'causal_lm':
        raise ValueError('perf_log_model currently supports text causal_lm SFT only.')
    models = local_models if local_models is not None else [model]
    frozen = args.tuner_type != 'full' or any(not p.requires_grad for chunk in models for p in chunk.parameters())
    validate_mfu_ranks(frozen, runtime.device, 'perf_log_model currently requires full, unfrozen training.')
    text_config = getattr(config, 'text_config', None)
    if getattr(config, 'quantization_config', None) or getattr(text_config, 'quantization_config', None):
        raise ValueError('Quantized MFU requires a dedicated adapter.')
    if any(getattr(args, name, None) for name in ('fp8', 'fp8_format', 'fp4', 'fp4_format')):
        raise ValueError('Low-precision MFU requires a dedicated peak/precision plan.')
    if getattr(args, 'use_liger_kernel', False) or getattr(args, 'tuner_backend', None) == 'unsloth':
        raise ValueError('Fused model/loss implementations require a dedicated MFU head adapter.')
    if getattr(template.model_info, 'is_multimodal', False):
        raise ValueError('Multimodal structures require a dedicated MFU adapter.')
    estimator = TransformerFlopsEstimator(config)
    if estimator.moe_layers:
        validate_moe_execution(args)
    logger.info(f'MFU estimator={config.model_type} formula_version={estimator.formula_version} '
                'attention=causal_useful_pairs timing=train_window '
                'excluded=padding,recompute,optimizer,communication,norm,softmax,pointwise')
    return MfuSession(estimator, runtime, template.padding_free, representative, workload_capture)
