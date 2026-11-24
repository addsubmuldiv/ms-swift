# Copyright (c) ModelScope Contributors. All rights reserved.
"""One-shot matrix/gradient metadata plus one workload hook per vision encoder."""
import torch
import torch.distributed as dist
from typing import NamedTuple

from swift.utils import get_logger
from .adapters import adapters_enabled, matrix_elements, requires_grad
from .estimator import VisionFlopsPlan, VisionWorkload, linear_flops
from .session import MfuProbe, validate_rank_check

logger = get_logger()


class VisionModuleState(NamedTuple):
    enabled: bool
    train_flops: float
    forward_flops: float
    output_grad: bool


class VisionWorkProbe(MfuProbe):
    finalize_on_consume = True

    def __init__(self, session, models, forward_only=False):
        self.session = session
        self.models = models
        self.handles = []
        self.work_handles = []
        self.states = {}
        self.patches = {}
        self.media_stack = {model: [] for model in models}
        self.plan = None
        self.closed = False
        self.forward_only = forward_only
        self.adapter_layers = {model: [m for m in model.modules() if hasattr(m, 'lora_A')] for model in models}
        self.adapter_matrices = {
            m
            for model in models
            for layer in self.adapter_layers[model]
            for name in ('lora_A', 'lora_B')
            for m in getattr(layer, name).modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv3d))
        }
        self.training_adapters = {}
        validate_rank_check(self._validate_models, self.session.runtime.device,
                            'Another rank has an unsupported vision MFU execution.')
        for model in models:
            block_owners = {module: block for block in model.blocks for module in block.modules()}
            for block in model.blocks:
                self.handles.append(block.register_forward_pre_hook(self._capture_block, with_kwargs=True))
            for module in model.modules():
                if isinstance(module, (torch.nn.Linear, torch.nn.Conv3d)):
                    owner = block_owners.get(module, model)
                    self.handles.append(module.register_forward_hook(self._observe(owner), with_kwargs=True))
            self.work_handles.append(model.register_forward_pre_hook(self._capture, with_kwargs=True))

    def watch_media(self, model, encoder):
        media = self.media_stack[encoder]

        def enter(module, args, kwargs):
            media.append(any(kwargs.get(key) is not None for key in ('pixel_values', 'pixel_values_videos')))

        def exit(module, args, kwargs, output):
            if media:
                media.pop()

        # Inspect the original inputs before the template or the model builds a dummy image.
        self.work_handles.append(model.register_forward_pre_hook(enter, with_kwargs=True, prepend=True))
        self.work_handles.append(model.register_forward_hook(exit, with_kwargs=True, always_call=True))

    def _validate_models(self):
        for model in self.models:
            if not hasattr(model, 'blocks') or not hasattr(model, 'patch_embed'):
                raise ValueError('MFU requires a Qwen vision encoder with explicit blocks and patch embedding.')
            if any(getattr(p, 'tensor_model_parallel', False) for p in model.parameters()):
                raise ValueError('Tensor-sharded vision encoders require a separate MFU execution plan.')
            for module in model.modules():
                if any(getattr(module, 'use_dora', {}).values()) or hasattr(module, 'lora_E'):
                    raise ValueError('Vision DoRA/AdaLoRA requires weight-composition and regularizer metadata.')
                if getattr(module, 'lora_embedding_A', {}) or getattr(module, 'parameter_name', None):
                    raise ValueError('Vision embedding/parameter LoRA requires a dedicated MFU plan.')

    def _capture(self, model, args, kwargs):
        if not self.session.in_training_scope:
            return
        pixels = args[0] if args else kwargs.get('hidden_states')
        grid = kwargs.get('grid_thw')
        if grid is None and len(args) > 1:
            grid = args[1]
        if grid is None or pixels is None:
            raise ValueError('MFU vision execution requires pixels and grid_thw.')
        self.patches[model] = pixels.shape[0]
        media = self.media_stack[model]
        if media and not media[-1]:
            return  # Keep gradient metadata from the dummy call, but skip its useful workload.
        adapters = any(adapters_enabled(m) for m in self.adapter_layers[model])
        if torch.is_grad_enabled():
            previous = self.training_adapters.setdefault(model, adapters)
            if previous != adapters:
                self.session.invalidate_window('Vision adapter training state changed after MFU plan capture.')
        grid = grid.to(dtype=self.session._values.dtype)
        spatial = grid[:, 1] * grid[:, 2]
        work = VisionWorkload((grid[:, 0] * spatial).sum(), (grid[:, 0] * spatial**2).sum(), adapters)
        self.session.capture_component(self, work, forward_only=not torch.is_grad_enabled())

    def _capture_block(self, block, args, kwargs):
        if self.session.in_training_scope:
            # Reentrant checkpointing replays the block without re-entering the encoder.
            hidden = args[0] if args else kwargs['hidden_states']
            self.patches[block] = hidden.numel() // hidden.shape[-1]

    def _observe(self, owner):

        def observe(module, args, kwargs, output):
            if not self.session.in_training_scope or owner not in self.patches:
                return
            enabled = torch.is_grad_enabled()
            previous = self.states.get(module)
            if previous is not None and previous.enabled and not enabled:
                return
            rows = output.numel() // module.out_channels if isinstance(
                module, torch.nn.Conv3d) else output.numel() // output.shape[-1]
            input_grad = enabled and requires_grad((args, kwargs)) and requires_grad(output)
            weight_grad = enabled and module.weight.requires_grad and requires_grad(output)
            weights = matrix_elements(module, module.weight) * rows / self.patches[owner]
            self.states[module] = VisionModuleState(enabled, linear_flops(weights, input_grad, weight_grad),
                                                    2 * weights, enabled and requires_grad(output))

        return observe

    def finish(self):
        if not self.states and not dist.is_initialized():
            return
        plans = []
        ready = False
        empty = VisionModuleState(False, 0., 0., False)
        for model in self.models:
            observed = [self.states[m] for m in model.modules() if m in self.states]
            if not observed:
                continue
            projection = sum(state.train_flops for state in observed)
            forward = sum(state.forward_flops for state in observed)
            adapter_forward = sum(self.states[m].forward_flops for m in model.modules()
                                  if m in self.adapter_matrices and m in self.states)
            attention = 0
            for block in model.blocks:
                gradient = any(self.states.get(m, empty).output_grad for m in block.attn.qkv.modules())
                attention += 4 * model.config.hidden_size * (1 + 2 * gradient)
            plans.append(
                (projection, forward, attention, 4 * model.config.hidden_size * len(model.blocks), adapter_forward))
            ready |= (
                self.forward_only or any(state.output_grad for state in observed)
                or not any(p.requires_grad for p in model.parameters()))
        values = [max((p[i] for p in plans), default=0.) for i in range(5)]
        coefficients = self.session._values.new_tensor([*values, float(ready)])
        if dist.is_initialized():
            dist.all_reduce(coefficients, op=dist.ReduceOp.MAX)
        projection, forward, attention, forward_attention, adapter_forward, ready = coefficients.tolist()
        self.plan = VisionFlopsPlan(projection, forward, attention, forward_attention, adapter_forward)
        if ready:
            logger.info(f'MFU vision plan={self.plan}; per-layer probes removed')
            self.close_metadata()

    def estimate(self, work, *, forward_only=False):
        return self.plan.estimate(work, forward_only=forward_only)

    def close_metadata(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.closed = True

    def close(self):
        self.close_metadata()
        for handle in self.work_handles:
            handle.remove()
        self.work_handles.clear()


def install_vision(session, config, models, forward_only=False):
    if config.model_type not in ('qwen3_vl', 'qwen3_vl_moe', 'qwen3_5', 'qwen3_5_moe', 'qwen4_exp'):
        return
    encoders = {}
    for model in models:
        base = model.get_base_model() if callable(getattr(model, 'get_base_model', None)) else model
        visual = getattr(getattr(base, 'model', base), 'visual', None)
        if visual is None:
            visual = getattr(base, 'vision_model', None)
        visual = getattr(visual, 'visual', visual)
        if visual is not None:
            encoders[model] = visual
    available = session._values.new_tensor(len(encoders))
    if dist.is_initialized():
        dist.all_reduce(available)
    if not available.item():
        return
    probe = VisionWorkProbe(session, list(dict.fromkeys(encoders.values())), forward_only=forward_only)
    for model, encoder in encoders.items():
        probe.watch_media(model, encoder)
    session.component_probes.append(probe)
    if not getattr(session.workload_capture, '_strips_vision_media', False):
        capture = session.workload_capture

        def capture_text(inputs, *args):
            inputs = dict(inputs)
            for key in ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw', 'image_embeds'):
                inputs.pop(key, None)
            if inputs.get('input_ids') is not None:
                inputs.pop('inputs_embeds', None)
            return capture(inputs, *args)

        capture_text._strips_vision_media = True
        session.workload_capture = capture_text
