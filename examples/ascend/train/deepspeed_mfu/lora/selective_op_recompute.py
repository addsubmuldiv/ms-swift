"""Budgeted selective activation checkpointing for Qwen3-VL (experimental).
Cache compute-heavy, compact outputs; recompute inexpensive tensor/elementwise ops.
Each checkpoint invocation owns its cache and independent forward/replay accounting.
"""
import functools
import math
import os
import torch
import torch.utils.checkpoint as cp
from collections import Counter

from swift.callbacks import TrainerCallback, callbacks_map
from swift.utils import get_logger

logger = get_logger()
MIB = 1024**2


def _candidate(op, a, k, mode):
    """Return conservative bytes of selected output, zero for recompute."""
    name = getattr(getattr(op, '_schema', None), 'name', '')
    # Match dispatched functional operations rather than timing/kernel names.
    if name in ('aten::mm', 'aten::addmm', 'aten::bmm', 'aten::matmul'):
        if mode == 'attention':
            return 0
        x, w = a[1:3] if name == 'aten::addmm' else a[:2]
        if not isinstance(x, torch.Tensor) or not isinstance(w, torch.Tensor):
            return 0
        if x.ndim < 2 or w.ndim != 2:
            return 0
        inner, out = x.shape[-1], w.shape[-1]
        # Avoid caching huge low-rank adapter B outputs for very cheap GEMMs.
        if inner < 512:
            return 0
        if mode in ('expand', 'expand_attn') and out < inner * 2:
            return 0
        if mode == 'compact' and inner < out * 2:
            return 0  # avoid storing huge up/gate projection
        return math.prod(x.shape[:-1]) * out * x.element_size()
    if 'fusion_attention' in name and 'grad' not in name and 'backward' not in name:
        if mode in ('matmul', 'expand'):
            return 0
        q = a[0] if a else k.get('query')
        if isinstance(q, torch.Tensor):
            # Q-shaped output + statistics. Reserve an extra 10%.
            return int(q.numel() * q.element_size() * 1.10)
    return 0


def make_context_fn(budget_bytes, max_op_bytes, mode='compact', stats=None):

    def context_fn():
        spent = [0, 0]

        def policy(ctx, op, *args, **kwargs):
            size = _candidate(op, args, kwargs, mode)
            phase = int(ctx.is_recompute)
            if size and size <= max_op_bytes and spent[phase] + size <= budget_bytes:
                spent[phase] += size
                if stats is not None:
                    stats[(phase, op._schema.name)] += 1
                    stats[(phase, 'estimated_bytes')] += size
                return cp.CheckpointPolicy.MUST_SAVE
            return cp.CheckpointPolicy.PREFER_RECOMPUTE

        return cp.create_selective_checkpoint_contexts(policy)

    return context_fn


class OperatorRecomputeCallback(TrainerCallback):

    def on_train_begin(self, args, state, control, **kwargs):
        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        if hasattr(model, 'get_base_model'):
            model = model.get_base_model()
        text = model.model.language_model.layers
        vision = model.model.visual.blocks
        self.stats = Counter()
        self.saved = []
        self.no_gc = []
        for name, blocks, default in [('TEXT', text, '192'), ('VISION', vision, '48')]:
            budget = int(os.environ.get(f'SWIFT_SAC_{name}_MIB', default)) * MIB
            max_op = int(os.environ.get(f'SWIFT_SAC_{name}_MAX_OP_MIB', '128')) * MIB
            mode = os.environ.get(f'SWIFT_SAC_{name}_MODE', 'compact')
            if budget == 0:
                continue
            if not all(b.gradient_checkpointing and hasattr(b, '_gradient_checkpointing_func') for b in blocks):
                raise ValueError(f'{name} checkpointing not enabled')
            extra_layers = int(os.environ.get(f'SWIFT_SAC_{name}_EXTRA_LAYERS', '0'))
            extra_budget = int(os.environ.get(f'SWIFT_SAC_{name}_EXTRA_MIB', '0')) * MIB
            for i, block in enumerate(blocks):
                no_gc = int(os.environ.get('SWIFT_SAC_NO_GC_LAST', '0')) if name == 'TEXT' else 0
                if no_gc and i >= len(blocks) - no_gc:
                    self.no_gc.append((block, block.gradient_checkpointing))
                    block.gradient_checkpointing = False
                    continue
                layer_budget = budget + (extra_budget if i < extra_layers else 0)
                layer_mode = os.environ.get(f'SWIFT_SAC_{name}_EXTRA_MODE', mode) if i < extra_layers else mode
                self.saved.append((block, block._gradient_checkpointing_func))
                block._gradient_checkpointing_func = functools.partial(
                    cp.checkpoint,
                    use_reentrant=False,
                    preserve_rng_state=True,
                    context_fn=make_context_fn(layer_budget, max_op, layer_mode, self.stats))
            logger.info(f'Operator SAC {name}: {len(blocks)} layers, {budget / MIB} MiB/layer, '
                        f'{max_op / MIB} MiB/op, policy={mode}, extra={extra_layers} x {extra_budget / MIB} MiB')

        if self.no_gc:
            logger.info(f'SAC: disabled checkpointing on {len(self.no_gc)} suffix layers')

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step <= 3:
            values = {str(k): v for k, v in self.stats.items() if k[1] != 'estimated_bytes'}
            logger.info(f'SAC step {state.global_step}: {values}; '
                        f'forward cached estimate={self.stats[(0, "estimated_bytes")] / MIB:.1f} MiB, '
                        f'replay cache hits estimate={self.stats[(1, "estimated_bytes")] / MIB:.1f} MiB')
        self.stats.clear()

    def on_train_end(self, args, state, control, **kwargs):
        for block, original in self.saved:
            block._gradient_checkpointing_func = original
        for block, original in self.no_gc:
            block.gradient_checkpointing = original


callbacks_map['operator_recompute'] = OperatorRecomputeCallback
