# Copyright (c) ModelScope Contributors. All rights reserved.
"""Disable checkpoint recomputation for a selected suffix of Qwen3-VL text layers."""
import os

from swift.callbacks import TrainerCallback, callbacks_map
from swift.utils import get_logger

logger = get_logger()


class SelectiveRecomputeCallback(TrainerCallback):

    def on_train_begin(self, args, state, control, **kwargs):
        count = int(os.environ['SWIFT_NO_RECOMPUTE_LAST_LAYERS'])
        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        layers = model.model.language_model.layers
        if count <= 0 or count > len(layers):
            raise ValueError(f'Invalid no-recompute layer count {count} for {len(layers)} text layers')
        if not all(hasattr(layer, 'gradient_checkpointing') for layer in layers):
            raise ValueError('Text layers do not expose gradient_checkpointing flags')
        for layer in layers[-count:]:
            layer.gradient_checkpointing = False
        enabled = sum(bool(layer.gradient_checkpointing) for layer in layers)
        logger.info(f'Selective recompute: text layers checkpointed={enabled}/{len(layers)}; '
                    f'last {count} layers have checkpointing disabled.')


callbacks_map['selective_recompute'] = SelectiveRecomputeCallback
