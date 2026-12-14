"""Avoid modifying a ZeRO-3 leaf backward-hook view in Qwen3-VL DeepStack."""
import functools

from swift.callbacks import TrainerCallback, callbacks_map
from swift.utils import get_logger

logger = get_logger()


class DeepStackLeafCompat(TrainerCallback):

    def on_train_begin(self, args, state, control, **kwargs):
        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        self.text = model.model.language_model
        self.original = self.text._deepstack_process

        @functools.wraps(self.original)
        def out_of_place(hidden_states, visual_pos_masks, visual_embeds):
            # PyTorch full backward hooks expose the block output as a view.
            # Preserve exact original update, but do it on a private clone.
            if visual_pos_masks is not None:
                hidden_states = hidden_states.clone()
            return self.original(hidden_states, visual_pos_masks, visual_embeds)

        self.text._deepstack_process = out_of_place
        logger.info('DeepStack leaf compatibility: clone before visual in-place update')

    def on_train_end(self, args, state, control, **kwargs):
        self.text._deepstack_process = self.original


callbacks_map['deepstack_leaf_compat'] = DeepStackLeafCompat
