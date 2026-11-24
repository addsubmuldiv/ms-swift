# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import TrainerCallback


class ModelPerfMetricsLogCallback(TrainerCallback):

    def on_step_end(self, args, state, control, **kwargs):
        if self.trainer._mfu is not None:
            self.trainer._mfu.end_update()

    def on_train_end(self, args, state, control, **kwargs):
        if self.trainer._mfu is not None:
            self.trainer._mfu.pause()
