# Copyright (c) ModelScope Contributors. All rights reserved.
from .base import MegatronCallback


class ModelPerfMetricsLogCallback(MegatronCallback):

    def on_step_end(self):
        if self.trainer._mfu is not None:
            self.trainer._mfu.end_update()
