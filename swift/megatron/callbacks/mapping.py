# Copyright (c) ModelScope Contributors. All rights reserved.
from .default_flow import DefaultFlowCallback
from .perf_log_model import ModelPerfMetricsLogCallback
from .print import PrintCallback
from .swanlab import SwanlabCallback
from .tensorboard import TensorboardCallback
from .wandb import WandbCallback

megatron_callbacks_map = {
    'print': PrintCallback,
    'perf_log_model': ModelPerfMetricsLogCallback,
    'default_flow': DefaultFlowCallback,
    'swanlab': SwanlabCallback,
    'wandb': WandbCallback,
    'tensorboard': TensorboardCallback,
}
