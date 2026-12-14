# Copyright (c) ModelScope Contributors. All rights reserved.
"""Short, per-rank Ascend training trace with explicit input/compute ranges."""
import functools
import json
import os
import time
import torch
import torch_npu.profiler as profiler
from pathlib import Path

from swift.callbacks import TrainerCallback, callbacks_map


class NpuProfileCallback(TrainerCallback):

    def on_train_begin(self, args, state, control, **kwargs):
        self.rank = int(os.environ.get('RANK', '0'))
        ranks = os.environ.get('SWIFT_PROFILE_RANKS')
        self.active = ranks is None or self.rank in {int(x) for x in ranks.split(',')}
        if not self.active:
            return
        self.path = Path(os.environ['SWIFT_NPU_PROFILE_DIR']) / f'rank{self.rank}'
        self.path.mkdir(parents=True, exist_ok=True)
        self.timing_file = self.path / 'host_timing.jsonl'
        self.timing_file.touch()
        self.original_methods = {}
        for name, label in [('get_batch_samples', 'swift/data_fetch'), ('training_step', 'swift/forward_backward')]:
            original = getattr(self.trainer, name)
            self.original_methods[name] = original

            def wrap(method, range_name):

                @functools.wraps(method)
                def wrapped(*a, **kw):
                    t0 = time.perf_counter()
                    with torch.profiler.record_function(range_name):
                        result = method(*a, **kw)
                    with self.timing_file.open('a') as fp:
                        fp.write(
                            json.dumps({
                                'step': int(state.global_step) + 1,
                                'range': range_name,
                                'host_seconds': time.perf_counter() - t0
                            }) + '\n')
                    return result

                return wrapped

            setattr(self.trainer, name, wrap(original, label))
        cfg = profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            aic_metrics=profiler.AiCMetrics.PipeUtilization,
            data_simplification=True)
        self.prof = profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=2, warmup=1, active=1, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(
                str(self.path), worker_name=f'rank{self.rank}', analyse_flag=False),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            experimental_config=cfg)
        self.prof.start()

    def on_step_end(self, args, state, control, **kwargs):
        if self.active:
            self.prof.step()

    def on_train_end(self, args, state, control, **kwargs):
        if not self.active:
            return
        self.prof.stop()
        for name, original in self.original_methods.items():
            setattr(self.trainer, name, original)


callbacks_map['npu_profile'] = NpuProfileCallback
