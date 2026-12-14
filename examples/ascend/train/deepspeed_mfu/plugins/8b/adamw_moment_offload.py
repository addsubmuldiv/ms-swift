"""Experimental ZeRO-2 GPU-side AdamW with persistent FP32 moments on pinned host memory.
Do not offload gradients or master parameters; stage moments only across optimizer steps.
"""
import functools
import os
import torch

_original = torch.optim.AdamW.step


@functools.wraps(_original)
def _step(self, *args, **kwargs):
    active = []
    for group in self.param_groups:
        for p in group['params']:
            if p.device.type != 'npu' or p.grad is None:
                continue
            state = self.state[p]
            for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                x = state.get(key)
                if x is not None and x.device.type == 'cpu':
                    state[key] = x.to(p.device, non_blocking=True)
            active.append(p)
    result = _original(self, *args, **kwargs)
    if active:
        if not hasattr(self, '_swift_pinned_moments'):
            self._swift_pinned_moments = {}
        for p in active:
            state = self.state[p]
            for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                x = state.get(key)
                if x is None or x.device.type != 'npu':
                    continue
                if x.dtype != torch.float32:
                    raise ValueError('Expected FP32 optimizer moments')
                cache = self._swift_pinned_moments
                index = (id(p), key)
                buf = cache.get(index)
                if buf is None or buf.shape != x.shape:
                    buf = torch.empty_like(x, device='cpu', pin_memory=True)
                    cache[index] = buf
                buf.copy_(x, non_blocking=True)
                state[key] = buf
        # Ensure the host state is complete before returning / checkpointing.
        torch.npu.current_stream().synchronize()
        if not getattr(self, '_swift_offload_logged', False):
            nbytes = sum(x.numel() * x.element_size() for x in self._swift_pinned_moments.values())
            if os.environ.get('RANK', '0') == '0':
                print(f'[moment-offload] staged {nbytes / 2**30:.3f} GiB FP32 moments on pinned CPU memory', flush=True)
            self._swift_offload_logged = True
    return result


def install():
    torch.optim.AdamW.step = _step


if os.environ.get('SWIFT_ADAMW_MOMENT_OFFLOAD') == '1':
    install()
