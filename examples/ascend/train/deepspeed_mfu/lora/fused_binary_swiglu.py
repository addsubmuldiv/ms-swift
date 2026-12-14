"""Fuse separate gate/up activations without materializing a concatenated tensor."""
import os
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['N'])
def _binary_swiglu_fwd(G, U, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    for block in range(pid, tl.cdiv(N, BLOCK), stride):
        idx = block * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(G + idx, idx < N, other=0).to(tl.float32)
        u = tl.load(U + idx, idx < N, other=0).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-g))
        tl.store(Y + idx, g * s * u, idx < N)


@triton.jit(do_not_specialize=['N'])
def _binary_swiglu_bwd(G, U, DY, DG, DU, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    for block in range(pid, tl.cdiv(N, BLOCK), stride):
        idx = block * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(G + idx, idx < N, other=0).to(tl.float32)
        u = tl.load(U + idx, idx < N, other=0).to(tl.float32)
        dy = tl.load(DY + idx, idx < N, other=0).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-g))
        tl.store(DG + idx, dy * u * s * (1.0 + g * (1.0 - s)), idx < N)
        tl.store(DU + idx, dy * g * s, idx < N)


class BinarySwiGLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, gate, up):
        assert gate.shape == up.shape and gate.is_contiguous() and up.is_contiguous()
        assert gate.dtype == up.dtype
        y = torch.empty_like(gate)
        block = int(os.environ.get('SWIFT_SWIGLU_BLOCK', '4096'))
        grid = min(triton.cdiv(gate.numel(), block), int(os.environ.get('SWIFT_SWIGLU_GRID', '64')))
        _binary_swiglu_fwd[(grid, )](gate, up, y, gate.numel(), block)
        ctx.save_for_backward(gate, up)
        ctx.block = block
        ctx.grid = grid
        return y

    @staticmethod
    def backward(ctx, dy):
        gate, up = ctx.saved_tensors
        dy = dy.contiguous()
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        _binary_swiglu_bwd[(ctx.grid, )](gate, up, dy, dg, du, gate.numel(), ctx.block)
        return dg, du


def binary_swiglu(gate, up):
    return BinarySwiGLU.apply(gate, up)


if os.environ.get('SWIFT_FUSED_BINARY_SWIGLU') == '1':
    import types

    from swift.callbacks import TrainerCallback, callbacks_map
    from swift.utils import get_logger
    logger = get_logger()

    class BinarySwiGLUCallback(TrainerCallback):

        def on_train_begin(self, args, state, control, **kwargs):
            model = self.trainer.accelerator.unwrap_model(self.trainer.model)
            if hasattr(model, 'get_base_model'):
                model = model.get_base_model()
            self.saved = []
            for block in model.model.language_model.layers:
                mlp = block.mlp
                self.saved.append((mlp, mlp.forward))

                def forward(mod, hidden):
                    return mod.down_proj(binary_swiglu(mod.gate_proj(hidden), mod.up_proj(hidden)))

                mlp.forward = types.MethodType(forward, mlp)
            logger.info(f'Binary SwiGLU Triton fusion enabled for {len(self.saved)} text blocks')

        def on_train_end(self, args, state, control, **kwargs):
            for mod, forward in self.saved:
                mod.forward = forward

    callbacks_map['binary_swiglu'] = BinarySwiGLUCallback
