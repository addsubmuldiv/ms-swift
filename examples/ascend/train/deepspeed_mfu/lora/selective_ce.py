"""Recompute only memory-heavy softmax in token chunks; retain BF16 logits.
Do not recompute the vocabulary projection or change targets/loss normalization.
"""
import os
import torch
import torch.nn.functional as F

from swift.callbacks import TrainerCallback, callbacks_map
from swift.utils import get_logger

logger = get_logger()


class _RecomputeCE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, logits, targets, denom, chunk_size, ignore_index):
        x = logits.reshape(-1, logits.size(-1))
        y = targets.reshape(-1)
        loss = torch.zeros((), dtype=torch.float32, device=x.device)
        for i in range(0, len(y), chunk_size):
            loss.add_(
                F.cross_entropy(
                    x[i:i + chunk_size].float(), y[i:i + chunk_size], reduction='sum', ignore_index=ignore_index))
        ctx.save_for_backward(logits, y, denom)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        return loss / denom

    @staticmethod
    def backward(ctx, grad_loss):
        logits, y, denom = ctx.saved_tensors
        x = logits.reshape(-1, logits.size(-1))
        dx = torch.empty_like(x)
        factor = grad_loss.float() / denom
        for i in range(0, len(y), ctx.chunk_size):
            end = min(i + ctx.chunk_size, len(y))
            target = y[i:end]
            valid = target != ctx.ignore_index
            index = target.masked_fill(~valid, 0)
            prob = F.softmax(x[i:end].float(), dim=-1)
            prob.scatter_add_(1, index[:, None], -valid.float()[:, None])
            prob.mul_(valid.float()[:, None]).mul_(factor)
            dx[i:end].copy_(prob.to(x.dtype))
        return dx.reshape_as(logits), None, None, None, None


def selective_causal_ce(logits,
                        labels,
                        vocab_size,
                        num_items_in_batch=None,
                        ignore_index=-100,
                        shift_labels=None,
                        **kwargs):
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    y = shift_labels.reshape(-1).to(logits.device)
    if logits.size(-1) != vocab_size or logits.numel() // vocab_size != y.numel():
        raise ValueError('Selective CE: mismatched logits and targets')
    denom = (y != ignore_index).sum().float() if num_items_in_batch is None else torch.as_tensor(
        num_items_in_batch, device=logits.device, dtype=torch.float32)
    return _RecomputeCE.apply(logits, y, denom, int(os.environ.get('SWIFT_SELECTIVE_CE_CHUNK', '1024')), ignore_index)


class SelectiveCECallback(TrainerCallback):

    def on_train_begin(self, args, state, control, **kwargs):
        self.model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        if hasattr(self.model, 'get_base_model'):
            self.model = self.model.get_base_model()
        self.original = self.model.loss_function
        self.model.loss_function = selective_causal_ce
        logger.info('Selective CE: BF16 logits retained, chunked FP32 softmax recomputed in backward')

    def on_train_end(self, args, state, control, **kwargs):
        self.model.loss_function = self.original


callbacks_map['selective_ce'] = SelectiveCECallback
