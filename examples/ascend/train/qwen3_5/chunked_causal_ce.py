# Copyright (c) ModelScope Contributors. All rights reserved.
"""Experimental memory-bounded, FP32 causal CE on BF16 logits. No data changes."""
import os
import torch
import torch.nn.functional as F
from transformers.loss import loss_utils


class _ChunkedCrossEntropy(torch.autograd.Function):

    @staticmethod
    def forward(ctx, logits, targets, denominator, ignore_index, chunk_size):
        ctx.save_for_backward(logits, targets, denominator)
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        loss = torch.zeros((), dtype=torch.float32, device=logits.device)
        for start in range(0, logits.size(0), chunk_size):
            stop = min(start + chunk_size, logits.size(0))
            loss += F.cross_entropy(
                logits[start:stop].float(), targets[start:stop], ignore_index=ignore_index, reduction='sum')
        return loss / denominator

    @staticmethod
    def backward(ctx, grad_output):
        logits, targets, denominator = ctx.saved_tensors
        grad = torch.empty_like(logits)
        scale = grad_output.float() / denominator
        for start in range(0, logits.size(0), ctx.chunk_size):
            stop = min(start + ctx.chunk_size, logits.size(0))
            labels = targets[start:stop]
            valid = labels != ctx.ignore_index
            safe_labels = labels.masked_fill(~valid, 0)
            probs = torch.softmax(logits[start:stop].float(), dim=-1)
            # Subtract the one-hot target without creating a full-vocabulary tensor.
            probs.scatter_add_(1, safe_labels[:, None], -valid.float()[:, None])
            probs.mul_(valid.float()[:, None]).mul_(scale)
            grad[start:stop].copy_(probs.to(logits.dtype))
        return grad, None, None, None, None


def chunked_causal_lm_loss(logits,
                           labels,
                           vocab_size,
                           num_items_in_batch=None,
                           ignore_index=-100,
                           shift_labels=None,
                           **kwargs):
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    logits = logits.reshape(-1, vocab_size)
    targets = shift_labels.reshape(-1).to(logits.device)
    if num_items_in_batch is None:
        denominator = (targets != ignore_index).sum().float()
    else:
        denominator = torch.as_tensor(num_items_in_batch, dtype=torch.float32, device=logits.device)
    return _ChunkedCrossEntropy.apply(logits, targets, denominator, ignore_index,
                                      int(os.environ.get('SWIFT_CE_CHUNK_SIZE', '256')))


if os.environ.get('SWIFT_CHUNKED_CE') == '1':
    loss_utils.LOSS_MAPPING['ForCausalLM'] = chunked_causal_lm_loss
    loss_utils.LOSS_MAPPING['ForConditionalGeneration'] = chunked_causal_lm_loss
