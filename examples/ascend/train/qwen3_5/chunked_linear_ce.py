# Copyright (c) ModelScope Contributors. All rights reserved.
"""Experimental bounded-memory projection + CE for BF16 Qwen3.5 full SFT.

Keep the ordinary lm_head module call (including ZeRO-3 hooks). Compute the
head's two gradients during the forward in token tiles, and store only the
final BF16 gradients. No full logits/gradient tensor and no extra head GEMM.
The model-aware MFU estimator already counts the original logits_to_keep
projection; neither selected positions nor effective model FLOPs change.
"""
import functools
import os
import torch
import torch.nn.functional as F
import types


class _ChunkedLinearCE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_size):
        features = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        targets = targets.reshape(-1).to(device=hidden.device, dtype=torch.long)
        if features.size(0) != targets.size(0):
            raise ValueError('Head positions and shifted labels must match')
        denom = (targets != -100).sum().float()
        loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        dx = torch.empty_like(features)
        dw = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        preds = torch.empty_like(targets)
        for start in range(0, features.size(0), chunk_size):
            stop = min(start + chunk_size, features.size(0))
            x = features[start:stop]
            y = targets[start:stop]
            valid = y != -100
            safe_y = y.masked_fill(~valid, 0)
            logits = F.linear(x, weight)
            preds[start:stop] = logits.argmax(-1)
            log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
            del logits
            loss -= log_probs.gather(1, safe_y[:, None]).squeeze(1).masked_fill(~valid, 0).sum()
            log_probs.exp_()
            log_probs.scatter_add_(1, safe_y[:, None], -valid.float()[:, None])
            log_probs.mul_(valid.float()[:, None]).div_(denom)
            grad = log_probs.to(weight.dtype)
            del log_probs
            dx[start:stop].copy_(grad @ weight)
            # Each BF16 GEMM has FP32 internal accumulation, then accumulates
            # tile results in FP32 across tokens. Final gradient matches the
            # parameter's BF16 dtype.
            dw.add_((grad.t().contiguous() @ x).float())
        ctx.save_for_backward(dx.reshape_as(hidden), dw.to(weight.dtype))
        ctx.mark_non_differentiable(preds)
        return loss / denom, preds

    @staticmethod
    def backward(ctx, grad_loss, _grad_preds):
        dx, dw = ctx.saved_tensors
        return dx * grad_loss.to(dx.dtype), dw * grad_loss.to(dw.dtype), None, None


def chunked_linear_ce(hidden, weight, labels, chunk_size=1024):
    return _ChunkedLinearCE.apply(hidden, weight, labels, chunk_size)


def _install():
    from transformers.modeling_utils import slice_logits_to_keep
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (Qwen3_5MoeCausalLMOutputWithPast,
                                                                      Qwen3_5MoeForConditionalGeneration)

    from swift.metrics.acc import compute_acc
    from swift.trainers.seq2seq_trainer import Seq2SeqTrainer

    model_cls = Qwen3_5MoeForConditionalGeneration
    original_forward = model_cls.forward

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        labels = kwargs.get('labels')
        router = kwargs.get('output_router_logits', self.config.text_config.output_router_logits)
        if not self.training or labels is None or args or router:
            return original_forward(self, *args, **kwargs)
        if kwargs.get('shift_labels') is not None or kwargs.get('num_items_in_batch') is not None:
            raise ValueError('Experimental fused head expects SWIFT template loss normalization')
        model_kwargs = dict(kwargs)
        model_kwargs.pop('labels')
        keep = model_kwargs.pop('logits_to_keep', 0)
        model_kwargs.pop('return_dict', None)
        model_kwargs['output_router_logits'] = False
        outputs = self.model(**model_kwargs)
        hidden = slice_logits_to_keep(outputs[0], keep)
        targets = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
        head = self.lm_head
        if not getattr(head, '_swift_chunked_linear_ce', False):
            old_head = head.forward

            def head_forward(mod, h, shifted=None):
                if shifted is None:
                    return old_head(h)
                return chunked_linear_ce(h, mod.weight, shifted,
                                         int(os.environ.get('SWIFT_LINEAR_CE_CHUNK_SIZE', '1024')))

            head.forward = types.MethodType(head_forward, head)
            head._swift_chunked_linear_ce = True
        loss, predictions = head(hidden, targets)
        result = Qwen3_5MoeCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
            router_logits=outputs.router_logits)
        result._swift_token_predictions = predictions.reshape_as(labels)
        return result

    model_cls.forward = forward
    original_loss = Seq2SeqTrainer.compute_loss

    @functools.wraps(original_loss)
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get('labels')
        loss, outputs = original_loss(self, model, inputs, True, num_items_in_batch)
        predictions = getattr(outputs, '_swift_token_predictions', None)
        if predictions is not None:
            if self.args.acc_strategy != 'token' or self.template.sequence_parallel_size != 1:
                raise ValueError('Experimental fused head supports token accuracy and no SP only')
            metrics = compute_acc(
                predictions, labels, acc_strategy='token', is_encoder_decoder=self.template.is_encoder_decoder)
            mode = 'train' if self.model.training else 'eval'
            for key, value in metrics.items():
                self.custom_metrics[mode][key].update(value)
        return (loss, outputs) if return_outputs else loss

    Seq2SeqTrainer.compute_loss = compute_loss
    print('[qwen35] using experimental chunked linear+CE head', flush=True)


if os.environ.get('SWIFT_CHUNKED_LINEAR_CE') == '1':
    _install()
