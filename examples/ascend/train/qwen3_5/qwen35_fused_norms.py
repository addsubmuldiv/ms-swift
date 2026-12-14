# Copyright (c) ModelScope Contributors. All rights reserved.
"""Experimental FLA normalization kernels for Qwen3.5 AscendC GDN."""
import ascendc_gdn
import os
import torch
from fla.modules.norm.fused_norm_gate import rms_norm_gated
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNormGated

if os.environ.get('SWIFT_QWEN35_FUSED_NORMS') == '1':
    old_l2_fwd = ascendc_gdn._l2norm_fwd
    old_l2_bwd = ascendc_gdn._l2norm_bwd
    old_gated = Qwen3_5MoeRMSNormGated.forward

    def fused_l2_fwd(x, dim=-1, eps=1e-6):
        if x.device.type != 'npu' or dim != -1:
            return old_l2_fwd(x, dim, eps)
        y, rstd = l2norm_fwd(x.contiguous(), eps=eps)
        return y, rstd.unsqueeze(-1)

    def fused_l2_bwd(y, rstd, dy, dim=-1):
        if y.device.type != 'npu' or dim != -1:
            return old_l2_bwd(y, rstd, dy, dim)
        return l2norm_bwd(y.contiguous(), rstd.squeeze(-1).contiguous(), dy.contiguous())

    def fused_gated(self, hidden_states, gate):
        if hidden_states.device.type != 'npu' or self.activation != 'silu':
            return old_gated(self, hidden_states, gate)
        return rms_norm_gated(hidden_states, gate, self.weight, None, activation='swish', eps=self.variance_epsilon)

    ascendc_gdn._l2norm_fwd = fused_l2_fwd
    ascendc_gdn._l2norm_bwd = fused_l2_bwd
    Qwen3_5MoeRMSNormGated.forward = fused_gated
    print('[qwen35] FLA fused L2Norm and gated RMSNorm enabled', flush=True)
