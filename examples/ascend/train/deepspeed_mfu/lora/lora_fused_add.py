"""Use a single alpha-add for vanilla LoRA's base + scale * delta."""
import torch
import types

from swift.callbacks import TrainerCallback, callbacks_map
from swift.utils import get_logger

logger = get_logger()


class LoraFusedAddCallback(TrainerCallback):

    def on_train_begin(self, args, state, control, **kwargs):
        from peft.tuners.lora.layer import Linear
        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        self.saved = []
        for module in model.modules():
            if not isinstance(module, Linear):
                continue
            original = module.forward

            def factory(old):

                def forward(mod, x, *args, **kwargs):
                    active = mod.active_adapters
                    if (args or kwargs or mod.disable_adapters or mod.merged or len(active) != 1
                            or active[0] not in mod.lora_A or active[0] in mod.lora_variant):
                        return old(x, *args, **kwargs)
                    name = active[0]
                    mod._check_forward_args(x)
                    result = mod.base_layer(x)
                    a, b = mod.lora_A[name], mod.lora_B[name]
                    inp = mod._cast_input_dtype(x, a.weight.dtype)
                    delta = b(a(mod.lora_dropout[name](inp)))
                    return torch.add(result, delta, alpha=float(mod.scaling[name])).to(result.dtype)

                return forward

            self.saved.append((module, original))
            module.forward = types.MethodType(factory(original), module)
        if not self.saved:
            raise ValueError('No vanilla LoRA Linear modules found')
        p = next(iter(self.saved[0][0].lora_A.values())).weight
        logger.info(f'LoRA fused alpha-add enabled on {len(self.saved)} Linear modules, adapter dtype={p.dtype}')

    def on_train_end(self, args, state, control, **kwargs):
        for mod, old in self.saved:
            mod.forward = old


callbacks_map['lora_fused_add'] = LoraFusedAddCallback
