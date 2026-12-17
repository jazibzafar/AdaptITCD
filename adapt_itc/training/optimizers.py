"""Optimizer and LR schedule construction from config."""

import math

from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from adapt_itc.io.config import AdaptationCfg, OptimCfg
from adapt_itc.models.backbones.registry import BackboneSpec
from adapt_itc.training.strategies.layer_decay import (
    build_layer_decay_param_groups,
    build_simple_param_groups,
    describe_param_groups,
)


def build_param_groups(
    model: nn.Module,
    optim: OptimCfg,
    adaptation: AdaptationCfg,
    spec: BackboneSpec,
    backbone_prefix: str = "backbone.body.",
):
    """Returns (param_groups, {param_name: (lr, weight_decay)})."""
    method = adaptation.method
    if method == "full":
        return build_layer_decay_param_groups(
            model,
            base_lr=optim.lr,
            weight_decay=optim.weight_decay,
            layer_decay=adaptation.layer_decay,
            num_layers=adaptation.llrd_num_layers,
            layer_id_fn=spec.layer_id_fn,
            backbone_prefix=backbone_prefix,
        )
    if method in ("frozen", "lora"):
        return build_simple_param_groups(
            model, lr=optim.lr, weight_decay=optim.weight_decay
        )
    raise ValueError(f"Unknown adaptation method: {method!r}")


def build_optimizer(
    model: nn.Module,
    optim: OptimCfg,
    adaptation: AdaptationCfg,
    spec: BackboneSpec,
    verbose: bool = True,
) -> AdamW:
    """AdamW over the method's param groups; betas/eps are PyTorch's defaults."""
    groups, _ = build_param_groups(model, optim, adaptation, spec)
    groups = [g for g in groups if g["params"]]
    if verbose:
        print(describe_param_groups(groups))
    return AdamW(groups)


def warmup_cosine(optimizer, total_steps: int, warmup_frac: float) -> LambdaLR:
    """Linear warmup for ``warmup_frac`` of the steps, then cosine decay to 0. Step per batch."""
    # epsilon guards against float error (e.g. 0.1 * 70); matches the old int(total_steps / 10) for 0.1
    warmup_steps = int(total_steps * warmup_frac + 1e-9)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)
