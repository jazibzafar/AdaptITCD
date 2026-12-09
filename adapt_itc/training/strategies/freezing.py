"""Freezing utilities. They work on any ``nn.Module``; pass the submodule to (un)freeze directly."""

import torch
from torch import nn
from torchvision.ops.misc import FrozenBatchNorm2d


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad = flag


def freeze(module: nn.Module) -> None:
    set_requires_grad(module, False)


def unfreeze(module: nn.Module) -> None:
    set_requires_grad(module, True)


def freeze_batchnorm(module: nn.Module) -> list[str]:
    """Replace every ``nn.BatchNorm2d`` under ``module`` with ``FrozenBatchNorm2d``, in place.

    ``requires_grad=False`` does not stop BN from updating its running stats in train mode;
    this does. Affine weight/bias become buffers, so state-dict keys are unchanged (only
    ``num_batches_tracked`` goes away, and ``FrozenBatchNorm2d`` ignores it on load).
    Returns the dotted names (relative to ``module``) of the converted layers.
    """
    targets = [
        (name, m) for name, m in module.named_modules() if isinstance(m, nn.BatchNorm2d)
    ]
    for name, bn in targets:
        if not (bn.affine and bn.track_running_stats):
            raise ValueError(
                f"Cannot freeze {name}: needs affine=True and running stats"
            )
        frozen = FrozenBatchNorm2d(bn.num_features, eps=bn.eps).to(bn.weight.device)
        with torch.no_grad():
            frozen.weight.copy_(bn.weight)
            frozen.bias.copy_(bn.bias)
            frozen.running_mean.copy_(bn.running_mean)
            frozen.running_var.copy_(bn.running_var)
        parent_name, _, child = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, child, frozen)
    return [name for name, _ in targets]


def count_parameters(model: nn.Module) -> dict[str, float]:
    """Total / trainable / frozen parameter counts (shared parameters counted once)."""
    total = trainable = 0
    for p in model.parameters():  # .parameters() de-duplicates shared tensors
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "pct_trainable": round(100.0 * trainable / total, 4) if total else 0.0,
    }


def trainable_parameter_names(model: nn.Module):
    return sorted(n for n, p in model.named_parameters() if p.requires_grad)
