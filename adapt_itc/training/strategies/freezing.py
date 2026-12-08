"""Freezing utilities. They work on any ``nn.Module``; pass the submodule to (un)freeze directly."""
from typing import Dict

from torch import nn


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad = flag


def freeze(module: nn.Module) -> None:
    set_requires_grad(module, False)


def unfreeze(module: nn.Module) -> None:
    set_requires_grad(module, True)


def count_parameters(model: nn.Module) -> Dict[str, float]:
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
