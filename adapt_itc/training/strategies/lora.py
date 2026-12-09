"""Thin PEFT LoRA wrapper that works on any ``nn.Module`` (no ``PeftModel`` wrapping)."""

import re
from collections.abc import Iterable

from peft import LoraConfig, inject_adapter_in_model
from torch import nn


def scoped_target_regex(target_modules: Iterable[str], scope_prefix: str) -> str:
    """Regex matching modules whose name ends in one of ``target_modules`` and lies under ``scope_prefix``.

    Keeps identically named layers outside the scope (FPN, heads) from being adapted.
    """
    names = "|".join(re.escape(t) for t in target_modules)
    prefix = re.escape(scope_prefix.rstrip("."))
    return rf"{prefix}\.(?:.*\.)?(?:{names})"


def apply_lora(
    model: nn.Module,
    target_modules: Iterable[str],
    rank: int,
    alpha: float,
    dropout: float,
    scope_prefix: str = "backbone.body",
) -> list[str]:
    """Inject LoRA adapters in place and return the names of the adapted modules.

    Note: PEFT's injection marks only the adapter parameters as trainable (everything else is frozen);
    callers decide trainability of the remaining modules afterwards.
    """
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=scoped_target_regex(target_modules, scope_prefix),
    )
    inject_adapter_in_model(config, model)
    adapted = sorted(
        {
            name.rsplit(".lora_A", 1)[0]
            for name, _ in model.named_modules()
            if name.endswith(".lora_A")
        }
    )
    if not adapted:
        raise RuntimeError(
            f"LoRA matched no modules for targets {list(target_modules)} under {scope_prefix!r}"
        )
    return adapted


def is_lora_param(name: str) -> bool:
    return "lora_" in name
