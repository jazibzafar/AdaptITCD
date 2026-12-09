"""Adaptation strategies applied to an already-built model, before the optimizer is created.

| method | backbone body                               | neck / RPN / heads | optimizer            |
|--------|---------------------------------------------|--------------------|----------------------|
| full   | trainable, layer-wise LR decay (LLRD)*      | trainable          | LLRD AdamW           |
| frozen | frozen, BatchNorm -> FrozenBatchNorm2d      | trainable          | decay/no-decay AdamW |
| lora   | base frozen (BN too), LoRA adapters trained | trainable          | decay/no-decay AdamW |

* BatchNorm in the body is frozen (FrozenBatchNorm2d) for every method when the backbone is
  pretrained, as in torchvision's detection models: batches of a few images give noisy BN
  statistics. A from-scratch ``full`` body keeps trainable BN, since a frozen BN at init is a no-op.
"""

from typing import Any

from torch import nn

from adapt_itc.models.backbones.registry import BackboneSpec
from adapt_itc.training.strategies.freezing import (
    freeze,
    freeze_batchnorm,
    set_requires_grad,
    unfreeze,
)
from adapt_itc.training.strategies.lora import apply_lora, is_lora_param
from adapt_itc.utils.misc import count_parameters


def _get_module(model: nn.Module, dotted: str) -> nn.Module:
    return model.get_submodule(dotted.rstrip("."))


def is_pretrained_backbone(model_cfg) -> bool:
    backbone = model_cfg["backbone"]
    return bool(backbone.get("pretrained") or backbone.get("checkpoint"))


def apply_adaptation(
    model: nn.Module,
    adaptation_cfg,
    spec: BackboneSpec,
    *,
    pretrained_backbone: bool,
    body_prefix: str = "backbone.body",
) -> dict[str, Any]:
    """Set trainability (and inject LoRA) in place. Returns a summary for the run metadata.

    ``pretrained_backbone`` comes from the config (``is_pretrained_backbone``), not from whether
    weights were loaded, so prediction rebuilds the same module types as training.
    """
    method = adaptation_cfg["method"]
    body = _get_module(model, body_prefix)
    summary: dict[str, Any] = {"method": method}

    if method == "full":
        unfreeze(model)
    elif method == "frozen":
        unfreeze(model)
        freeze(body)
    elif method == "lora":
        lora_cfg = adaptation_cfg.get("lora") or {}
        targets = lora_cfg.get("target_modules") or list(spec.lora_targets)
        adapted = apply_lora(
            model,
            target_modules=targets,
            rank=lora_cfg.get("rank", 16),
            alpha=lora_cfg.get("alpha", 32),
            dropout=lora_cfg.get("dropout", 0.05),
            scope_prefix=body_prefix,
        )
        # PEFT froze everything except adapters: re-enable everything outside the body,
        # and inside the body keep only the adapter weights trainable.
        unfreeze(model)
        for name, p in body.named_parameters():
            p.requires_grad = is_lora_param(name)
        summary["lora"] = {
            "target_modules": list(targets),
            "rank": lora_cfg.get("rank", 16),
            "alpha": lora_cfg.get("alpha", 32),
            "dropout": lora_cfg.get("dropout", 0.05),
            "adapted_modules": adapted,
            "num_adapted_modules": len(adapted),
        }
    else:
        raise ValueError(f"Unknown adaptation method: {method!r}")

    if method != "full" or pretrained_backbone:
        summary["frozen_batchnorm"] = len(freeze_batchnorm(body))
    else:
        summary["frozen_batchnorm"] = 0

    summary["parameters"] = count_parameters(model)
    summary["body_parameters"] = count_parameters(body)
    return summary


__all__ = [
    "apply_adaptation",
    "apply_lora",
    "count_parameters",
    "freeze",
    "freeze_batchnorm",
    "is_pretrained_backbone",
    "set_requires_grad",
    "unfreeze",
]
