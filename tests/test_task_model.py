"""Smoke test of the TaskModel contract: one train and one eval forward per backbone and method."""

import pytest
import torch
from conftest import ARCHS, METHODS, make_cfg, synthetic_batch

from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.models.archs import ARCHS as ARCH_BUILDERS
from adapt_itc.training.strategies import apply_adaptation

CASES = [
    pytest.param(a, m, marks=pytest.mark.slow) if a != "resnet50" else (a, m)
    for a in ARCHS
    for m in METHODS
]


@pytest.mark.parametrize("arch,method", CASES)
def test_train_and_eval_forward(arch, method):
    cfg = make_cfg(arch, method)
    model, spec = ARCH_BUILDERS[cfg.model.arch](cfg.model, NUM_CLASSES, None)
    apply_adaptation(model, cfg.adaptation, spec, pretrained_backbone=False)
    images, targets = synthetic_batch()

    model.train()
    losses = model(images, targets)
    assert {
        "loss_classifier",
        "loss_box_reg",
        "loss_mask",
        "loss_objectness",
        "loss_rpn_box_reg",
    } <= set(losses)
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    # Every trainable parameter must get a gradient: catches adapters that the forward
    # bypasses (Swin LoRA once did) and unused modules (DDP needs find_unused_parameters).
    no_grad = [
        n for n, p in model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not no_grad, no_grad[:10]
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)

    model.eval()
    with torch.no_grad():
        outputs = model(images)
    assert len(outputs) == len(images)
    for out, img in zip(outputs, images):
        assert set(out) == {"boxes", "labels", "scores", "masks"}
        n = out["boxes"].shape[0]
        assert out["masks"].shape == (n, 1, *img.shape[-2:])
