"""Every MaskRCNNCfg field reaches the built model (no torchvision default decides silently)."""

import dataclasses

import pytest
from conftest import make_cfg

from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.io.config import MaskRCNNCfg
from adapt_itc.models.archs import ARCHS

# Non-default value per field, and where it must show up in the built torchvision MaskRCNN.
CHECKS = {
    "img_size": (
        320,
        lambda m: (m.transform.min_size, m.transform.max_size) == ((320,), 320),
    ),
    "neck.out_channels": (128, lambda m: m.backbone.out_channels == 128),
    "rpn.anchor_sizes": (
        [[16, 20], [32, 40], [64, 80], [128, 160]],
        lambda m: (
            m.rpn.anchor_generator.sizes == ((16, 20), (32, 40), (64, 80), (128, 160))
        ),
    ),
    "rpn.aspect_ratios": (
        [1.0, 2.0],
        lambda m: m.rpn.anchor_generator.aspect_ratios == ((1.0, 2.0),) * 4,
    ),
    "rpn.nms_thresh": (0.6, lambda m: m.rpn.nms_thresh == 0.6),
    "rpn.fg_iou_thresh": (0.8, lambda m: m.rpn.proposal_matcher.high_threshold == 0.8),
    "rpn.bg_iou_thresh": (0.2, lambda m: m.rpn.proposal_matcher.low_threshold == 0.2),
    "rpn.batch_size_per_image": (
        128,
        lambda m: m.rpn.fg_bg_sampler.batch_size_per_image == 128,
    ),
    "rpn.positive_fraction": (
        0.4,
        lambda m: m.rpn.fg_bg_sampler.positive_fraction == 0.4,
    ),
    "rpn.pre_nms_top_n_train": (
        1500,
        lambda m: m.rpn._pre_nms_top_n["training"] == 1500,
    ),
    "rpn.pre_nms_top_n_test": (900, lambda m: m.rpn._pre_nms_top_n["testing"] == 900),
    "rpn.post_nms_top_n_train": (
        1400,
        lambda m: m.rpn._post_nms_top_n["training"] == 1400,
    ),
    "rpn.post_nms_top_n_test": (800, lambda m: m.rpn._post_nms_top_n["testing"] == 800),
    "rpn.score_thresh": (0.01, lambda m: m.rpn.score_thresh == 0.01),
    "roi_heads.score_thresh": (0.2, lambda m: m.roi_heads.score_thresh == 0.2),
    "roi_heads.nms_thresh": (0.4, lambda m: m.roi_heads.nms_thresh == 0.4),
    "roi_heads.detections_per_img": (
        99,
        lambda m: m.roi_heads.detections_per_img == 99,
    ),
    "roi_heads.fg_iou_thresh": (
        0.6,
        lambda m: m.roi_heads.proposal_matcher.high_threshold == 0.6,
    ),
    "roi_heads.bg_iou_thresh": (
        0.4,
        lambda m: m.roi_heads.proposal_matcher.low_threshold == 0.4,
    ),
    "roi_heads.batch_size_per_image": (
        256,
        lambda m: m.roi_heads.fg_bg_sampler.batch_size_per_image == 256,
    ),
    "roi_heads.positive_fraction": (
        0.3,
        lambda m: m.roi_heads.fg_bg_sampler.positive_fraction == 0.3,
    ),
}
# Fields consumed elsewhere, with the test that covers them.
ELSEWHERE = {
    "arch": "test_config.py (dispatch)",
    "backbone.name": "test_task_model.py",
    "backbone.weights": "test_weights.py",
    "roi_heads.mask_threshold": "test_mask_threshold_reaches_the_engine below",
}


def _leaf_fields(cls, prefix=""):
    for f in dataclasses.fields(cls):
        if dataclasses.is_dataclass(f.type):
            yield from _leaf_fields(f.type, f"{prefix}{f.name}.")
        else:
            yield f"{prefix}{f.name}"


def test_every_field_is_checked():
    fields = set(_leaf_fields(MaskRCNNCfg))
    assert fields == set(CHECKS) | set(ELSEWHERE), (
        "a MaskRCNNCfg field was added or removed: pass it to torchvision in build_mask_rcnn "
        "and add it to CHECKS (or ELSEWHERE)"
    )


def _model_with(key, value):
    section, _, name = key.rpartition(".")
    model = {"img_size": 256}
    if section:
        model[section] = {name: value}
    else:
        model[name] = value
    cfg = make_cfg(
        "resnet50",
        "full",
        model={
            **model,
            "arch": "maskrcnn",
            "backbone": {"name": "resnet50", "weights": None},
        },
    )
    built, _ = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, None)
    return built


@pytest.mark.parametrize("key", sorted(CHECKS))
def test_field_reaches_torchvision(key):
    value, check = CHECKS[key]
    assert check(_model_with(key, value)), key


def test_mask_threshold_reaches_the_engine():
    from adapt_itc.training.engines import InstanceSegEngine

    cfg = make_cfg("resnet50", "frozen", model={
        "arch": "maskrcnn", "backbone": {"name": "resnet50", "weights": None},
        "img_size": 256, "roi_heads": {"mask_threshold": 0.3},
    })  # fmt: skip
    model, spec = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, None)
    engine = InstanceSegEngine(model, spec, cfg.model, cfg.optim, cfg.adaptation)
    assert engine.mask_threshold == 0.3
