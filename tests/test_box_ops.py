"""Chunked RPN box IoU: identical to torchvision's box_iou, and used by the built Mask R-CNN."""

import functools

import torch
from conftest import make_cfg
from torchvision.ops import box_iou

from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.models.archs import ARCHS
from adapt_itc.models.integrations.torchvision.box_ops import chunked_box_iou


def _boxes(n, seed):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g) * 200
    wh = torch.rand(n, 2, generator=g) * 60
    wh[:3] = 0  # zero-area boxes: box_iou gives NaN against each other, kept as is
    return torch.cat([xy, xy + wh], dim=1)


def test_chunked_box_iou_equals_box_iou():
    gt, anchors = _boxes(17, 0), _boxes(1000, 1)
    expected = box_iou(gt, anchors)
    for chunk in (1, 7, 999, 1000, 5000):
        got = chunked_box_iou(gt, anchors, chunk_size=chunk)
        torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)


def test_rpn_uses_it_and_matches_like_torchvision():
    model, _ = ARCHS["maskrcnn"](make_cfg("resnet50").model, NUM_CLASSES, None)
    rpn = model.rpn
    assert rpn.box_similarity is chunked_box_iou
    anchors = [_boxes(5000, 2)[3:]]  # no zero-area anchors, as real anchors
    targets = [{"boxes": _boxes(40, 3)[3:] + 1}]
    rpn.box_similarity = functools.partial(chunked_box_iou, chunk_size=777)
    labels, matched = rpn.assign_targets_to_anchors(anchors, targets)
    rpn.box_similarity = box_iou
    want_labels, want_matched = rpn.assign_targets_to_anchors(anchors, targets)
    assert torch.equal(labels[0], want_labels[0])
    assert torch.equal(matched[0], want_matched[0])
    assert (labels[0] == 1).any()  # the comparison covers real positives
