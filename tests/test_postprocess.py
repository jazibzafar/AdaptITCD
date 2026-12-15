"""Offline post-processing helpers (inference/postprocess.py, utils/coco_tools.py)."""

import numpy as np
import torch

from adapt_itc.inference.postprocess import coco_polygon_to_mask, collect_preds
from adapt_itc.utils.coco_tools import mask_to_polygons


def _square_mask(h=32, w=32, y=4, x=6, size=10):
    m = np.zeros((h, w), dtype=np.uint8)
    m[y : y + size, x : x + size] = 1
    return m


def test_mask_to_polygons_roundtrip():
    mask = _square_mask()
    polys = mask_to_polygons(mask)
    assert len(polys) == 1 and len(polys[0]) >= 6
    back = coco_polygon_to_mask(polys, *mask.shape)
    # polygon through pixel centres loses at most the outer half-pixel ring
    inter = np.logical_and(back, mask).sum()
    assert (
        inter / mask.sum() > 0.6 and not np.logical_and(back, ~mask.astype(bool)).any()
    )


def _output(labels, scores):
    n = len(labels)
    mask = torch.from_numpy(_square_mask()).float()[None]
    return {
        "boxes": torch.tensor([[6.0, 4.0, 16.0, 14.0]] * n),
        "labels": torch.tensor(labels),
        "scores": torch.tensor(scores),
        "masks": mask.expand(n, 1, *mask.shape[-2:]).clone(),
    }


def test_collect_preds_covers_whole_batch_and_filters():
    outputs = [
        _output([2, 2], [0.9, 0.1]),
        _output([1, 2], [0.9, 0.8]),
        _output([], []),
    ]
    preds = collect_preds(outputs, score_threshold=0.5)
    assert [p["num_detections"] for p in preds] == [
        1,
        1,
        0,
    ]  # low score / treegroup dropped
    assert preds[1]["annotations"][0]["label"] == 2
    kept = collect_preds(outputs, score_threshold=0.5, filter_tree_groups=False)
    assert [p["num_detections"] for p in kept] == [1, 2, 0]


def test_histogram_match_float_keeps_scale_and_exclusions():
    from adapt_itc.inference.postprocess import match_rgb_histogram_with_exclusions

    rng = np.random.default_rng(0)
    img_u8 = rng.integers(20, 120, size=(16, 16, 3), dtype=np.uint8)
    img_u8[0, 0] = 255  # e.g. a no-data pixel to exclude
    ref_hist = np.tile(np.r_[np.zeros(128), np.ones(128)], 3)  # bright reference

    out_u8 = match_rgb_histogram_with_exclusions(img_u8, ref_hist, [0, 255])
    assert out_u8.dtype == np.uint8 and out_u8[1:].min() >= 127
    assert (out_u8[0, 0] == 255).all()

    img_f = img_u8.astype(np.float32) / 255
    out_f = match_rgb_histogram_with_exclusions(img_f, ref_hist, [0, 1])
    assert out_f.dtype == np.float32 and out_f.min() >= 0.0 and out_f.max() <= 1.0
    assert (out_f[0, 0] == 1.0).all()  # excluded on the input's own scale
    # same matching as the uint8 path, up to the final uint8 truncation
    assert np.abs(out_f * 255 - out_u8).max() < 1.0
