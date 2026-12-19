"""scripts/hparams/anchor_stats.py: anchor IoU matches torchvision's anchors; report end to end."""

import json

import numpy as np
import torch
import yaml
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import box_iou

from scripts.hparams import anchor_stats

SIZES = (
    (8,),
    (12, 16),
    (32,),
    (64, 90),
)  # torchvision allows a different count per level
RATIOS = (0.5, 1.0, 2.0)
IMG = 128


def _random_boxes(n, rng):
    xy = rng.uniform(-4, IMG, (n, 2))
    wh = rng.uniform(1, 90, (n, 2))
    return np.concatenate([xy, np.minimum(xy + wh, IMG + 4)], axis=1)


def test_best_anchor_iou_matches_all_torchvision_anchors():
    """Checking 4 grid points per level gives the same best IoU as every anchor of the RPN."""
    boxes = _random_boxes(300, np.random.default_rng(0))
    generator = AnchorGenerator(sizes=SIZES, aspect_ratios=(RATIOS,) * len(SIZES))
    images = ImageList(torch.zeros(1, 3, IMG, IMG), [(IMG, IMG)])
    features = [torch.zeros(1, 1, IMG // s, IMG // s) for s in anchor_stats.STRIDES]
    (all_anchors,) = generator(images, features)
    expected = box_iou(torch.as_tensor(boxes), all_anchors.double()).max(dim=1).values

    got = anchor_stats.best_anchor_iou(boxes, SIZES, RATIOS, IMG)
    np.testing.assert_allclose(got, expected.numpy(), rtol=1e-9, atol=1e-12)


def test_read_boxes_scales_like_the_model(tmp_path):
    ann = {
        "images": [
            {"id": 1, "width": 512, "height": 256},
            {"id": 2, "width": 64, "height": 64},
        ],
        "annotations": [
            {"image_id": 1, "bbox": [10, 20, 30, 40], "category_id": 2},
            {"image_id": 1, "bbox": [0, 0, 5, 5], "category_id": 1},
        ],
    }
    (tmp_path / "a.json").write_text(json.dumps(ann))
    boxes, labels, per_tile = anchor_stats.read_boxes(str(tmp_path), "a.json", 1024)
    # min_size = max_size = 1024: scale = min(1024/256, 1024/512) = 2
    np.testing.assert_allclose(boxes[0], [20, 40, 80, 120])
    assert labels.tolist() == [2, 1] and per_tile == {1: 2}


def test_main_writes_a_report(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    for k in range(5):
        anns = [
            {
                "image_id": 1,
                "bbox": [*rng.uniform(0, 800, 2), *rng.uniform(5, 200, 2)],
                "category_id": int(rng.integers(1, 3)),
            }
            for _ in range(50)
        ]
        data = {
            "images": [{"id": 1, "width": 1024, "height": 1024}],
            "annotations": anns,
        }
        (tmp_path / f"coco_annotations_fold_{k}.json").write_text(json.dumps(data))
    paths = tmp_path / "paths.yaml"
    paths.write_text(
        yaml.safe_dump(
            {
                "output_root": str(tmp_path),
                "data_root": str(tmp_path),
                "backbone_weights": {},
            }
        )
    )
    monkeypatch.setattr(anchor_stats, "CANDIDATE_S0", (16, 32))
    monkeypatch.setattr(anchor_stats, "CANDIDATE_FACTORS", (2.0,))
    out = tmp_path / "report.yaml"
    anchor_stats.main(["--paths", str(paths), "-o", str(out)])
    report = yaml.safe_load(out.read_text())
    assert report["max_boxes_per_tile"]["fold_0"] == 50
    assert report["default"]["anchor_sizes"] == [
        list(level) for level in anchor_stats.RPNCfg().anchor_sizes
    ]
    assert report["default"]["anchors_per_location"] == 9
    n_candidates = (
        2
        * len(anchor_stats.CANDIDATE_SCALES_PER_LEVEL)
        * len(anchor_stats.CANDIDATE_RATIOS)
    )
    assert len(report["candidates"]) == n_candidates
    assert 0 <= report["default"]["coverage"] <= 1
