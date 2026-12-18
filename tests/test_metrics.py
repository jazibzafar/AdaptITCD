"""COCO MAP summary with up to 200 detections per image (adapt_itc/training/metrics.py)."""

import pytest
import torch
from conftest import make_cfg

from adapt_itc.training.engines import ENGINES
from adapt_itc.training.metrics import map_keys, mean_average_precision, summarize

SIZE = 900


def _masks(boxes):
    masks = torch.zeros(len(boxes), SIZE, SIZE, dtype=torch.uint8)
    for i, (x0, y0, x1, y1) in enumerate(boxes.round().long().tolist()):
        masks[i, y0:y1, x0:x1] = 1
    return masks


def _noisy_scene(seed):
    """3 images; small/medium/large objects of 2 classes; jittered, partly missed predictions
    with random scores and some false positives."""
    g = torch.Generator().manual_seed(seed)
    preds, gts = [], []
    for _ in range(3):
        n = 40
        side = torch.tensor([20.0, 60.0, 150.0])[torch.randint(0, 3, (n,), generator=g)]
        xy = torch.rand(n, 2, generator=g) * (SIZE - 160)
        boxes = torch.cat([xy, xy + side[:, None]], 1)
        labels = torch.randint(1, 3, (n,), generator=g)
        keep = torch.rand(n, generator=g) > 0.2
        pb = boxes[keep] + torch.randn(int(keep.sum()), 4, generator=g) * 4
        fp_xy = torch.rand(8, 2, generator=g) * (SIZE - 100)
        pb = torch.cat([pb, torch.cat([fp_xy, fp_xy + 50], 1)]).clamp(0, SIZE - 1)
        pl = torch.cat([labels[keep], torch.randint(1, 3, (8,), generator=g)])
        preds.append(
            {
                "boxes": pb,
                "scores": torch.rand(len(pb), generator=g),
                "labels": pl,
                "masks": _masks(pb),
            }
        )
        gts.append({"boxes": boxes, "labels": labels, "masks": _masks(boxes)})
    return preds, gts


@pytest.mark.parametrize("iou_type", ["bbox", "segm"])
@pytest.mark.parametrize("seed", [0, 1])
def test_summary_matches_torchmetrics_at_the_coco_limit(iou_type, seed):
    """At COCO's thresholds (1, 10, 100), torchmetrics' own numbers are right: ours must match."""
    preds, gts = _noisy_scene(seed)
    metric = mean_average_precision(iou_type, (1, 10, 100))
    metric.update(preds, gts)
    result = metric.compute()
    ours = summarize(result, (1, 10, 100))
    assert list(ours) == list(map_keys((1, 10, 100)))
    assert {k: v for k, v in ours.items() if v == -1} == {}  # every branch has data
    for k, v in ours.items():
        assert v == pytest.approx(float(result[k]), abs=1e-6), k


def test_dense_tile_counts_200_detections():
    n = 180  # more trees than COCO's 100
    xy = torch.stack([torch.arange(n) % 15 * 60.0, torch.arange(n) // 15 * 60.0], 1)
    boxes = torch.cat([xy, xy + 40], 1)
    labels = torch.ones(n, dtype=torch.long)
    preds = [{"boxes": boxes, "scores": torch.linspace(1, 0.5, n), "labels": labels}]
    gts = [{"boxes": boxes, "labels": labels}]

    metric = mean_average_precision("bbox")
    metric.update(preds, gts)
    ours = summarize(metric.compute())
    assert ours["map"] == ours["map_50"] == ours["mar_200"] == pytest.approx(1.0)

    coco = mean_average_precision("bbox", (1, 10, 100))
    coco.update(preds, gts)
    assert summarize(coco.compute(), (1, 10, 100))["map"] == pytest.approx(
        0.554, abs=1e-3
    )


def test_segm_without_any_predicted_mask_gives_minus_one_like_torchmetrics():
    """torchmetrics skips pycocotools here and returns no arrays (bbox would give 0)."""
    gt_boxes = torch.tensor([[0.0, 0, 9, 9]])
    labels = torch.ones(1, dtype=torch.long)
    empty = {
        "boxes": torch.zeros(0, 4),
        "scores": torch.zeros(0),
        "labels": torch.zeros(0, dtype=torch.long),
        "masks": torch.zeros(0, SIZE, SIZE, dtype=torch.uint8),
    }
    metric = mean_average_precision("segm")
    metric.update(
        [empty], [{"boxes": gt_boxes, "labels": labels, "masks": _masks(gt_boxes)}]
    )
    result = metric.compute()
    assert "precision" not in result
    assert summarize(result) == dict.fromkeys(map_keys(), -1.0)


def test_engine_metric_names_and_detection_limit():
    engine_cls = ENGINES["instance_seg"]
    assert "val/bbox_mar_200" in engine_cls.VAL_METRICS
    assert len(engine_cls.TEST_METRICS) == 24
    cfg = make_cfg(
        "resnet50", "frozen", model={"roi_heads": {"detections_per_img": 201}}
    )
    with pytest.raises(ValueError, match="201 exceeds the 200"):
        engine_cls(torch.nn.Linear(1, 1), None, cfg.model, cfg.optim, cfg.adaptation)
