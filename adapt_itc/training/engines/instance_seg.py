"""Instance-segmentation engine: any model with the TaskModel instance contract
(eval outputs ``{"boxes", "labels", "scores", "masks"}``), e.g. torchvision Mask R-CNN."""

import gc

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from adapt_itc.training.engines.base import BaseEngine


def to_cpu_preds(
    outputs: list[dict], targets: list[dict], mask_threshold: float
) -> tuple[list, list]:
    """Move predictions/targets to CPU; soft masks [N,1,H,W] -> binary uint8 [N,H,W] (saves GPU memory)."""
    cpu_outputs = []
    for output in outputs:
        cleaned = {}
        for k, v in output.items():
            if k == "masks":
                v = (v > mask_threshold).squeeze(1).to(torch.uint8)
            cleaned[k] = v.detach().cpu()
        cpu_outputs.append(cleaned)
    cpu_targets = [
        {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in t.items()}
        for t in targets
    ]
    return cpu_outputs, cpu_targets


# Scalar outputs of torchmetrics MeanAveragePrecision (its per-class outputs are left out).
MAP_KEYS = (
    "map",
    "map_50",
    "map_75",
    "map_small",
    "map_medium",
    "map_large",
    "mar_1",
    "mar_10",
    "mar_100",
    "mar_small",
    "mar_medium",
    "mar_large",
)


def map_metric_names(stage: str, iou_type: str) -> tuple[str, ...]:
    return tuple(f"{stage}/{iou_type}_{k}" for k in MAP_KEYS)


class InstanceSegEngine(BaseEngine):
    # Validation computes bbox metrics only, to stay fast; test computes bbox and segm.
    VAL_METRICS = map_metric_names("val", "bbox")
    TEST_METRICS = map_metric_names("test", "bbox") + map_metric_names("test", "segm")

    def __init__(self, model, spec, model_cfg, optim, adaptation):
        super().__init__(model, spec, model_cfg, optim, adaptation)
        self.mask_threshold = model_cfg.roi_heads.mask_threshold
        self.val_map_bbox = MeanAveragePrecision(iou_type="bbox")
        self.test_map_bbox = MeanAveragePrecision(iou_type="bbox")
        self.test_map_segm = MeanAveragePrecision(iou_type="segm")

    def _log_map(self, stage: str, iou_type: str, result: dict) -> None:
        for k in MAP_KEYS:
            self.log(f"{stage}/{iou_type}_{k}", result[k], prog_bar=k == "map_50")

    def validation_step(self, batch, batch_idx):
        images, targets = batch
        outputs = self.model(images)
        preds, gts = to_cpu_preds(outputs, targets, self.mask_threshold)
        self.val_map_bbox.update(preds, gts)

    def on_validation_epoch_end(self):
        self._log_map("val", "bbox", self.val_map_bbox.compute())
        self.val_map_bbox.reset()
        gc.collect()
        torch.cuda.empty_cache()

    def test_step(self, batch, batch_idx):
        images, targets = batch
        outputs = self.model(images)
        preds, gts = to_cpu_preds(outputs, targets, self.mask_threshold)
        self.test_map_bbox.update(preds, gts)
        self.test_map_segm.update(preds, gts)

    def on_test_epoch_end(self):
        self._log_map("test", "bbox", self.test_map_bbox.compute())
        self._log_map("test", "segm", self.test_map_segm.compute())
        self.test_map_bbox.reset()
        self.test_map_segm.reset()
        gc.collect()
        torch.cuda.empty_cache()
