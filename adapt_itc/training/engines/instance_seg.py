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


class InstanceSegEngine(BaseEngine):
    VAL_METRICS = ("val/bbox_map_50",)

    def __init__(self, model, spec, model_cfg, optim, adaptation):
        super().__init__(model, spec, model_cfg, optim, adaptation)
        self.mask_threshold = model_cfg.roi_heads.mask_threshold
        self.val_map_bbox = MeanAveragePrecision(iou_type="bbox")
        self.test_map_bbox = MeanAveragePrecision(iou_type="bbox")
        self.test_map_segm = MeanAveragePrecision(iou_type="segm")
        self.test_metrics: dict[str, float] = {}

    def validation_step(self, batch, batch_idx):
        images, targets = batch
        outputs = self.model(images)
        preds, gts = to_cpu_preds(outputs, targets, self.mask_threshold)
        self.val_map_bbox.update(preds, gts)

    def on_validation_epoch_end(self):
        bbox = self.val_map_bbox.compute()
        self.log("val/bbox_map_50", bbox["map_50"], prog_bar=True)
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
        bbox = self.test_map_bbox.compute()
        segm = self.test_map_segm.compute()
        self.log("test/bbox_map_50", bbox["map_50"])
        self.log("test/segm_map_50", segm["map_50"])
        # Written to accuracy_metrics.yaml
        self.test_metrics = {
            "bbox_map_50": float(bbox["map_50"]),
            "mask_map_50": float(segm["map_50"]),
        }
        self.test_map_bbox.reset()
        self.test_map_segm.reset()
        gc.collect()
        torch.cuda.empty_cache()
        print("\n" + "=" * 30)
        print(f"FINAL TEST MASK mAP: {self.test_metrics['mask_map_50']:.4f}")
        print(f"FINAL TEST BBOX mAP: {self.test_metrics['bbox_map_50']:.4f}")
        print("=" * 30 + "\n")
