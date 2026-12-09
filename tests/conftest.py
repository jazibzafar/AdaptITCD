import os
import sys

import pytest
import torch

# Make `adapt_itc` importable without `pip install -e .`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from adapt_itc.config import to_dotdict

ARCHS = ["resnet50", "swin", "convnext"]
METHODS = ["full", "frozen", "lora"]
TEST_IMG_SIZE = 256


def make_cfg(
    arch="resnet50", method="full", img_size=TEST_IMG_SIZE, num_classes=3, lora_rank=16
):
    """Minimal resolved config, equivalent to the old CLI defaults (without data/paths)."""
    return to_dotdict(
        {
            "task": "instance_seg",
            "model": {
                "num_classes": num_classes,
                "img_size": img_size,
                "box_detections_per_img": 150,
                "box_score_thresh": 0.05,
                "anchor_sizes": [32, 64, 128, 256],
                "aspect_ratios": [0.5, 1.0, 2.0],
                "backbone": {
                    "name": arch,
                    "pretrained": False,
                    "checkpoint": None,
                    "kwargs": {},
                },
            },
            "adaptation": {
                "method": method,
                "layer_decay": 0.75,
                "lora": {
                    "rank": lora_rank,
                    "alpha": 32,
                    "dropout": 0.05,
                    "target_modules": None,
                },
            },
            "optim": {"lr": 1e-4, "weight_decay": 0.05, "warmup_frac": 0.1},
        }
    )


def synthetic_batch(n_images=2, size=TEST_IMG_SIZE, n_objects=4, num_classes=3, seed=0):
    """Random images in [0, 1] with box/mask/label targets in the dataset's format."""
    g = torch.Generator().manual_seed(seed)
    images, targets = [], []
    for i in range(n_images):
        images.append(torch.rand(3, size, size, generator=g))
        xy = torch.randint(0, size // 2, (n_objects, 2), generator=g).float()
        wh = torch.randint(16, size // 2, (n_objects, 2), generator=g).float()
        boxes = torch.cat([xy, (xy + wh).clamp(max=size - 1)], dim=1)
        masks = torch.zeros(n_objects, size, size, dtype=torch.uint8)
        for j, (x0, y0, x1, y1) in enumerate(boxes.long().tolist()):
            masks[j, y0:y1, x0:x1] = 1
        targets.append(
            {
                "boxes": boxes,
                "labels": torch.randint(1, num_classes, (n_objects,), generator=g),
                "masks": masks,
                "image_id": torch.tensor([i]),
                "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
                "iscrowd": torch.zeros(n_objects, dtype=torch.int64),
            }
        )
    return images, targets


@pytest.fixture
def batch():
    return synthetic_batch()
