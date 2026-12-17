import os
import sys

import pytest
import torch

# Make `adapt_itc` importable without `pip install -e .`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from adapt_itc.io.config import Config, build_config

ARCHS = ["resnet50", "swin_v2_b", "convnext_small"]
METHODS = ["full", "frozen", "lora"]
TEST_IMG_SIZE = 256

# A weight source per backbone, for tests that load (fake) pretrained weights.
WEIGHT_SOURCES = {
    "resnet50": "deepforest",
    "swin_v2_b": "satlas_aerial",
    "convnext_small": "dinov3_lvd1689m",
}


def make_cfg(
    arch="resnet50",
    method="full",
    img_size=TEST_IMG_SIZE,
    lora_rank=16,
    weights_file: str | None = None,
    output_root="/nonexistent/output",
    **sections,
) -> Config:
    """A validated Config with the schema defaults, built as the loader builds it.

    ``weights_file`` makes the backbone pretrained (with the arch's weight source pointing at it).
    Extra keyword arguments are merged into top-level sections, e.g. ``optim={"lr": 1e-3}``.
    """
    weights = WEIGHT_SOURCES[arch] if weights_file is not None else None
    data = {
        "experiment": {"seed_tag": "s1"},
        "data": {"train_folds": [0, 1, 2, 3]},
        "model": {
            "arch": "maskrcnn",
            "img_size": img_size,
            "backbone": {"name": arch, "weights": weights},
        },
        "adaptation": {"method": method, "lora": {"rank": lora_rank}},
    }
    for section, values in sections.items():
        data.setdefault(section, {}).update(values)
    paths = {
        "output_root": output_root,
        "data_root": "/nonexistent/data",
        "backbone_weights": {arch: {weights: weights_file}} if weights else {},
    }
    return build_config(data, paths)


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
