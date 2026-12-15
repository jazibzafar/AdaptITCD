"""OAMTCDCOCODataset on a tiny synthetic COCO folder (no real data needed)."""

import json

import albumentations as A
import numpy as np
import pytest
import torch
from albumentations.pytorch import ToTensorV2
from tifffile import imwrite

from adapt_itc.datasets.dataset import (
    ANN_IDX_FIELD,
    OAMTCDCOCODataset,
    get_train_transforms,
)

SIZE = 64
# (x, y, w, h), category: distinct sizes so each mask identifies its annotation
ANNS = [
    ((2, 2, 6, 6), 1),
    ((40, 40, 12, 12), 2),
    ((20, 4, 8, 10), 2),
    ((50, 2, 10, 4), 1),
]


@pytest.fixture
def coco_root(tmp_path):
    (tmp_path / "train" / "fold_0").mkdir(parents=True)
    (tmp_path / "train_masks" / "fold_0").mkdir(parents=True)
    rng = np.random.default_rng(0)
    imwrite(
        tmp_path / "train" / "fold_0" / "tile.tif",
        rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8),
    )
    masks = np.zeros((len(ANNS), SIZE, SIZE), dtype=bool)
    annotations = []
    for i, ((x, y, w, h), cat) in enumerate(ANNS):
        masks[i, y : y + h, x : x + w] = True
        annotations.append(
            {
                "id": i,
                "image_id": 7,
                "bbox": [x, y, w, h],
                "area": w * h,
                "category_id": cat,
                "iscrowd": i % 2,
            }
        )
    np.savez(tmp_path / "train_masks" / "fold_0" / "tile_masks.npz", masks=masks)
    coco = {
        "images": [{"id": 7, "file_name": "tile.tif", "width": SIZE, "height": SIZE}],
        "annotations": annotations,
    }
    (tmp_path / "coco_annotations_fold_0.json").write_text(json.dumps(coco))
    return str(tmp_path)


def _check_aligned(target):
    n = len(target["boxes"])
    assert all(len(target[k]) == n for k in ("labels", "area", "iscrowd", "masks"))
    by_area = {w * h: (cat, i % 2) for i, ((_, _, w, h), cat) in enumerate(ANNS)}
    for box, mask, label, area, iscrowd in zip(
        target["boxes"],
        target["masks"],
        target["labels"],
        target["area"],
        target["iscrowd"],
    ):
        ys, xs = torch.nonzero(mask, as_tuple=True)
        mask_box = torch.tensor(
            [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=torch.float32
        )
        torch.testing.assert_close(mask_box, box)  # mask i belongs to box i
        assert by_area[int(area)] == (int(label), int(iscrowd))
        assert int(mask.sum()) == int(area)  # area-preserving transform here


def test_train_transforms_keep_all_instances_aligned(coco_root):
    ds = OAMTCDCOCODataset(
        coco_root, folds=[0], transforms=get_train_transforms(), return_masks=True
    )
    for seed in range(10):
        ds.transforms.set_random_seed(seed)
        image, target = ds[0]
        assert image.shape == (3, SIZE, SIZE) and len(target["boxes"]) == len(ANNS)
        _check_aligned(target)


def test_dropped_boxes_drop_their_masks_area_iscrowd(coco_root):
    # Crop to the left/top 32x32: keeps annotations 0 and 2 (and drops 1 and 3).
    crop = A.Compose(
        [A.Crop(0, 0, 32, 32), A.Normalize(mean=0, std=1), ToTensorV2()],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels", ANN_IDX_FIELD],
            min_visibility=0.5,
        ),
    )
    ds = OAMTCDCOCODataset(coco_root, folds=[0], transforms=crop, return_masks=True)
    _, target = ds[0]
    assert target["labels"].tolist() == [1, 2]
    assert target["masks"].shape == (2, 32, 32)
    _check_aligned(target)


def test_transforms_without_ann_idx_field_are_rejected(coco_root):
    tf = A.Compose(
        [], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"])
    )
    with pytest.raises(ValueError, match=ANN_IDX_FIELD):
        OAMTCDCOCODataset(coco_root, folds=[0], transforms=tf, return_masks=True)
