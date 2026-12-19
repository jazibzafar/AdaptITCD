"""scripts/hparams/measure_vram.py: combination selection and tile choice (the measurement needs a GPU)."""

import json
import os

import numpy as np
import pytest
import torch
import yaml
from tifffile import imwrite

from scripts.hparams import measure_vram

SIZE = 64


@pytest.fixture
def files(tmp_path):
    root = tmp_path / "data"
    (root / "train" / "fold_4").mkdir(parents=True)
    (root / "train_masks" / "fold_4").mkdir(parents=True)
    images, anns = [], []
    for image_id, n_boxes in ((1, 2), (2, 5), (3, 3)):  # tile 2 is the densest
        name = f"tile_{image_id}"
        imwrite(
            root / "train" / "fold_4" / f"{name}.tif",
            np.zeros((SIZE, SIZE, 3), np.uint8),
        )
        np.savez(
            root / "train_masks" / "fold_4" / f"{name}_masks.npz",
            masks=np.ones((n_boxes, SIZE, SIZE), bool),
        )
        images.append(
            {"id": image_id, "file_name": f"{name}.tif", "width": SIZE, "height": SIZE}
        )
        anns += [
            {
                "id": 10 * image_id + j,
                "image_id": image_id,
                "bbox": [1, 1, 10, 10],
                "area": 100,
                "category_id": 2,
                "iscrowd": 0,
            }
            for j in range(n_boxes)
        ]
    (root / "coco_annotations_fold_4.json").write_text(
        json.dumps({"images": images, "annotations": anns})
    )
    paths = tmp_path / "paths.yaml"
    paths.write_text(
        yaml.safe_dump(
            {
                "output_root": str(tmp_path / "out"),
                "data_root": str(root),
                "backbone_weights": {},
            }
        )
    )
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text(
        yaml.safe_dump(
            {
                "experiment": {"seed_tag": "s1"},
                "model": {
                    "arch": "maskrcnn",
                    "backbone": {"name": "resnet50", "weights": None},
                },
                "adaptation": {"method": "full"},
                "data": {"train_folds": [0]},
                "grid": {
                    "experiment.seed_tag": ["s1", "s2"],
                    "model.backbone": [
                        {"name": "resnet50", "weights": None},
                        {"name": "swin_v2_b", "weights": None},
                    ],
                    "adaptation.method": ["full", "lora"],
                    "data.train_folds": [[0], [1]],
                },
            },
            sort_keys=False,
        )
    )
    return str(paths), str(sweep), str(root)


def test_one_combination_per_backbone_weights_and_method(files):
    paths, sweep, _ = files
    cfgs = measure_vram.combinations(paths, sweep, batch_size=None)
    keys = [
        (c.model.backbone.name, c.adaptation.method, c.data.batch_size) for c in cfgs
    ]
    # seeds and folds collapse; the micro-batch comes from MICRO_BATCH
    assert keys == [
        ("resnet50", "full", 2),
        ("resnet50", "lora", 2),
        ("swin_v2_b", "full", 1),
        ("swin_v2_b", "lora", 1),
    ]


def test_batch_size_override_is_checked(files):
    paths, sweep, _ = files
    assert {c.data.batch_size for c in measure_vram.combinations(paths, sweep, 4)} == {
        4
    }
    with pytest.raises(ValueError, match="not a multiple of batch_size 3"):
        measure_vram.combinations(paths, sweep, 3)


def test_densest_tile(files):
    _, _, root = files
    dataset, idx, tile = measure_vram.densest_tile(root, fold=4)
    assert tile == {"fold": 4, "file": "tile_2.tif", "boxes": 5}
    _, target = dataset[idx]
    assert target["masks"].shape[0] == 5 and len(target["boxes"]) == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.slow
def test_measure_one_on_gpu(files):
    paths, sweep, _ = files
    cfg = measure_vram.combinations(paths, sweep, batch_size=None)[
        1
    ]  # resnet50 lora, scratch
    r = measure_vram.measure_one(cfg, fold=4, steps=1)
    assert r["tile"]["boxes"] == 5
    assert 0 < r["train_peak_allocated_gib"] <= r["train_peak_reserved_gib"]
    assert 0 < r["val_peak_allocated_gib"] <= r["val_peak_reserved_gib"]
    assert (
        r["val_detections"]
        == [cfg.model.roi_heads.detections_per_img] * cfg.data.batch_size
    )
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"]
