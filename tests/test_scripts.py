"""End to end on CPU: scripts/train.py then scripts/predict.py on a tiny synthetic OAM-TCD folder."""

import csv
import json
import os

import numpy as np
import pytest
import torch
import yaml
from tifffile import imwrite

from adapt_itc.io import RunDir, load_config, load_model, load_yaml
from adapt_itc.training.engines import ENGINES
from scripts import collect, predict, train

SIZE = 128
N_IMAGES = 2  # per split


def _write_split(root, img_dir, mask_dir, ann_file, rng, first_id):
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    images, annotations = [], []
    for i in range(N_IMAGES):
        image_id = first_id + i
        name = f"tile_{image_id}"
        imwrite(
            os.path.join(img_dir, f"{name}.tif"),
            rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8),
        )
        boxes = [(10, 10, 30, 30), (60, 50, 40, 20), (20, 80, 25, 35)]
        masks = np.zeros((len(boxes), SIZE, SIZE), dtype=bool)
        for j, (x, y, w, h) in enumerate(boxes):
            masks[j, y : y + h, x : x + w] = True
            annotations.append(
                {
                    "id": len(annotations) + 1000 * image_id,
                    "image_id": image_id,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "category_id": 1 + j % 2,
                    "iscrowd": 0,
                }
            )
        np.savez(os.path.join(mask_dir, f"{name}_masks.npz"), masks=masks)
        images.append(
            {"id": image_id, "file_name": f"{name}.tif", "width": SIZE, "height": SIZE}
        )
    with open(os.path.join(root, ann_file), "w") as f:
        json.dump({"images": images, "annotations": annotations}, f)


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    for fold in (0, 4):
        _write_split(
            root,
            root / "train" / f"fold_{fold}",
            root / "train_masks" / f"fold_{fold}",
            f"coco_annotations_fold_{fold}.json",
            rng,
            first_id=10 * fold,
        )
    _write_split(
        root, root / "test", root / "test_masks", "coco_annotations_test.json", rng, 100
    )
    return str(root)


@pytest.fixture
def config_files(tmp_path, data_root):
    paths = tmp_path / "paths.yaml"
    paths.write_text(
        yaml.safe_dump(
            {
                "output_root": str(tmp_path / "out"),
                "data_root": data_root,
                "backbone_weights": {},
            }
        )
    )
    config = tmp_path / "experiment.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "experiment": {"seed_tag": "s1", "group": "e2e"},
                # 2 images: 2 micro-batches of 1, accumulated into 1 optimizer step per epoch
                "data": {
                    "train_folds": [0],
                    "batch_size": 1,
                    "effective_batch_size": 2,
                    "num_workers": 0,
                },
                "model": {
                    "arch": "maskrcnn",
                    "img_size": SIZE,
                    "backbone": {"name": "resnet50", "weights": None},
                },
                "adaptation": {"method": "frozen"},
                "trainer": {
                    "accelerator": "cpu",
                    "precision": "32-true",
                    "max_steps": 2,
                    "num_val_checks": 2,
                    "log_every_n_steps": 1,
                },
            }
        )
    )
    return str(paths), str(config)


def test_train_then_predict(tmp_path, data_root, config_files, monkeypatch):
    # Keep the tested checkpoint's weights before train.py deletes checkpoints/.
    tested = {}
    remove_checkpoints = RunDir.remove_checkpoints

    def capture_then_remove(run):
        ckpt = torch.load(
            os.path.join(run.ckpt_dir, "best.ckpt"),
            map_location="cpu",
            weights_only=False,
        )
        tested.update(ckpt["state_dict"])
        remove_checkpoints(run)

    monkeypatch.setattr(RunDir, "remove_checkpoints", capture_then_remove)
    paths, config = config_files
    train.main(["--paths", paths, "--config", config])

    (run_path,) = (tmp_path / "out" / "e2e").iterdir()
    run = RunDir(str(run_path))
    assert sorted(os.listdir(run.path)) == [
        "config.yaml",
        "metadata.yaml",
        "model.pt",
        "results.yaml",
        "tb",
    ]  # checkpoints/ removed, no .tmp left
    assert any(f.startswith("events.out.tfevents") for f in os.listdir(run.tb_dir))

    results = load_yaml(run.results_file)
    assert list(results["test"]) == list(ENGINES["instance_seg"].TEST_METRICS)
    assert results["selection"]["checkpoint"] == "best"
    assert results["selection"]["epoch"] in (0, 1)
    assert results["efficiency"]["epochs_run"] == 2
    assert results["efficiency"]["peak_vram_mb"] is None  # trained on CPU
    meta = load_yaml(run.metadata_file)
    assert meta["paths"]["data_root"] == data_root and meta["gpu"] is None

    # model.pt holds the weights that were tested (the best checkpoint's), not the final ones.
    model, _ = load_model(run.path)
    saved = model.state_dict()
    assert {f"model.{k}" for k in saved} == set(tested)
    for k, v in saved.items():
        assert torch.equal(v, tested[f"model.{k}"]), k

    out = tmp_path / "pred.png"
    image = os.path.join(data_root, "test", "tile_100.tif")
    predict.main(["--model", run.model_file, "--image", image, "--out", str(out)])
    assert out.read_bytes().startswith(b"\x89PNG")


def test_a_run_dir_config_reruns_the_experiment(tmp_path, config_files):
    """A saved config.yaml is a valid --config (paths come from --paths)."""
    paths, config = config_files
    cfg = load_config(paths, config)
    run = RunDir.create(cfg)
    run.write_config(cfg)
    assert load_config(paths, run.config_file) == cfg


def test_sweep_index_run_then_collect(tmp_path, config_files):
    """One sweep combination in process: metadata records it, and collect.py reports the run."""
    paths, _ = config_files
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text(
        yaml.safe_dump(
            {
                "base": "experiment.yaml",
                "experiment": {"group": "grid"},
                "grid": {"adaptation.method": ["lora", "frozen"]},
            }
        )
    )
    train.main(["--paths", paths, "--config", str(sweep), "--index", "1"])

    (run,) = RunDir.find(str(tmp_path / "out"))
    assert run.read_metadata()["sweep"] == {"file": str(sweep), "index": 1, "total": 2}

    out = tmp_path / "results.csv"
    collect.main(["--paths", paths, "-o", str(out)])
    with open(out) as f:
        (row,) = list(csv.DictReader(f))
    assert row["group"] == "grid" and row["method"] == "frozen"
    assert row["name"] == "s1_resnet50.scratch_frozen_f0"
    assert row["finished"] == "True" and row["sweep_index"] == "1"
    assert row["selection.checkpoint"] == "best" and row["efficiency.epochs_run"] == "2"
    assert "test/segm_map_50" in row and row["run_dir"] == run.path
