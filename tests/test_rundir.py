"""RunDir (adapt_itc/io/rundir.py): directory claiming, file names and the files it writes."""

import dataclasses
import hashlib
import os

import pytest
from conftest import make_cfg

from adapt_itc.io import RunDir, config_from_dict, load_yaml


def test_create_never_reuses_a_directory(tmp_path):
    cfg = make_cfg("resnet50", "lora", output_root=str(tmp_path / "runs"))
    base = tmp_path / "runs" / cfg.name
    assert RunDir.create(cfg).path == str(base)  # creates output_root too
    assert RunDir.create(cfg).path == f"{base}_v2"
    (tmp_path / "runs" / f"{cfg.name}_v3").mkdir()  # taken, even though empty
    assert RunDir.create(cfg).path == f"{base}_v4"
    assert all(not os.listdir(p) for p in (tmp_path / "runs").iterdir())


def test_create_uses_the_group_folder(tmp_path):
    cfg = make_cfg(
        "resnet50", "lora", output_root=str(tmp_path), experiment={"group": "sweep_a"}
    )
    assert RunDir.create(cfg).path == str(tmp_path / "sweep_a" / cfg.name)


def test_file_names(tmp_path):
    run = RunDir(str(tmp_path))
    names = {
        run.config_file: "config.yaml",
        run.metadata_file: "metadata.yaml",
        run.model_file: "model.pt",
        run.results_file: "results.yaml",
        run.tb_dir: "tb",
        run.ckpt_dir: "checkpoints",
    }
    for path, name in names.items():
        assert path == str(tmp_path / name)


def test_open_accepts_the_dir_or_a_file_in_it(tmp_path):
    (tmp_path / "model.pt").write_bytes(b"")
    assert RunDir.open(str(tmp_path)).path == str(tmp_path)
    assert RunDir.open(str(tmp_path / "model.pt")).path == str(tmp_path)
    with pytest.raises(FileNotFoundError):
        RunDir.open(str(tmp_path / "missing"))


def test_config_yaml_round_trips_without_paths(tmp_path):
    cfg = make_cfg("swin_v2_b", "lora", output_root=str(tmp_path))
    run = RunDir.create(cfg)
    run.write_config(cfg)
    saved = load_yaml(run.config_file)
    assert "paths" not in saved
    assert config_from_dict(saved) == dataclasses.replace(cfg, paths=None)


def test_metadata_records_paths_and_weights_file(tmp_path):
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"fake weights")
    cfg = make_cfg(
        "resnet50", "lora", weights_file=str(weights), output_root=str(tmp_path / "out")
    )
    run = RunDir.create(cfg)
    run.write_metadata(cfg, {"method": "lora"})
    meta = load_yaml(run.metadata_file)
    assert meta["paths"]["output_root"] == str(tmp_path / "out")
    assert meta["paths"]["backbone_weights"] == {
        "resnet50": {"deepforest": str(weights)}
    }
    assert meta["weights"] == {
        "source": "deepforest",
        "file": str(weights),
        "sha256": hashlib.sha256(b"fake weights").hexdigest(),
    }
    assert meta["parameters"] == {"method": "lora"}
    assert meta["run_dir"] == run.path
    assert set(meta["git"]) == {"commit", "branch", "dirty"}
    assert {"torch", "lightning", "peft"} <= set(meta["packages"])


def test_results_mark_the_run_finished(tmp_path):
    run = RunDir(str(tmp_path))
    assert not run.finished
    run.write_results(
        test={"test/bbox_map": 0.5},
        selection={"checkpoint": "final"},
        efficiency={"train_time_sec": 1.0},
    )
    assert run.finished
    assert load_yaml(run.results_file) == {
        "test": {"test/bbox_map": 0.5},
        "selection": {"checkpoint": "final"},
        "efficiency": {"train_time_sec": 1.0},
    }
    assert sorted(os.listdir(tmp_path)) == ["results.yaml"]  # no .tmp left


def test_remove_checkpoints(tmp_path):
    run = RunDir(str(tmp_path))
    os.makedirs(run.ckpt_dir)
    (tmp_path / "checkpoints" / "best.ckpt").write_bytes(b"")
    run.remove_checkpoints()
    assert not os.path.exists(run.ckpt_dir)
    run.remove_checkpoints()  # no error when already gone
