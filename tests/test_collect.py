"""scripts/collect.py and RunDir.find on fake run dirs (no training)."""

import csv
import os

import yaml
from conftest import make_cfg

from adapt_itc.io import RunDir
from scripts import collect


def _run(root, method, group=None, finished=True, test_map=0.5):
    cfg = make_cfg(
        "resnet50", method, output_root=str(root), experiment={"group": group}
    )
    run = RunDir.create(cfg)
    run.write_config(cfg)
    if finished:
        run.write_results(
            test={"test/bbox_map_50": test_map},
            selection={"checkpoint": "best", "epoch": 3},
            efficiency={"train_time_sec": 10.0},
        )
    return run


def _paths(tmp_path, root):
    p = tmp_path / "paths.yaml"
    p.write_text(
        yaml.safe_dump(
            {"output_root": str(root), "data_root": "/x", "backbone_weights": {}}
        )
    )
    return str(p)


def test_find_sees_grouped_and_ungrouped_runs(tmp_path):
    root = tmp_path / "out"
    a = _run(root, "lora")
    b = _run(root, "full", group="g")
    (root / "g" / "not_a_run").mkdir()
    (root / "stray.txt").write_text("")
    assert [r.path for r in RunDir.find(str(root))] == sorted([a.path, b.path])
    assert RunDir.find(str(tmp_path / "missing")) == []


def test_collect_rows(tmp_path, capsys):
    root = tmp_path / "out"
    _run(root, "lora", group="main", test_map=0.5)
    second = _run(root, "lora", group="main", test_map=0.6)  # same name -> _v2
    _run(root, "frozen", group="main", finished=False)
    _run(root, "full", group="debug")
    broken = root / "main" / "broken"
    broken.mkdir()
    (broken / "config.yaml").write_text("experiment: {seed_tag: nope}\n")

    out = tmp_path / "r.csv"
    collect.main(["--paths", _paths(tmp_path, root), "-o", str(out)])
    assert "Skipping" in capsys.readouterr().err  # the broken run
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert [(r["method"], r["version"], r["finished"]) for r in rows] == [
        ("frozen", "1", "False"),
        ("lora", "1", "True"),
        ("lora", "2", "True"),
    ]  # debug group skipped
    assert rows[2]["test/bbox_map_50"] == "0.6" and rows[2]["run_dir"] == second.path
    assert rows[0]["test/bbox_map_50"] == ""  # unfinished: no results
    assert rows[1]["selection.epoch"] == "3" and rows[1]["train_folds"] == "0123"
    header = list(rows[0])
    assert header[:4] == ["group", "name", "version", "finished"]
    assert header[-1] == "run_dir"


def test_collect_group_filter_and_debug(tmp_path):
    root = tmp_path / "out"
    _run(root, "lora", group="a")
    _run(root, "lora", group="b")
    _run(root, "lora", group="debug")
    _run(root, "full")
    groups = lambda rows: sorted(r["group"] for r in rows)  # noqa: E731
    assert groups(collect.collect(str(root), ["a"], False)) == ["a"]
    assert groups(collect.collect(str(root), [""], False)) == [""]
    assert groups(collect.collect(str(root), ["debug"], False)) == ["debug"]
    assert groups(collect.collect(str(root), None, True)) == ["", "a", "b", "debug"]
    assert os.path.isdir(root / "debug")
