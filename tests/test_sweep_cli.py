"""train.py sweep CLI: --list, --index (lists, ranges), --all via child processes."""

import subprocess

import pytest
import yaml

from scripts import train
from scripts.train import format_indices, parse_indices

MINIMAL = {
    "experiment": {"seed_tag": "s1"},
    "data": {"train_folds": [0, 1, 2, 3]},
    "model": {"arch": "maskrcnn", "backbone": {"name": "resnet50", "weights": None}},
    "adaptation": {"method": "lora"},
}
PATHS = {
    "output_root": "/nonexistent/out",
    "data_root": "/nonexistent/data",
    "backbone_weights": {},
}


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(path)


@pytest.fixture
def sweep_files(tmp_path):
    sweep = {
        **MINIMAL,
        "experiment": {"seed_tag": "s1", "group": "g"},
        "grid": {
            "experiment.seed_tag": ["s1", "s2"],
            "adaptation.method": ["full", "lora"],
        },
    }
    return write(tmp_path, "paths.yaml", PATHS), write(tmp_path, "sweep.yaml", sweep)


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("17", [17]),
        ("3,17,40-45", [3, 17, 40, 41, 42, 43, 44, 45]),
        ("5-5", [5]),
        (" 2 , 1,2", [1, 2]),
    ],
)
def test_parse_indices(spec, expected):
    assert parse_indices(spec, 50) == expected
    assert parse_indices(format_indices(expected), 50) == expected


@pytest.mark.parametrize(
    "spec,match",
    [
        ("50", r"\[50\] out of range"),
        ("4-2", "not an index"),
        ("a", "not an index"),
        ("", "not"),
    ],
)
def test_parse_indices_rejects(spec, match):
    with pytest.raises(ValueError, match=match):
        parse_indices(spec, 50)


def test_format_indices():
    assert format_indices([45, 3, 17, 40, 41, 42, 43, 44]) == "3,17,40-45"
    assert format_indices([0]) == "0"


def test_list_prints_every_combination_last_key_fastest(sweep_files, capsys):
    paths, sweep = sweep_files
    train.main(["--paths", paths, "--config", sweep, "--list"])
    assert capsys.readouterr().out.splitlines() == [
        "0  g/s1_resnet50.scratch_full_f0123",
        "1  g/s1_resnet50.scratch_lora_f0123",
        "2  g/s2_resnet50.scratch_full_f0123",
        "3  g/s2_resnet50.scratch_lora_f0123",
    ]


def test_a_sweep_needs_a_selection(sweep_files, capsys):
    paths, sweep = sweep_files
    with pytest.raises(SystemExit):
        train.main(["--paths", paths, "--config", sweep])
    assert "sweep of 4 combinations" in capsys.readouterr().err


def test_bad_index_is_a_usage_error(sweep_files, capsys):
    paths, sweep = sweep_files
    with pytest.raises(SystemExit):
        train.main(["--paths", paths, "--config", sweep, "--index", "1,4"])
    assert "[4] out of range" in capsys.readouterr().err


def test_several_indices_run_as_children_and_failures_are_reported(
    sweep_files, monkeypatch, capsys
):
    paths, sweep = sweep_files
    calls = []

    def fake_run(cmd):
        index = int(cmd[cmd.index("--index") + 1])
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=1 if index in (1, 2) else 0)

    monkeypatch.setattr(train.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exit_info:
        train.main(["--paths", paths, "--config", sweep, "--all"])
    assert exit_info.value.code == 1
    assert [c[c.index("--index") + 1] for c in calls] == ["0", "1", "2", "3"]
    assert all(c[c.index("--config") + 1] == sweep for c in calls)
    out = capsys.readouterr().out
    assert "2/4 runs finished" in out and "Failed: --index 1-2" in out


def test_one_index_runs_in_process(sweep_files, monkeypatch):
    paths, sweep = sweep_files
    ran = []
    monkeypatch.setattr(train, "run_one", lambda cfg, s: ran.append((cfg.name, s)))
    monkeypatch.setattr(train, "run_children", lambda *a: pytest.fail("no children"))
    train.main(["--paths", paths, "--config", sweep, "--index", "2"])
    ((name, sweep_info),) = ran
    assert name == "s2_resnet50.scratch_full_f0123"
    assert sweep_info["index"] == 2 and sweep_info["total"] == 4
    assert sweep_info["file"].endswith("sweep.yaml")


def test_a_plain_config_runs_without_flags_and_has_no_sweep_info(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(train, "run_one", lambda cfg, s: ran.append((cfg.name, s)))
    paths = write(tmp_path, "paths.yaml", PATHS)
    train.main(["--paths", paths, "--config", write(tmp_path, "c.yaml", MINIMAL)])
    assert ran == [("s1_resnet50.scratch_lora_f0123", None)]
