"""YAML writing: everything written must load back with yaml.safe_load."""

import numpy as np
import torch
import yaml

from adapt_itc.io.yaml import dump_yaml, load_yaml, to_yaml_safe


def test_dump_yaml_is_safe_loadable(tmp_path):
    data = {
        "targets": ("qkv", "proj"),
        "nested": {"shape": (3, 4), "ids": {1, 2}},
        "np_float": np.float32(0.5),
        "np_int": np.int64(7),
        "np_bool": np.bool_(True),
        "tensor0": torch.tensor(2.5),
        "tensor1": torch.tensor([1, 2]),
        "array": np.arange(3),
        "path": tmp_path,  # arbitrary object -> str
        "none": None,
    }
    f = tmp_path / "out.yaml"
    dump_yaml(data, str(f))
    text = f.read_text()
    assert "!!python" not in text
    back = yaml.safe_load(text)
    assert back["targets"] == ["qkv", "proj"]
    assert back["nested"] == {"shape": [3, 4], "ids": [1, 2]}
    assert back["np_float"] == 0.5 and back["np_int"] == 7 and back["np_bool"] is True
    assert (
        back["tensor0"] == 2.5
        and back["tensor1"] == [1, 2]
        and back["array"] == [0, 1, 2]
    )
    assert back["path"] == str(tmp_path) and back["none"] is None
    assert to_yaml_safe(back) == back  # idempotent on plain data


def test_dump_yaml_keeps_order_and_leaves_no_tmp_file(tmp_path):
    f = tmp_path / "out.yaml"
    dump_yaml({"b": 1, "a": 2}, str(f))
    assert list(load_yaml(str(f))) == ["b", "a"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.yaml"]
