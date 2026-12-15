"""YAML writing: everything written must load back with yaml.safe_load."""

import numpy as np
import torch
import yaml

from adapt_itc.utils.io import make_yaml_safe, write_dict_to_yaml


def test_write_dict_to_yaml_is_safe_loadable(tmp_path):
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
    write_dict_to_yaml(f, data)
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
    assert make_yaml_safe(back) == back  # idempotent on plain data
