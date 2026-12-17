"""YAML reading and writing. Every YAML file the project writes goes through ``dump_yaml``.

No torch/numpy import: the config loader uses this module, and loading a config stays cheap.
"""

import os

import yaml

_YAML_SCALARS = (str, int, float, bool, type(None))


def load_yaml(path: str):
    with open(path) as f:
        return yaml.safe_load(f)


def to_yaml_safe(data):
    """Recursively convert tensors, NumPy arrays/scalars, tuples and sets into plain Python types
    that ``yaml.safe_dump`` accepts. Anything else that isn't a YAML scalar becomes its ``str()``."""
    if isinstance(data, dict):
        return {to_yaml_safe(k): to_yaml_safe(v) for k, v in data.items()}
    if isinstance(data, (list, tuple, set)):
        return [to_yaml_safe(v) for v in data]
    if isinstance(data, _YAML_SCALARS):
        return data
    if hasattr(data, "ndim") and hasattr(data, "tolist"):
        # torch tensors, NumPy arrays and NumPy scalars; .tolist() of a 0-d one is a scalar
        return to_yaml_safe(data.tolist())
    return str(data)


def dump_yaml(data, path: str) -> None:
    """Write plain YAML (no ``!!python`` tags, insertion order kept) atomically: the file appears
    complete or not at all."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(to_yaml_safe(data), f, default_flow_style=False, sort_keys=False)
    os.replace(tmp, path)
