import csv
import shutil

import numpy as np
import torch
import yaml


def yaml_to_dict_parser(file):
    with open(file) as f:
        yml_params = yaml.safe_load(f)
    return yml_params


def write_dict_to_yaml(yaml_file, dict_in, default_flow_style=False):
    """Write plain YAML (no ``!!python/...`` tags), so ``yaml.safe_load`` can always read it back."""
    with open(yaml_file, "w") as outfile:
        yaml.safe_dump(
            make_yaml_safe(dict_in), outfile, default_flow_style=default_flow_style
        )


_YAML_SCALARS = (str, int, float, bool, type(None))


def make_yaml_safe(data):
    """
    Recursively converts Tensors, NumPy arrays/scalars and tuples into plain Python types that
    ``yaml.safe_dump`` accepts. Anything else that isn't a YAML scalar becomes its ``str()``.
    """
    if isinstance(data, dict):
        return {make_yaml_safe(k): make_yaml_safe(v) for k, v in data.items()}
    if isinstance(data, (list, tuple, set)):
        return [make_yaml_safe(v) for v in data]
    if isinstance(data, (torch.Tensor, np.ndarray)):
        # If it's a single value, convert to scalar; otherwise convert to a list
        return make_yaml_safe(data.tolist() if data.ndim > 0 else data.item())
    if isinstance(data, np.generic):  # numpy ints, floats, bools
        return data.item()
    if isinstance(data, _YAML_SCALARS):
        return data
    return str(data)


def write_dict_to_csv(file_to_write, dict_to_write):
    with open(file_to_write, "w") as csv_file:
        writer = csv.writer(csv_file)
        for key, value in dict_to_write.items():
            writer.writerow([key, value])


def copy_and_rename(src_path, dest_path, old_name, new_name):
    # Copy the file
    shutil.copy(src_path, dest_path)
    # Rename the copied file
    new_path = f"{dest_path}/{new_name}"
    shutil.move(f"{dest_path}/{old_name}", new_path)
