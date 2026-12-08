import yaml
import csv
import shutil
import torch
import numpy as np


def yaml_to_dict_parser(file):
    with open(file, 'r') as f:
        yml_params = yaml.safe_load(f)
    return yml_params


def write_dict_to_yaml(yaml_file, dict_in, default_flow_style=False):
    with open(yaml_file, 'w') as outfile:
        yaml.dump(dict_in, outfile, default_flow_style=default_flow_style)

def make_yaml_safe(data):
    """
    Recursively converts Tensors, NumPy arrays, and scalars into
    standard Python types safe for YAML serialization.
    """
    if isinstance(data, dict):
        return {k: make_yaml_safe(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [make_yaml_safe(v) for v in data]
    elif isinstance(data, tuple):
        return tuple(make_yaml_safe(v) for v in data)
    elif isinstance(data, (torch.Tensor, np.ndarray)):
        # If it's a single value, convert to scalar; otherwise convert to a list
        return data.tolist() if data.ndim > 0 else data.item()
    elif isinstance(data, (np.integer, np.floating)):
        return data.item()
    return data


def write_dict_to_csv(file_to_write, dict_to_write):
    with open(file_to_write, 'w') as csv_file:
        writer = csv.writer(csv_file)
        for key, value in dict_to_write.items():
            writer.writerow([key, value])


def copy_and_rename(src_path, dest_path, old_name, new_name):
    # Copy the file
    shutil.copy(src_path, dest_path)
    # Rename the copied file
    new_path = f"{dest_path}/{new_name}"
    shutil.move(f"{dest_path}/{old_name}", new_path)
