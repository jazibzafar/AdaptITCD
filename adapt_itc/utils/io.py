import csv
import shutil

import yaml

from adapt_itc.io.yaml import to_yaml_safe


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


make_yaml_safe = to_yaml_safe  # moved to adapt_itc.io.yaml; this module goes in step 2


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
