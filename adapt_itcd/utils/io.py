import yaml
import csv
import shutil


def yaml_to_dict_parser(file):
    with open(file, 'r') as f:
        yml_params = yaml.safe_load(f)
    return yml_params


def write_dict_to_yaml(yaml_file, dict_in, default_flow_style=False):
    with open(yaml_file, 'w') as outfile:
        yaml.dump(dict_in, outfile, default_flow_style=default_flow_style)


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
