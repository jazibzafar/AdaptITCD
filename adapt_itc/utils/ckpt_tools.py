import numpy as np
from collections import OrderedDict
import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from adapt_itc.utils.io import write_dict_to_yaml


def replace_prefix(text, prefix_add, prefix_rem):
    if text.startswith(prefix_rem):
        return prefix_add + text[len(prefix_rem):]
    return text


def model_replace_prefix(in_state_dict, prefix_add, prefix_rem):
    pairings = [
        (src_key, replace_prefix(src_key, prefix_add, prefix_rem))
        for src_key in in_state_dict.keys()
    ]
    if all(src_key == dest_key for src_key, dest_key in pairings):
        # Nothing to rename: return the input unchanged (used to return None, which crashed load_state_dict).
        return in_state_dict
    out_state_dict = {}
    for src_key, dest_key in pairings:
        # print(f"{src_key}  ==>  {dest_key}")
        out_state_dict[dest_key] = in_state_dict[src_key]
    return OrderedDict(out_state_dict)


def acc_event_to_dict(path_event, dict_in):
    ea = EventAccumulator(path_event).Reload()
    tags = ea.Tags()['scalars']

    for tag in tags:
        tag_values = []
        for event in ea.Scalars(tag):
            tag_values.append(event.value)
            # the conditional below ensures that singletons are not interpreted as lists.
            if len(tag_values) > 1:
                dict_in[tag] = tag_values
            else:
                dict_in[tag] = event.value
    return dict_in


def event_to_yml(path):
    ignore = "hparams.yaml"
    stat_dict = {}
    for dname in os.listdir(path):
        if not dname == ignore:
            path_event = os.path.join(path, dname)
            acc_event_to_dict(path_event, stat_dict)
    write_file = os.path.join(path, "stats.yaml")
    write_dict_to_yaml(write_file, stat_dict)
