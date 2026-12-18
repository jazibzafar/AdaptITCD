"""Collect every run under output_root into one CSV, one row per run dir.

    python scripts/collect.py --paths configs/paths/local.yaml -o results.csv
    python scripts/collect.py --paths configs/paths/local.yaml --group main_grid -o main_grid.csv

Columns: group, name, version, finished, seed_tag, backbone, weights, method, train_folds, a few
hyperparameters, sweep_index, then every results.yaml field flattened (test/..., selection.*,
efficiency.*), and run_dir. Unfinished runs (no results.yaml) are listed with finished = False.
The debug group is skipped unless --include-debug is given.
"""

import argparse
import csv
import os
import sys

from adapt_itc.io import ConfigError, RunDir, load_paths

DEBUG_GROUP = "debug"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--paths", required=True, help="machine paths YAML (its output_root is read)"
    )
    parser.add_argument(
        "--group",
        action="append",
        help="only runs of this group (repeatable); '' = runs without a group",
    )
    parser.add_argument(
        "--include-debug",
        action="store_true",
        help=f"include the {DEBUG_GROUP!r} group",
    )
    parser.add_argument("-o", "--out", required=True, help="CSV file to write")
    return parser.parse_args(argv)


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def run_row(run: RunDir, output_root: str) -> dict:
    cfg = run.read_config()
    rel = os.path.relpath(run.path, output_root)
    group = os.path.dirname(rel)
    dir_name = os.path.basename(rel)
    suffix = dir_name[len(cfg.name) :]  # "" or "_vN"
    meta = run.read_metadata() or {}
    results = run.read_results()
    sweep = meta.get("sweep") or {}  # metadata is a run file, not a config
    row = {
        "group": group,
        "name": cfg.name,
        "version": int(suffix[2:]) if suffix.startswith("_v") else 1,
        "finished": results is not None,
        "seed_tag": cfg.experiment.seed_tag,
        "backbone": cfg.model.backbone.name,
        "weights": cfg.model.backbone.weights,
        "method": cfg.adaptation.method,
        "train_folds": "".join(map(str, cfg.data.train_folds)),
        "lr": cfg.optim.lr,
        "layer_decay": cfg.adaptation.layer_decay,
        "lora_rank": cfg.adaptation.lora.rank,
        "sweep_index": sweep.get("index"),
    }
    # selection.* and efficiency.* are nested; test metrics are already flat ("test/bbox_map").
    for section, values in (results or {}).items():
        row.update(values if section == "test" else _flatten(values, f"{section}."))
    row["run_dir"] = run.path
    return row


def collect(
    output_root: str, groups: list[str] | None, include_debug: bool
) -> list[dict]:
    rows = []
    for run in RunDir.find(output_root):
        group = os.path.dirname(os.path.relpath(run.path, output_root))
        if groups is not None and group not in groups:
            continue
        if group == DEBUG_GROUP and not include_debug and groups is None:
            continue
        try:
            rows.append(run_row(run, output_root))
        except (ConfigError, OSError) as e:
            print(f"Skipping {run.path}: {e}", file=sys.stderr)
    return rows


def write_csv(rows: list[dict], path: str) -> None:
    columns = list(dict.fromkeys(k for row in rows for k in row))  # first-seen order
    columns.remove("run_dir")
    columns.append("run_dir")
    tmp = f"{path}.tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def main(argv=None):
    args = parse_args(argv)
    output_root = load_paths(args.paths).output_root
    rows = collect(output_root, args.group, args.include_debug)
    if not rows:
        print(f"No runs found under {output_root}")
        return
    write_csv(rows, args.out)
    done = sum(r["finished"] for r in rows)
    print(f"{len(rows)} runs ({done} finished) -> {args.out}")


if __name__ == "__main__":
    main()
