"""Run directory and metadata bookkeeping."""

import datetime
import os
import platform
import subprocess
from importlib import metadata as importlib_metadata
from typing import Any

from adapt_itc.config import save_config, to_plain
from adapt_itc.utils.io import make_yaml_safe, write_dict_to_yaml

CONFIG_FILENAME = "config.yaml"
METADATA_FILENAME = "metadata.yaml"
TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "lightning",
    "peft",
    "torchmetrics",
    "albumentations",
    "timm",
)


BEST_CKPT_NAME = "best"  # -> best.ckpt
LAST_CKPT_NAME = "last"  # -> last.ckpt (Lightning's save_last name)


def make_run_dir(cfg) -> str:
    """Create a new run dir: ``output_root/<experiment.name>``, or ``<name>_v2``, ``_v3``, ... if taken.

    One run per directory: an existing directory (even an empty one) is never reused, so checkpoints,
    config and metrics in a directory always come from the same run. ``os.makedirs`` without
    ``exist_ok`` claims the name atomically, so concurrent jobs can't share a directory.
    """
    base = os.path.join(cfg.paths.output_root, cfg.experiment.name)
    candidate, version = base, 1
    while True:
        try:
            os.makedirs(candidate)
            return candidate
        except FileExistsError:
            version += 1
            candidate = f"{base}_v{version}"


def _git(*args: str) -> str | None:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        return subprocess.check_output(
            ["git", "-C", repo, *args], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_info() -> dict[str, Any]:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def package_versions() -> dict[str, str | None]:
    out = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def write_run_metadata(run_dir: str, cfg, adaptation_summary: dict[str, Any]) -> None:
    """Write the resolved ``config.yaml`` and ``metadata.yaml`` (what a loader needs to rebuild the model)."""
    save_config(cfg, os.path.join(run_dir, CONFIG_FILENAME))
    meta = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "run_dir": os.path.abspath(run_dir),
        "host": platform.node(),
        "node": cfg.experiment.get("node"),
        "git": git_info(),
        "python": platform.python_version(),
        "packages": package_versions(),
        "task": cfg.task,
        "backbone": {
            "name": cfg.model.backbone.name,
            "pretrained": bool(cfg.model.backbone.get("pretrained")),
            "checkpoint": cfg.model.backbone.get("checkpoint"),
        },
        "adaptation": to_plain(adaptation_summary),
    }
    write_dict_to_yaml(os.path.join(run_dir, METADATA_FILENAME), make_yaml_safe(meta))
