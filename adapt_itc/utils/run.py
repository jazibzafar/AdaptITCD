"""Run directory and metadata bookkeeping (replaces the old per-run args.yaml)."""
import datetime
import os
import platform
import subprocess
from importlib import metadata as importlib_metadata
from typing import Any, Dict, Optional

from adapt_itc.config import save_config, to_plain
from adapt_itc.utils.io import make_yaml_safe, write_dict_to_yaml

CONFIG_FILENAME = "config.yaml"
METADATA_FILENAME = "metadata.yaml"
TRACKED_PACKAGES = ("torch", "torchvision", "lightning", "peft", "torchmetrics", "albumentations", "timm")


def make_run_dir(cfg) -> str:
    run_dir = os.path.join(cfg.paths.output_root, cfg.experiment.name)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _git(*args: str) -> Optional[str]:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        return subprocess.check_output(["git", "-C", repo, *args], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_info() -> Dict[str, Any]:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def package_versions() -> Dict[str, Optional[str]]:
    out = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def write_run_metadata(run_dir: str, cfg, adaptation_summary: Dict[str, Any]) -> None:
    """Write the resolved ``config.yaml`` and ``metadata.yaml`` (what a loader needs to rebuild the model)."""
    save_config(cfg, os.path.join(run_dir, CONFIG_FILENAME))
    meta = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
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
