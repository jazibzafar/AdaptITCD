"""Run directories: the only code that creates them, names their files or writes into them.

    <output_root>/[<group>/]<name>[_vN]/
      config.yaml     what was asked: to_dict(cfg), no paths
      metadata.yaml   where and how it ran (git, packages, paths, weights file + sha256, GPU)
      model.pt        tested weights + config (written by io.model_io.save_model)
      results.yaml    test metrics, which weights were tested, efficiency. Written last: a run
                      without it did not finish
      tb/             TensorBoard
      checkpoints/    Lightning's best.ckpt while training; removed after model.pt is written

Every file is written to ``<file>.tmp`` and then renamed, so it is complete or absent.
"""

import datetime
import hashlib
import os
import platform
import shutil
import subprocess
from importlib import metadata as importlib_metadata
from typing import Any

from adapt_itc.io.config import Config, config_from_dict, to_dict, to_plain
from adapt_itc.io.yaml import dump_yaml, load_yaml

TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "lightning",
    "peft",
    "torchmetrics",
    "pycocotools",
    "albumentations",
    "numpy",
)


class RunDir:
    CONFIG = "config.yaml"
    METADATA = "metadata.yaml"
    MODEL = "model.pt"
    RESULTS = "results.yaml"
    TB = "tb"
    CHECKPOINTS = "checkpoints"

    def __init__(self, path: str):
        self.path = os.path.abspath(path)

    def __repr__(self) -> str:
        return f"RunDir({self.path!r})"

    @classmethod
    def create(cls, cfg: Config) -> RunDir:
        """Claim a new directory: ``output_root/[group/]<name>``, else ``<name>_v2``, ``_v3``, ...

        An existing directory (even an empty one) is never reused. ``os.makedirs`` without
        ``exist_ok`` claims the name atomically, so concurrent jobs can't share a directory.
        """
        parent = os.path.join(cfg.paths.output_root, cfg.experiment.group or "")
        os.makedirs(parent, exist_ok=True)
        base = os.path.join(parent, cfg.name)
        candidate, version = base, 1
        while True:
            try:
                os.makedirs(candidate)
                return cls(candidate)
            except FileExistsError:
                version += 1
                candidate = f"{base}_v{version}"

    @classmethod
    def find(cls, output_root: str) -> list[RunDir]:
        """Every run dir under ``output_root`` (``<name>`` or ``<group>/<name>``), sorted by path.

        A run dir is a directory with a ``config.yaml``."""
        runs = []
        if not os.path.isdir(output_root):
            return runs
        for entry in sorted(os.scandir(output_root), key=lambda e: e.name):
            if not entry.is_dir():
                continue
            if os.path.isfile(os.path.join(entry.path, cls.CONFIG)):
                runs.append(cls(entry.path))
                continue
            for sub in sorted(os.scandir(entry.path), key=lambda e: e.name):
                if sub.is_dir() and os.path.isfile(os.path.join(sub.path, cls.CONFIG)):
                    runs.append(cls(sub.path))
        return runs

    @classmethod
    def open(cls, path: str) -> RunDir:
        """An existing run: its directory, or a file inside it (e.g. its ``model.pt``)."""
        if os.path.isfile(path):
            path = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(path):
            raise FileNotFoundError(f"not a run directory or a file in one: {path}")
        return cls(path)

    # ------------------------------------------------------------------ file names

    @property
    def config_file(self) -> str:
        return os.path.join(self.path, self.CONFIG)

    @property
    def metadata_file(self) -> str:
        return os.path.join(self.path, self.METADATA)

    @property
    def model_file(self) -> str:
        return os.path.join(self.path, self.MODEL)

    @property
    def results_file(self) -> str:
        return os.path.join(self.path, self.RESULTS)

    @property
    def tb_dir(self) -> str:
        return os.path.join(self.path, self.TB)

    @property
    def ckpt_dir(self) -> str:
        return os.path.join(self.path, self.CHECKPOINTS)

    @property
    def finished(self) -> bool:
        return os.path.exists(self.results_file)

    # ------------------------------------------------------------------ readers

    def read_config(self) -> Config:
        """The run's config (``paths`` is None)."""
        return config_from_dict(load_yaml(self.config_file))

    def read_metadata(self) -> dict | None:
        return (
            load_yaml(self.metadata_file)
            if os.path.exists(self.metadata_file)
            else None
        )

    def read_results(self) -> dict | None:
        """``results.yaml``, or None if the run didn't finish."""
        return load_yaml(self.results_file) if self.finished else None

    # ------------------------------------------------------------------ writers

    def write_config(self, cfg: Config) -> None:
        dump_yaml(to_dict(cfg), self.config_file)

    def write_metadata(
        self,
        cfg: Config,
        adaptation_summary: dict[str, Any],
        sweep: dict[str, Any] | None = None,
    ) -> None:
        """``sweep``: ``{file, index, total}`` for a run from a sweep file, else None."""
        import torch  # here, not at module level: importing adapt_itc.io stays cheap

        weights_file = cfg.weights_file
        uses_cuda = cfg.trainer.accelerator != "cpu" and torch.cuda.is_available()
        meta = {
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "run_dir": self.path,
            "host": platform.node(),
            "git": _git_info(),
            "python": platform.python_version(),
            "packages": _package_versions(),
            "paths": to_plain(cfg.paths),
            "weights": {
                "source": cfg.model.backbone.weights,
                "file": weights_file,
                "sha256": _sha256(weights_file) if weights_file else None,
            },
            "gpu": torch.cuda.get_device_name(0) if uses_cuda else None,
            "cudnn": {
                "deterministic": torch.backends.cudnn.deterministic,
                "benchmark": torch.backends.cudnn.benchmark,
            },
            "parameters": adaptation_summary,
            "sweep": sweep,
        }
        dump_yaml(meta, self.metadata_file)

    def write_results(
        self,
        *,
        test: dict[str, float],
        selection: dict[str, Any],
        efficiency: dict[str, Any],
    ) -> None:
        """Write ``results.yaml``. Call it last: its presence marks the run as finished."""
        dump_yaml(
            {"test": test, "selection": selection, "efficiency": efficiency},
            self.results_file,
        )

    def remove_checkpoints(self) -> None:
        """Delete the temporary Lightning checkpoints (after ``model.pt`` is written)."""
        shutil.rmtree(self.ckpt_dir, ignore_errors=True)


def _git(*args: str) -> str | None:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        return subprocess.check_output(
            ["git", "-C", repo, *args], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except OSError, subprocess.CalledProcessError:
        return None


def _git_info() -> dict[str, Any]:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def _package_versions() -> dict[str, str | None]:
    out = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
