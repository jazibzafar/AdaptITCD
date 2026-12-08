"""Experiment configuration: YAML files loaded into nested ``DotDict``s.

Usage::

    cfg = load_config(["configs/paths/local.yaml", "configs/experiments/maskrcnn_oamtcd.yaml"],
                      overrides=["adaptation.method=lora", "data.split=quarter"])
    cfg.model.backbone.name  # -> "resnet50"

Files are deep-merged in order (later files win), then ``key.sub=value`` overrides are applied.
Override values are parsed with ``yaml.safe_load`` so ``1e-4``, ``true``, ``[0, 1]`` and ``null``
get their natural types.

Caveats of ``DotDict`` that this module guards against:
  * a mistyped attribute silently reads as ``None`` -> ``validate`` checks the required keys;
  * ``yaml.dump`` of a ``DotDict`` emits a ``!!python/object`` tag -> ``save_config`` dumps plain dicts.
"""
import copy
import re
from typing import Any, Iterable, Optional

import yaml

from adapt_itc.utils.misc import DotDict

REQUIRED_KEYS = (
    "task",
    "experiment.seed_tag",
    "paths.output_root",
    "data.root",
    "data.split",
    "data.splits",
    "data.batch_size",
    "data.num_workers",
    "model.num_classes",
    "model.img_size",
    "model.backbone.name",
    "adaptation.method",
    "optim.lr",
    "optim.weight_decay",
    "trainer.max_epochs",
)

ADAPTATION_METHODS = ("full", "frozen", "lora")

_SCI_FLOAT = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def to_dotdict(obj: Any) -> Any:
    """Recursively convert dicts (and dicts inside lists) to ``DotDict``."""
    if isinstance(obj, dict):
        return DotDict({k: to_dotdict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [to_dotdict(v) for v in obj]
    return obj


def to_plain(obj: Any) -> Any:
    """Recursively convert ``DotDict``s back to plain dicts (safe for ``yaml.safe_dump``)."""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj


def coerce_sci_floats(obj: Any) -> Any:
    """PyYAML (YAML 1.1) reads ``1e-4`` (no dot) as a string. Turn such strings into floats."""
    if isinstance(obj, dict):
        return {k: coerce_sci_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [coerce_sci_floats(v) for v in obj]
    if isinstance(obj, str) and _SCI_FLOAT.match(obj):
        return float(obj)
    return obj


def deep_merge(base: dict, other: dict) -> dict:
    """Return a new dict with ``other`` merged into ``base``; nested dicts are merged, everything else replaced."""
    out = copy.deepcopy(dict(base))
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_override(cfg: dict, override: str) -> None:
    """Apply one ``a.b.c=value`` override in place. Intermediate dicts are created if missing."""
    if "=" not in override:
        raise ValueError(f"Override must look like key.sub=value, got: {override!r}")
    key, raw = override.split("=", 1)
    value = yaml.safe_load(raw) if raw != "" else None
    value = coerce_sci_floats(value)
    parts = key.strip().split(".")
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def get_by_path(cfg: dict, dotted: str, default: Any = KeyError) -> Any:
    node = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            if default is KeyError:
                raise KeyError(dotted)
            return default
        node = node[p]
    return node


def validate(cfg: dict, required: Iterable[str] = REQUIRED_KEYS) -> None:
    missing = [k for k in required if get_by_path(cfg, k, default=None) is None]
    if missing:
        raise KeyError(f"Missing required config keys: {missing}")
    method = cfg["adaptation"]["method"]
    if method not in ADAPTATION_METHODS:
        raise ValueError(f"adaptation.method must be one of {ADAPTATION_METHODS}, got {method!r}")
    split = cfg["data"]["split"]
    if split not in cfg["data"]["splits"]:
        raise ValueError(f"data.split={split!r} is not defined in data.splits ({list(cfg['data']['splits'])})")


def resolve(cfg: dict) -> dict:
    """Fill derived values so the saved config is fully explicit."""
    exp = cfg.setdefault("experiment", {})
    if exp.get("seed") is None:
        seeds = exp.get("seeds") or {}
        if exp["seed_tag"] not in seeds:
            raise KeyError(f"experiment.seed is null and seed_tag {exp['seed_tag']!r} is not in experiment.seeds")
        exp["seed"] = seeds[exp["seed_tag"]]
    if not exp.get("name"):
        # Same folder naming as the old SimplifiedMaskRCNN runs: {seed}_{arch}_{strategy}_{split}
        exp["name"] = "_".join([
            str(exp["seed_tag"]),
            cfg["model"]["backbone"]["name"],
            cfg["adaptation"]["method"],
            cfg["data"]["split"],
        ])

    backbone = cfg["model"]["backbone"]
    if backbone.get("pretrained") and not backbone.get("checkpoint"):
        ckpts = (cfg.get("paths") or {}).get("backbone_checkpoints") or {}
        if backbone["name"] not in ckpts:
            raise KeyError(f"model.backbone.pretrained is true but no checkpoint for {backbone['name']!r} "
                           f"in paths.backbone_checkpoints")
        backbone["checkpoint"] = ckpts[backbone["name"]]
    if not backbone.get("pretrained"):
        backbone["checkpoint"] = None
    return cfg


def load_config(paths: Iterable[str], overrides: Optional[Iterable[str]] = None, do_resolve: bool = True) -> DotDict:
    merged: dict = {}
    for p in paths:
        with open(p, "r") as f:
            merged = deep_merge(merged, coerce_sci_floats(yaml.safe_load(f) or {}))
    for o in overrides or []:
        apply_override(merged, o)
    validate(merged)
    if do_resolve:
        resolve(merged)
    return to_dotdict(merged)


def save_config(cfg: dict, path: str) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(to_plain(cfg), f, default_flow_style=False, sort_keys=False)
