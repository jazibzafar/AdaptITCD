"""Experiment configuration: the schema, every default, and loading.

This is the only place a config default is written. Configs are frozen dataclasses: they have no
``.get()``, so library code can't add its own defaults, and nothing can change them after loading.

Loading::

    cfg = load_config("configs/paths/local.yaml", "configs/experiments/maskrcnn_oamtcd.yaml")
    cfgs = load_sweep("configs/paths/local.yaml", "configs/sweeps/main_grid.yaml")

A config file may start with ``base: <path>`` (relative to the file; may chain) and is deep-merged
over its base. A ``grid:`` of dotted keys -> lists expands into the cartesian product (last key
varies fastest); a grid value may be a whole section (dict), deep-merged. Paths come only from the
paths file and are never saved with the config (``to_dict`` drops them).

See docs/io_config_redesign.md.
"""

import copy
import dataclasses
import difflib
import itertools
import os
import re
import types
import typing
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field
from typing import Any, ClassVar, Literal

from adapt_itc.datasets.constants import NUM_FOLDS
from adapt_itc.io.yaml import load_yaml


class ConfigError(ValueError):
    """A config that can't be loaded: unknown key, wrong type, missing value, failed check."""


# --------------------------------------------------------------------------- tables

SEEDS = {"s1": 1234, "s2": 4319, "s3": 6147}

# Default LoRA targets per backbone (module-name suffixes inside the body). Used when a config
# doesn't set adaptation.lora.target_modules. Keys must match the backbone registry.
LORA_TARGETS = {
    "resnet50": ("conv1", "conv2", "conv3"),
    # attention (via LoRAAwareShiftedWindowAttentionV2) and MLP linears
    "swin_v2_b": ("qkv", "proj", "mlp.0", "mlp.3"),
    "convnext_small": ("pwconv1", "pwconv2"),
}

# Training micro-batch per backbone (data.batch_size when a config doesn't set it): the largest
# that fits an 11 GB card at 1024 px, fp16, on the densest tile, for every method. Gradient
# accumulation fills it up to data.effective_batch_size. See docs/hparam_search_design.md.
MICRO_BATCH = {
    "resnet50": 2,
    "swin_v2_b": 1,
    "convnext_small": 2,
}

# Tuned optim.lr per (backbone, method), filled in by the LR search (docs/hparam_search_design.md).
# Used when a config doesn't set optim.lr; a pair without an entry gets OptimCfg's default.
TUNED_LR: dict[tuple[str, str], float] = {}

FPN_LEVELS = 4  # every backbone returns 4 feature maps (strides 4-32); the FPN adds no pool level


# --------------------------------------------------------------------------- schema


@dataclass(frozen=True)
class ExperimentCfg:
    seed_tag: str  # a key of SEEDS
    group: str | None = None  # parent folder under output_root

    def __post_init__(self):
        if self.seed_tag not in SEEDS:
            raise ConfigError(
                f"seed_tag: {self.seed_tag!r} is not one of {sorted(SEEDS)}"
            )

    @property
    def seed(self) -> int:
        return SEEDS[self.seed_tag]


@dataclass(frozen=True)
class PathsCfg:
    """Machine-specific locations, from the --paths file only."""

    output_root: str
    data_root: str
    backbone_weights: Mapping[
        str, Mapping[str, str]
    ]  # backbone -> weight source -> file


@dataclass(frozen=True)
class DataCfg:
    train_folds: tuple[int, ...]
    # Micro-batch. If a config omits it, the loader fills MICRO_BATCH[backbone].
    batch_size: int
    val_folds: tuple[int, ...] = (4,)
    # Images per optimizer step: gradient accumulation of effective_batch_size / batch_size
    # micro-batches.
    effective_batch_size: int = 4
    num_workers: int = 8

    @property
    def accumulate_grad_batches(self) -> int:
        return self.effective_batch_size // self.batch_size

    def __post_init__(self):
        if self.batch_size < 1:
            raise ConfigError(f"batch_size: must be >= 1, got {self.batch_size}")
        if self.effective_batch_size % self.batch_size:
            raise ConfigError(
                f"effective_batch_size: {self.effective_batch_size} is not a multiple of "
                f"batch_size {self.batch_size}"
            )
        for name in ("train_folds", "val_folds"):
            folds = getattr(self, name)
            if not folds:
                raise ConfigError(f"{name}: must not be empty")
            if len(set(folds)) != len(folds):
                raise ConfigError(f"{name}: repeated fold in {list(folds)}")
            bad = [f for f in folds if not 0 <= f < NUM_FOLDS]
            if bad:
                raise ConfigError(f"{name}: folds {bad} outside 0..{NUM_FOLDS - 1}")
        overlap = set(self.train_folds) & set(self.val_folds)
        if overlap:
            raise ConfigError(f"val_folds: {sorted(overlap)} also in train_folds")


@dataclass(frozen=True)
class BackboneCfg:
    name: str  # a backbone registry key, e.g. "convnext_small"
    weights: str | None  # a weight-source name of that backbone, or None = random init

    @property
    def pretrained(self) -> bool:
        return self.weights is not None


# --- Architecture-specific model sections. `model.arch` picks one from ARCH_CONFIGS. ---


@dataclass(frozen=True)
class FPNCfg:
    out_channels: int = 256


@dataclass(frozen=True)
class RPNCfg:
    # Anchor sizes per FPN level (strides 4, 8, 16, 32), the same count on every level: 3 per
    # level, round(16 * 2.5 ** (level + j / 3)). From scripts/hparams/anchor_stats.py: 81% of
    # the training boxes get an anchor with IoU >= 0.7 (torchvision's 32..256, one per level: 35%).
    anchor_sizes: tuple[tuple[int, ...], ...] = (
        (16, 22, 29),
        (40, 54, 74),
        (100, 136, 184),
        (250, 339, 461),
    )
    aspect_ratios: tuple[float, ...] = (0.5, 1.0, 2.0)
    nms_thresh: float = 0.7
    fg_iou_thresh: float = 0.7
    bg_iou_thresh: float = 0.3
    batch_size_per_image: int = 256
    positive_fraction: float = 0.5
    pre_nms_top_n_train: int = 2000
    pre_nms_top_n_test: int = 1000
    post_nms_top_n_train: int = 2000
    post_nms_top_n_test: int = 1000
    score_thresh: float = 0.0


@dataclass(frozen=True)
class ROIHeadsCfg:
    score_thresh: float = 0.05
    nms_thresh: float = 0.5
    detections_per_img: int = (
        200  # <= training/metrics.MAX_DETECTIONS (OAM-TCD tiles: up to 193 trees)
    )
    fg_iou_thresh: float = 0.5
    bg_iou_thresh: float = 0.5
    batch_size_per_image: int = 512
    positive_fraction: float = 0.25
    mask_threshold: float = 0.5  # binarizes predicted masks (evaluation, predict.py)


@dataclass(frozen=True)
class MaskRCNNCfg:
    TASK: ClassVar[str] = "instance_seg"

    arch: Literal["maskrcnn"]
    backbone: BackboneCfg
    img_size: int = 1024  # GeneralizedRCNNTransform min_size = max_size
    neck: FPNCfg = field(default_factory=FPNCfg)
    rpn: RPNCfg = field(default_factory=RPNCfg)
    roi_heads: ROIHeadsCfg = field(default_factory=ROIHeadsCfg)

    def __post_init__(self):
        sizes = [list(level) for level in self.rpn.anchor_sizes]
        if len(sizes) != FPN_LEVELS:
            raise ConfigError(
                f"rpn.anchor_sizes: needs one list of sizes per FPN level ({FPN_LEVELS}), "
                f"got {sizes}"
            )
        # torchvision's RPN head predicts the same number of anchors at every level
        if not sizes[0] or any(len(level) != len(sizes[0]) for level in sizes):
            raise ConfigError(
                f"rpn.anchor_sizes: every FPN level needs the same, non-zero number of "
                f"sizes, got {sizes}"
            )


# arch name -> its model section. Builders live in adapt_itc.models.archs.ARCHS (same keys).
ARCH_CONFIGS: dict[str, type] = {"maskrcnn": MaskRCNNCfg}
ModelCfg = MaskRCNNCfg  # in general: any value of ARCH_CONFIGS


@dataclass(frozen=True)
class LoraCfg:
    target_modules: tuple[
        str, ...
    ]  # if a config omits it, the loader fills LORA_TARGETS[backbone]
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05


@dataclass(frozen=True)
class AdaptationCfg:
    method: Literal["full", "frozen", "lora"]
    lora: LoraCfg  # always present (filled by the loader); used by lora
    layer_decay: float = 0.75  # LLRD, used by full
    # LLRD depth: LR_i = lr * layer_decay ** (llrd_num_layers - 1 - i). Body layers have ids
    # 0..4; everything outside the body gets the top id. Above 6, the whole body's LR is scaled
    # down by a further layer_decay ** (llrd_num_layers - 6); 6 is the original schedule.
    llrd_num_layers: int = 6


@dataclass(frozen=True)
class OptimCfg:
    """AdamW. Its betas and eps are PyTorch's defaults (deliberately not configurable)."""

    lr: float = 1e-4  # if a config omits it, the loader fills TUNED_LR[(backbone, method)] if any
    weight_decay: float = 0.05
    warmup_frac: float = 0.1


@dataclass(frozen=True)
class MonitorCfg:
    metric: str = "val/bbox_map_50"  # one of the task engine's VAL_METRICS
    mode: Literal["min", "max"] = "max"


@dataclass(frozen=True)
class TrainerCfg:
    accelerator: str = "gpu"
    devices: int = 1
    # Training length N in optimizer steps, whatever the split (warmup + cosine to max_steps).
    # Provisional: ~50 epochs of folds 0-3 at effective batch 4, until the reference run measures N.
    max_steps: int = 140_000
    # Validations per run, about every max_steps / num_val_checks optimizer steps, so
    # early-stopping patience means the same for any max_steps. The last training step is
    # always validated (callbacks.ValidateAtMaxSteps).
    num_val_checks: int = 10
    precision: str = "16-mixed"
    log_every_n_steps: int = 100
    fast_dev_run: bool = False
    monitor: MonitorCfg = field(
        default_factory=MonitorCfg
    )  # best checkpoint + early stopping
    early_stopping_patience: int | None = 3  # in validation checks; None = off

    @property
    def val_every_n_steps(self) -> int:
        return self.max_steps // self.num_val_checks

    def __post_init__(self):
        if self.num_val_checks < 1:
            raise ConfigError(
                f"num_val_checks: must be >= 1, got {self.num_val_checks}"
            )
        if self.max_steps < 1 or self.max_steps % self.num_val_checks:
            raise ConfigError(
                f"max_steps: {self.max_steps} must be a positive multiple of num_val_checks "
                f"({self.num_val_checks})"
            )


@dataclass(frozen=True)
class Config:
    experiment: ExperimentCfg
    paths: PathsCfg | None  # None only for a config read back from a run
    data: DataCfg
    model: ModelCfg
    adaptation: AdaptationCfg
    optim: OptimCfg = field(default_factory=OptimCfg)
    trainer: TrainerCfg = field(default_factory=TrainerCfg)

    @property
    def task(self) -> str:
        """Selects the engine; follows from the architecture."""
        return self.model.TASK

    @property
    def name(self) -> str:
        """Run name, e.g. ``s1_swin_v2_b.satlas_aerial_lora_f0123``."""
        bb = self.model.backbone
        folds = "".join(map(str, self.data.train_folds))
        return (
            f"{self.experiment.seed_tag}_{bb.name}.{bb.weights or 'scratch'}"
            f"_{self.adaptation.method}_f{folds}"
        )

    @property
    def weights_file(self) -> str | None:
        """The backbone checkpoint file on this machine, or None for random init."""
        bb = self.model.backbone
        if bb.weights is None:
            return None
        if self.paths is None:
            raise ConfigError(
                "this config has no paths (read back from a run); can't resolve the weights file"
            )
        return self.paths.backbone_weights[bb.name][bb.weights]


# --------------------------------------------------------------------------- dict <-> dataclass

_SCI_FLOAT = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def _join(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def _type_name(tp) -> str:
    return getattr(tp, "__name__", None) or str(tp).replace("typing.", "")


def _convert(tp, value, where: str, errors: list[str]):
    """Check ``value`` against the type hint ``tp`` and convert it; append problems to ``errors``."""
    origin = typing.get_origin(tp)

    if tp is Any:
        return value
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, value, where, errors)
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(tp)
        if value is None:
            if type(None) in args:
                return None
            errors.append(f"{where}: must not be null")
            return None
        options = [a for a in args if a is not type(None)]
        for option in options:
            trial: list[str] = []
            out = _convert(option, value, where, trial)
            if not trial:
                return out
        if len(options) == 1:
            errors.extend(trial)
        else:
            errors.append(
                f"{where}: {value!r} matches none of {[_type_name(o) for o in options]}"
            )
        return None
    if value is None:
        errors.append(f"{where}: must not be null (expected {_type_name(tp)})")
        return None
    if origin is Literal:
        allowed = typing.get_args(tp)
        # `True in (1,)` is true in Python; compare types too
        if not any(value == a and type(value) is type(a) for a in allowed):
            errors.append(f"{where}: {value!r} is not one of {list(allowed)}")
        return value
    if origin is tuple:
        item_tp = typing.get_args(tp)[0]
        if not isinstance(value, (list, tuple)):
            errors.append(f"{where}: expected a list, got {value!r}")
            return None
        return tuple(
            _convert(item_tp, v, f"{where}[{i}]", errors) for i, v in enumerate(value)
        )
    if origin in (dict, Mapping) or tp in (dict, Mapping):
        key_tp, val_tp = typing.get_args(tp) or (Any, Any)
        if not isinstance(value, dict):
            errors.append(f"{where}: expected a mapping, got {value!r}")
            return None
        out = {
            _convert(key_tp, k, f"{where}.{k}", errors): _convert(
                val_tp, v, f"{where}.{k}", errors
            )
            for k, v in value.items()
        }
        return types.MappingProxyType(out)
    if tp is bool:
        if not isinstance(value, bool):
            errors.append(f"{where}: expected true/false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"{where}: expected an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool):
            errors.append(f"{where}: expected a number, got {value!r}")
            return value
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str) and _SCI_FLOAT.match(value):
            return float(value)  # YAML 1.1 reads "1e-4" as a string
        errors.append(f"{where}: expected a number, got {value!r}")
        return value
    if tp is str:
        if not isinstance(value, str):
            errors.append(
                f"{where}: expected a string, got {value!r} (quote it in YAML)"
            )
        return value
    raise TypeError(f"{where}: unsupported type hint {tp!r} in the config schema")


def _from_dict(cls, data, where: str, errors: list[str]):
    if not isinstance(data, Mapping):
        errors.append(f"{where or 'config'}: expected a mapping, got {data!r}")
        return None
    if cls is Config and isinstance(data.get("model"), Mapping):
        arch = data["model"].get("arch")
        if arch not in ARCH_CONFIGS:
            errors.append(f"model.arch: {arch!r} is not one of {sorted(ARCH_CONFIGS)}")
            return None
    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in dataclasses.fields(cls) if f.init}
    for key in data:
        if key not in known:
            close = difflib.get_close_matches(str(key), list(known), n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            errors.append(f"{_join(where, str(key))}: unknown key{hint}")
    kwargs = {}
    for name, f in known.items():
        path = _join(where, name)
        if name in data:
            tp = hints[name]
            if cls is Config and name == "model":
                tp = ARCH_CONFIGS[data["model"]["arch"]]
            kwargs[name] = _convert(tp, data[name], path, errors)
        elif f.default is MISSING and f.default_factory is MISSING:
            errors.append(f"{path}: required")
    if errors:
        return None
    try:
        return cls(**kwargs)
    except ConfigError as e:
        errors.append(f"{_join(where, '')}{e}" if where else str(e))
        return None


def from_dict(cls, data: Mapping):
    """Build dataclass ``cls`` from plain nested dicts; raises ``ConfigError`` listing every problem."""
    errors: list[str] = []
    out = _from_dict(cls, data, "", errors)
    if errors:
        raise ConfigError("invalid config:\n  " + "\n  ".join(errors))
    return out


def to_plain(obj):
    """A config object (or any part of one) as plain dicts, lists and scalars."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj


def to_dict(cfg: Config) -> dict:
    """Plain nested dicts/lists for config.yaml and model.pt. ``paths`` is left out: it's
    machine-specific, and a saved config must load on any machine."""
    out = to_plain(cfg)
    out.pop("paths")
    return out


def config_from_dict(data: Mapping, paths: PathsCfg | None = None) -> Config:
    """A Config from a saved ``to_dict`` (config.yaml, model.pt), optionally with this machine's paths."""
    cfg = from_dict(Config, {**data, "paths": to_plain(paths) if paths else None})
    validate(cfg)
    return cfg


# --------------------------------------------------------------------------- checks


def validate(cfg: Config) -> None:
    """Checks that need more than one section, the backbone registry or the task engine."""
    from adapt_itc.models.backbones.registry import get_backbone_spec
    from adapt_itc.training.engines import ENGINES

    errors = []
    bb = cfg.model.backbone
    try:
        spec = get_backbone_spec(bb.name)
    except KeyError as e:
        raise ConfigError(f"model.backbone.name: {e.args[0]}") from None

    if bb.weights is not None:
        if bb.weights not in spec.weight_sources:
            errors.append(
                f"model.backbone.weights: {bb.weights!r} is not a weight source of {bb.name} "
                f"({sorted(spec.weight_sources)})"
            )
        elif cfg.paths is not None:
            files = cfg.paths.backbone_weights.get(bb.name, {})
            if bb.weights not in files:
                errors.append(
                    f"model.backbone.weights: no file for {bb.name}.{bb.weights} in the paths "
                    f"file (paths.backbone_weights.{bb.name})"
                )

    top_body_id = spec.num_body_layers - 1
    if cfg.adaptation.llrd_num_layers < top_body_id + 2:
        errors.append(
            f"adaptation.llrd_num_layers: {cfg.adaptation.llrd_num_layers} is too small for "
            f"{bb.name}, whose body uses LLRD ids 0..{top_body_id} (needs >= {top_body_id + 2})"
        )

    if cfg.task not in ENGINES:
        errors.append(f"model.arch: task {cfg.task!r} has no engine")
    else:
        val_metrics = ENGINES[cfg.task].VAL_METRICS
        if cfg.trainer.monitor.metric not in val_metrics:
            errors.append(
                f"trainer.monitor.metric: {cfg.trainer.monitor.metric!r} is not logged by the "
                f"{cfg.task} engine ({list(val_metrics)})"
            )

    if errors:
        raise ConfigError("invalid config:\n  " + "\n  ".join(errors))


# --------------------------------------------------------------------------- files


def deep_merge(base: Mapping, other: Mapping) -> dict:
    """A new dict with ``other`` merged into ``base``: nested dicts merge, anything else replaces."""
    out = copy.deepcopy(dict(base))
    for k, v in other.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_chain(path: str, seen: tuple[str, ...] = ()) -> dict:
    """A config file merged over its ``base:`` chain."""
    path = os.path.abspath(path)
    if path in seen:
        raise ConfigError(f"base: cycle through {path}")
    data = load_yaml(path) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    base = data.pop("base", None)
    if base is None:
        return data
    base_path = os.path.join(os.path.dirname(path), base)
    return deep_merge(_read_chain(base_path, (*seen, path)), data)


def _read_paths(paths_file: str) -> dict:
    data = load_yaml(paths_file) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{paths_file}: expected a mapping at the top level")
    return data


def _fill_dependent_defaults(data: dict) -> None:
    """Defaults that depend on another field, filled into the plain dict before conversion."""
    name = (data.get("model") or {}).get("backbone", {}).get("name")
    if name is None:
        return  # reported as missing by from_dict
    if name not in LORA_TARGETS:
        raise ConfigError(
            f"invalid config:\n  model.backbone.name: unknown backbone {name!r}; "
            f"available: {sorted(LORA_TARGETS)}"
        )
    adaptation = data.setdefault("adaptation", {})
    if isinstance(adaptation, dict):
        lora = adaptation.setdefault("lora", {})
        if isinstance(lora, dict) and "target_modules" not in lora:
            lora["target_modules"] = list(LORA_TARGETS[name])
    section = data.get("data")
    if isinstance(section, dict) and "batch_size" not in section:
        section["batch_size"] = MICRO_BATCH[name]
    method = adaptation.get("method") if isinstance(adaptation, dict) else None
    optim = data.setdefault("optim", {})
    if isinstance(optim, dict) and "lr" not in optim and (name, method) in TUNED_LR:
        optim["lr"] = TUNED_LR[(name, method)]


def build_config(data: Mapping, paths: Mapping) -> Config:
    """A Config from plain dicts (an experiment dict and a paths dict), as the loaders build it:
    dependent defaults filled in, every check run."""
    data = copy.deepcopy(data)
    data["paths"] = paths
    _fill_dependent_defaults(data)
    cfg = from_dict(Config, data)
    validate(cfg)
    return cfg


def _set_dotted(data: dict, dotted: str, value) -> None:
    node = data
    parts = dotted.split(".")
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    last = parts[-1]
    if isinstance(value, Mapping) and isinstance(node.get(last), Mapping):
        node[last] = deep_merge(node[last], value)
    else:
        node[last] = copy.deepcopy(value)


def _compose(config_file: str) -> tuple[dict, dict | None]:
    data = _read_chain(config_file)
    if "paths" in data:
        raise ConfigError(
            f"{config_file}: config files may not contain 'paths' (they come from --paths)"
        )
    grid = data.pop("grid", None)
    if grid is not None:
        if not isinstance(grid, dict) or not grid:
            raise ConfigError(
                "grid: expected a non-empty mapping of dotted keys to lists"
            )
        for key, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ConfigError(f"grid.{key}: expected a non-empty list")
    return data, grid


def load_config(paths_file: str, config_file: str) -> Config:
    """One run's config. A file with ``grid:`` is a sweep: use ``load_sweep``."""
    data, grid = _compose(config_file)
    if grid is not None:
        raise ConfigError(f"{config_file} has a grid: load it with load_sweep")
    return build_config(data, _read_paths(paths_file))


def load_paths(paths_file: str) -> PathsCfg:
    """Just the machine paths (e.g. for tools that read output_root), checked like in a config."""
    return from_dict(PathsCfg, _read_paths(paths_file))


def has_grid(config_file: str) -> bool:
    """Whether the file (or a base it inherits from) has a ``grid:``, i.e. is a sweep."""
    return _compose(config_file)[1] is not None


def load_sweep(paths_file: str, config_file: str) -> list[Config]:
    """Every combination of the file's ``grid:`` (or just the one config if there is none).

    All combinations are built and validated before returning, so a bad value fails at once."""
    data, grid = _compose(config_file)
    paths = _read_paths(paths_file)
    if grid is None:
        return [build_config(data, paths)]
    keys = list(grid)
    cfgs, errors = [], []
    for i, combo in enumerate(itertools.product(*grid.values())):
        d = copy.deepcopy(data)
        for key, value in zip(keys, combo):
            _set_dotted(d, key, value)
        try:
            cfgs.append(build_config(d, paths))
        except ConfigError as e:
            errors.append(f"[{i}] {dict(zip(keys, combo))}: {e}")
    if errors:
        raise ConfigError("invalid sweep combinations:\n" + "\n".join(errors))
    return cfgs
