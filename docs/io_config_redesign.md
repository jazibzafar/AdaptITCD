# IO / config redesign

Status: **implemented** (2026-12-18, branch `redesign-io`). The text below is the design as
proposed; where the code differs, the deviations listed here win.
- Later schema changes (2026-12-19): the trainer is step-based (`max_steps`, `num_val_checks`
  replace `max_epochs`, `check_val_every_n_epoch`), `data` gained `effective_batch_size`
  (gradient accumulation), and the loader fills `data.batch_size` from `MICRO_BATCH` and
  `optim.lr` from `TUNED_LR`; `rpn.anchor_sizes` holds one tuple of sizes per FPN level. See
  `docs/hparam_search_design.md`; the schema below predates it.
- Step 0 (golden test): done.
- Step 1 (config + components): done.
- Step 2 (run IO): done.
- Step 3 (sweeps): done.
- Step 4 (docs, smoke run): done. README and the fixes log updated; smoke run on real
  data (GPU): train (`configs/debug/smoke.yaml`), `predict.py`, `collect.py`, and `--all` over a
  two-combination sweep.
- Deviations from the text below, decided while implementing step 3:
  - `train.py`: exactly one selected combination (`--index 17`, or a file without `grid:`) runs in
    the process; several (`--index 3,17,40-45`, `--all`) run one by one as child
    `train.py --index i` processes. Exit code 1 if any child failed.
  - `--list` prints `<index>  <group>/<name>`. A grid file without `--list`/`--index`/`--all` is
    an error.
  - `io.config` also has `has_grid(config_file)` (sweep or not, for `sweep:` in metadata) and
    `load_paths(paths_file)` (a checked `PathsCfg`, for `collect.py`).
  - `RunDir.find(output_root)` lists run dirs (`<name>` or `<group>/<name>` with a
    `config.yaml`); `read_config`/`read_metadata`/`read_results` read them. Dirs without
    `config.yaml` (all pre-redesign runs) are ignored; unreadable configs are skipped with a
    message.
  - `collect.py` columns: `group, name, version, finished, seed_tag, backbone, weights, method,
    train_folds, lr, layer_decay, lora_rank, sweep_index`, then `test/*`, `selection.*`,
    `efficiency.*`, and `run_dir` last. `--group` is repeatable (`''` = no group); naming
    `--group debug` includes the debug group too.
- Deviations from the text below, decided while implementing step 2:
  - `VAL_METRICS` lists every scalar bbox MAP output (`val/bbox_map`, `val/bbox_map_50`, ...,
    `val/bbox_mar_large`): validation already computes them, so any can be the monitor.
    `TEST_METRICS` is the same for `test/bbox_*` and `test/segm_*` (24 names). The per-class
    outputs of torchmetrics are not stored. MAP counts 200 detections per image (`mar_200`, not
    `mar_100`) and `roi_heads.detections_per_img` defaults to 200 (was 150); see the 2026-12-18
    entry in `docs/fixes_and_known_issues.md`.
  - `results.yaml` `efficiency`: `train_time_sec`, `epochs_run`, `steps_run`, `peak_vram_mb`,
    `peak_reserved_mb` (the peaks are `null` when not training on a GPU). `selection` always has
    `checkpoint`, `epoch`, `monitor`, `best_val_score` (`null` for `final`).
  - `write_metadata(cfg, adaptation_summary)` has no `sweep` argument yet: it comes with the
    sweep CLI in step 3. `metadata.gpu` is `null` when `trainer.accelerator` is `cpu`.
  - `predict.py --out` defaults to `prediction_<image>.png` next to the model.
    `inference/predict.draw_prediction` returns the drawing; the script writes the PNG.
  - `adapt_itc.io` re-exports `save_model`/`load_model` lazily (`model_io` imports torch and the
    model code, which imports `io.config`).
  - `config.to_plain` (was `_plain`) is public: `RunDir` uses it for the paths in `metadata.yaml`.
- Deviations from the text below, decided while implementing step 1:
  - `RPNCfg` also has `score_thresh: 0.0` (torchvision's `rpn_score_thresh`), so every MaskRCNN
    setting is explicit.
  - The task is a `TASK` class attribute of each arch config (`MaskRCNNCfg.TASK`), so
    `cfg.task` needs no torch import; `models/archs.py` maps arch -> builder only.
  - `build_config(data, paths)` builds a Config from plain dicts the way the loaders do (used by
    tests and notebooks).
  - Backbone builders take `pretrained: bool` (ConvNeXt skips its own init when weights will be
    loaded); `load_backbone_weights` loads into the wrapper's `.body`.

## Goals

1. Every default value is written in exactly one place.
2. Nothing changes a config after it is loaded.
3. All config and run IO (reading configs, creating run dirs, writing YAML, saving and loading
   models) lives in one package, `adapt_itc/io/`. Library code never builds output paths or writes
   files.
4. Typos and wrong types fail at load time, not halfway through training.

Non-goals:
- **Old runs.** Every experiment will be retrained, so the new code reads only the new formats.
  There is no legacy reader and no migration script.
- **Augmentation.** The pipeline is going to be rewritten separately (planned in the local `.claude/plan.md`).
  `get_train_transforms()` stays as it is until then.

## Rules the code must follow

| Rule | How it is enforced |
|---|---|
| Defaults live only in `io/config.py` | Config objects are dataclasses, which have no `.get()`, so `cfg.x.get("k", default)` cannot be written. Defaults that depend on another field (LoRA targets per backbone) come from a table in `io/config.py` and are filled in by the loader, before the object is frozen |
| Configs are immutable | `@dataclass(frozen=True)`. Values derived from other fields (`seed`, `name`, `pretrained`, `task`) are read-only properties, never stored |
| Unknown keys and wrong types fail | `from_dict` rejects unknown keys (with a "did you mean" hint) and checks every value against its type hint |
| Fields that make up the run name have no default | `seed_tag`, `backbone.name`, `backbone.weights`, `adaptation.method` and `data.train_folds` must be written in the YAML |
| Library code passes its settings explicitly | Builders pass every schema field to torchvision explicitly, and a test checks that every field of each architecture's config is used. **Deliberate exception:** optimizer settings that aren't in `OptimCfg` (AdamW betas, eps) use PyTorch's defaults |
| Pretrained weights load strictly | A missing body key is an error unless the weight source explicitly allows it (today: `strict=False` plus a print) |
| Components get only their own section | `build(cfg.model, ...)`, `OAMTCDDataModule(cfg.data, ...)`, etc. Only the scripts hold the whole `Config` |
| Only `adapt_itc/io/` writes run files | Scripts call `RunDir` methods. The TensorBoard logger and Lightning checkpoints write only into directories that `RunDir` hands out |
| Run files are never half-written | Every file `RunDir` writes goes to `<name>.tmp` first and is then renamed |
| Experiment YAMLs are the same on every machine | A `paths:` key in a config file is a load error. Paths come only from `--paths`, and they are never saved into `config.yaml` or `model.pt` |
| Facts about the dataset are constants, not config | `NUM_CLASSES`, the label meanings, the folder layout and the number of folds live next to the dataset code |

Inference-time options (drawing score threshold, device) are not experiment config. They are
`predict.py` flags, with their defaults in that script's argparse definition.

## Layout

```
adapt_itc/
  io/
    __init__.py      # re-exports: load_config, load_sweep, Config, RunDir, save_model, load_model
    config.py        # schema, SEEDS, LORA_TARGETS, all defaults, from_dict/to_dict, load_config/load_sweep
    yaml.py          # load_yaml, dump_yaml (safe_dump of plain types, insertion order, atomic write)
    rundir.py        # RunDir: create, file names, write config/metadata/results, temp ckpt dir
    model_io.py      # save_model / load_model (model.pt = config + full state_dict)
  datasets/          # NUM_CLASSES and other dataset facts; DataModule(DataCfg, data_root)
  models/
    archs.py         # ARCHS table: arch name -> (task, cfg dataclass, builder)
    backbones/       # registry: concrete variants, weight sources, LLRD layer maps; load_backbone_weights()
  training/          # engines declare their metrics; strategies take AdaptationCfg
  inference/         # drawing / postprocess only; loading moves to io/model_io.py
  callbacks.py       # TrainingStatsCallback collects numbers, writes nothing
scripts/
  train.py           # parse args -> load -> RunDir -> fit/test -> export. No file names
  predict.py
  collect.py
configs/
  paths/local.yaml
  experiments/maskrcnn_oamtcd.yaml
  sweeps/main_grid.yaml
  debug/smoke.yaml
```

Removed: `adapt_itc/config.py`, `utils/io.py`, `utils/run.py`, `utils/ckpt_tools.py` (its
`model_replace_prefix` moves next to the backbones, and the TensorBoard export is dropped),
`DotDict` in `utils/misc.py`, and `BackboneSpec.lora_targets` / `num_layers` (now in config).

## Schema (`io/config.py`)

All dataclasses are `frozen=True`. Lists are stored as tuples so they are immutable too.

```python
SEEDS = {"s1": 1234, "s2": 4319, "s3": 6147}

LORA_TARGETS = {  # default LoRA targets per backbone
    "resnet50": ("conv1", "conv2", "conv3"),
    "swin_v2_b": ("qkv", "proj", "mlp.0", "mlp.3"),
    "convnext_small": ("pwconv1", "pwconv2"),
}


class ExperimentCfg:
    seed_tag: str  # required; must be a key of SEEDS
    group: str | None = None  # parent folder under output_root

    @property
    def seed(self) -> int:
        return SEEDS[self.seed_tag]


class PathsCfg:  # only from --paths; never saved with the config
    output_root: str
    data_root: str
    backbone_weights: dict[str, dict[str, str]]  # backbone -> weight source -> file


class DataCfg:
    train_folds: tuple[int, ...]  # required; e.g. (0, 1, 2, 3)
    val_folds: tuple[int, ...] = (4,)
    batch_size: int = 2
    num_workers: int = 8


class BackboneCfg:  # shared by every architecture
    name: str  # required; a registry key, e.g. "convnext_small"
    weights: str | None  # required; a weight-source name, or None = random init

    @property
    def pretrained(self) -> bool:
        return self.weights is not None


# --- Architecture-specific model sections. `model.arch` selects which one is used. ---


class FPNCfg:
    out_channels: int = 256


class RPNCfg:  # defaults = today's values / torchvision's
    anchor_sizes: tuple[int, ...] = (32, 64, 128, 256)  # one per FPN level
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


class ROIHeadsCfg:
    score_thresh: float = 0.05
    nms_thresh: float = 0.5
    detections_per_img: int = 200  # <= training/metrics.MAX_DETECTIONS
    fg_iou_thresh: float = 0.5
    bg_iou_thresh: float = 0.5
    batch_size_per_image: int = 512
    positive_fraction: float = 0.25
    mask_threshold: float = 0.5  # binarizes predicted masks: evaluation and predict.py


class MaskRCNNCfg:
    arch: Literal["maskrcnn"]
    backbone: BackboneCfg
    img_size: int = 1024  # GeneralizedRCNNTransform min_size = max_size
    neck: FPNCfg = FPNCfg()
    rpn: RPNCfg = RPNCfg()
    roi_heads: ROIHeadsCfg = ROIHeadsCfg()
    # validate(): len(rpn.anchor_sizes) == number of FPN levels (4)


# A later architecture adds its own dataclass, e.g.
# class UPerNetCfg: arch: Literal["upernet"]; backbone: BackboneCfg; neck: ...; decode_head: DecodeHeadCfg


class LoraCfg:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[
        str, ...
    ]  # YAML may omit it: the loader fills LORA_TARGETS[backbone]


class AdaptationCfg:
    method: Literal["full", "frozen", "lora"]  # required
    layer_decay: float = 0.75  # LLRD, used by full
    llrd_num_layers: int = 6  # see "LLRD layers" below
    lora: LoraCfg


class OptimCfg:  # AdamW; betas/eps are PyTorch's defaults
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_frac: float = 0.1


class MonitorCfg:
    metric: str = "val/bbox_map_50"  # must be one of the engine's declared val metrics
    mode: Literal["min", "max"] = "max"


class TrainerCfg:  # typed; no pass-through to Lightning
    accelerator: str = "gpu"
    devices: int = 1
    max_epochs: int = 50
    precision: str = "16-mixed"
    check_val_every_n_epoch: int = 5
    log_every_n_steps: int = 100
    fast_dev_run: bool = False
    monitor: MonitorCfg = MonitorCfg()  # drives both best-checkpoint and early stopping
    early_stopping_patience: int | None = 3  # in validation checks; None = off


class Config:
    experiment: ExperimentCfg
    paths: PathsCfg | None  # None only for a config read back from a run
    data: DataCfg
    model: MaskRCNNCfg  # in general: the dataclass of ARCHS[model.arch]
    adaptation: AdaptationCfg
    optim: OptimCfg = OptimCfg()
    trainer: TrainerCfg = TrainerCfg()

    @property
    def task(self) -> str:  # "instance_seg"; selects the engine
        return ARCHS[self.model.arch].task

    @property
    def name(self) -> str:  # "s1_swin_v2_b.satlas_aerial_lora_f0123"
        bb = self.model.backbone
        folds = "".join(map(str, self.data.train_folds))
        return (
            f"{self.experiment.seed_tag}_{bb.name}.{bb.weights or 'scratch'}"
            f"_{self.adaptation.method}_f{folds}"
        )

    @property
    def weights_file(
        self,
    ) -> str | None:  # paths.backbone_weights[name][weights]; error if paths is None
        ...
```

`num_classes` is not in the config: the builder gets `datasets.NUM_CLASSES` (3: background,
treegroup = 1, singletree = 2).

### Architectures and tasks

`models/archs.py` has one table:

```python
ARCHS = {"maskrcnn": Arch(task="instance_seg", cfg=MaskRCNNCfg, build=build_mask_rcnn)}
```

- `model.arch` is the only key that decides the type of the `model` section. The loader reads it
  first, then converts the rest of `model` with that architecture's dataclass. A neck or head key
  that doesn't belong to the chosen architecture is an unknown-key error.
- The task comes from the architecture (`cfg.task` is a property), and the task selects the engine
  (`ENGINES[cfg.task]`). There is no `task:` key in YAML.
- Adding an architecture means one dataclass, one builder and one `ARCHS` entry. Adding a task
  also means one engine.
- The arch config dataclasses are defined in `io/config.py` with all the others, so every default
  stays in one file. `io/config.py` looks up `ARCHS` lazily, so loading a config doesn't import
  torch.

### Metrics

- One naming scheme everywhere: `{stage}/{metric}`, all lower case, e.g. `val/bbox_map_50`,
  `test/segm_map`, `test/bbox_mar_200`. TensorBoard, `results.yaml` and `trainer.monitor.metric`
  all use the same strings.
- Each engine declares the metrics it logs: `InstanceSegEngine.VAL_METRICS` and `TEST_METRICS`.
  The loader checks `trainer.monitor.metric` against the engine's `VAL_METRICS`, so a typo fails
  at load time instead of after the first validation.
- Tests store the **full** torchmetrics `MeanAveragePrecision` output (map, map_50, map_75,
  small/medium/large, mar_*), for both bbox and segm, so later comparisons don't need retraining.
  Validation keeps computing bbox only, to stay fast.
- Evaluation binarizes masks at `model.roi_heads.mask_threshold`.
- Up to 200 detections per image are counted (`training/metrics.py`), not COCO's 100: OAM-TCD
  tiles hold up to 193 trees. The summary numbers are computed from torchmetrics' precision/recall
  arrays, because pycocotools hard-codes 100 for the overall `map`.

### LLRD layers

`AdaptationCfg.llrd_num_layers` sets `num_layers` in `LR_i = base_lr * layer_decay ** (num_layers - 1 - i)`.

- The registry's layer maps give the body ids 0–4 (stem + 4 stages). Parameters outside the
  body (FPN, RPN, heads) and unmatched body parameters get the top id, `llrd_num_layers - 1`.
  The layer-id functions return `None` for "unmatched", and the LLRD code maps that to the top id,
  so the registry no longer hard-codes 6.
- The loader checks `llrd_num_layers >= max body id + 2` for the chosen backbone (6 for all
  three).
- **Behaviour:** values above 6 don't add finer steps inside the body. They multiply the LR of the
  whole body by a further `layer_decay ** (llrd_num_layers - 6)`, a gap between body and heads.
  6 reproduces today's schedule.

### Backbone weight sources

One backbone can have several pretrained checkpoints. Each piece of information lives in exactly
one place:

| Where | Holds |
|---|---|
| Registry: `BackboneSpec.weight_sources` | source name → `WeightSource(strip_prefix=..., allow_missing=(...), allow_unexpected=(...))`: how to read that checkpoint's keys. The same on every machine |
| Paths file: `backbone_weights` | backbone → source name → file on this machine |
| Experiment config: `model.backbone.weights` | the source name, or `null` for random init. Never a file path |

```yaml
# configs/paths/local.yaml
output_root: /mnt/.../Fine_Tuning_Strategies/
data_root: /mnt/.../oam-tcd-coco-style-1024/
backbone_weights:
  resnet50:       {deepforest: /mnt/.../DeepForest_R50.pt}
  swin_v2_b:      {satlas_aerial: /mnt/.../path_a.pth, imagenet1k: /mnt/.../path_b.pth}
  convnext_small: {dinov3_lvd1689m: /mnt/.../dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth}
```

- A single `load_backbone_weights(body, file, source)` replaces the per-builder loading code
  (today each builder hard-codes one prefix and loads with `strict=False`). Any missing body key
  that the source doesn't allow is an error, so a checkpoint with the wrong layout can't silently
  leave the backbone at random init.
- Loading the config checks that the source exists in the registry and has a file in the paths
  file.
- `metadata.yaml` records `weights: {source, file, sha256}`, so a file replaced in place shows up.
- Strict loading draws no random numbers, so seeded pretrained runs still reproduce. ConvNeXt's
  `init_weights()` still runs only when `weights` is null.

### Loading

- `from_dict(cls, d, where="")` is a small (~80 line) recursive converter driven by
  `typing.get_type_hints`, with no new dependency. It supports nested dataclasses, `Literal`,
  `X | None`, `tuple[T, ...]`, `dict[str, ...]`, `int`, `float`, `str` and `bool`. Allowed
  coercions: int → float, and a string like `"1e-4"` → float (YAML 1.1 reads it as a string). An
  int is never accepted as a bool. Errors name the full key path:
  `optim.lrr: unknown key (did you mean 'lr'?)`.
  (`dacite` would replace most of this; it was considered and left out to avoid a dependency.
  Revisit if the converter grows.)
- Defaults that depend on other fields are filled in on the plain dict before conversion. Today
  that's only `adaptation.lora.target_modules` ← `LORA_TARGETS[model.backbone.name]` when it's
  missing.
- Checks that span fields, run once after conversion:
  - `seed_tag` is in `SEEDS`;
  - the train and val folds are disjoint and within 0–4;
  - `backbone.name` is in the registry, which is imported lazily so importing `io.config` stays
    cheap;
  - `backbone.weights` is null or a source of that backbone with a file in `paths.backbone_weights`
    (skipped when `paths` is None);
  - `trainer.monitor.metric` is in the engine's `VAL_METRICS`;
  - `llrd_num_layers` fits the backbone's layer map;
  - each architecture's own `validate()`.
- `to_dict(cfg)` gives plain nested dicts and lists **without `paths`**, for `config.yaml` and
  `model.pt`. Round trip: `from_dict(Config, to_dict(cfg))` equals `cfg` with `paths=None`.

### File composition: `base:` and `grid:`

Every config file may start with `base: <path>`, which is resolved relative to that file and may
itself chain to another base. The file is deep-merged over its base. That is the whole inheritance
mechanism. There are no CLI overrides: every variant is a file or a grid entry.

```yaml
# configs/experiments/maskrcnn_oamtcd.yaml  (only what differs from the dataclass defaults, plus required fields)
experiment: {seed_tag: s1}
model: {arch: maskrcnn, backbone: {name: convnext_small, weights: dinov3_lvd1689m}}
adaptation: {method: lora}
data: {train_folds: [0, 1, 2, 3]}
```

```yaml
# configs/sweeps/main_grid.yaml
base: ../experiments/maskrcnn_oamtcd.yaml
experiment: {group: main_grid}
grid:                                   # cartesian product; the last key varies fastest
  experiment.seed_tag: [s1, s2, s3]
  model.backbone: [{name: resnet50, weights: deepforest},       # name and weights vary together,
                   {name: swin_v2_b, weights: satlas_aerial},   # so the grid value is a whole section
                   {name: convnext_small, weights: dinov3_lvd1689m}]
  adaptation.method: [full, frozen, lora]
  data.train_folds: [[0, 1, 2, 3], [0, 1], [1]]
```

LoRA targets follow the backbone automatically, because the loader fills them in per combination.

```yaml
# configs/debug/smoke.yaml
base: ../experiments/maskrcnn_oamtcd.yaml
experiment: {group: debug}
trainer: {fast_dev_run: true}
data: {num_workers: 0}
```

- `load_config(paths_file, config_file) -> Config`: errors if the file has `grid:`.
- `load_sweep(paths_file, config_file) -> list[Config]`: a file without `grid:` gives a list of
  one. Grid keys are dotted paths, validated like any other key. A grid value may be a whole
  section (a dict), which is deep-merged, for settings that must vary together. Every combination
  is built and validated before anything runs, so a bad grid value fails at once rather than on
  job 57.
- A saved `<run>/config.yaml` is a valid `--config`, so `train.py --paths ... --config
  <run>/config.yaml` re-runs that exact experiment on any machine.

## Run directory (`io/rundir.py`)

```
<output_root>/[<group>/]<name>[_vN]/
  config.yaml      # to_dict(Config): what was asked (no paths)
  metadata.yaml    # where and how it ran (includes the paths used)
  model.pt         # tested weights + config, for inference
  results.yaml     # what came out (written last; its presence = finished)
  tb/              # TensorBoard
  checkpoints/     # temporary Lightning checkpoints; deleted after export
```

- `RunDir.create(cfg)` claims the first free `name`, `name_v2`, ... with `os.makedirs` (atomic),
  as now. **Every invocation creates a new directory**: there is no skip or resume.
- `RunDir.open(path)` accepts a run dir or a `model.pt` inside one.
- All file names exist only as properties of `RunDir`: `config_file`, `metadata_file`,
  `results_file`, `model_file`, `tb_dir`, `ckpt_dir`.
- Writers (each writes `<file>.tmp` and then renames it): `write_config(cfg)`,
  `write_metadata(cfg, adaptation_summary, sweep=None)`,
  `write_results(test=..., selection=..., efficiency=...)`.

`metadata.yaml` contains:
- `created`, `run_dir`, `host`, `git` (commit, branch, dirty), `python`, `packages`
- `paths` (the `PathsCfg` used)
- `weights: {source, file, sha256}`
- `gpu` (device name), `cudnn: {deterministic, benchmark}`
- `parameters` (adaptation summary)
- for sweep runs, `sweep: {file, index, total}`

`results.yaml`:

```yaml
test:       {test/bbox_map: ..., test/bbox_map_50: ..., ..., test/segm_map_50: ..., ...}   # full torchmetrics output
selection:  {checkpoint: best | final, epoch: 34, monitor: val/bbox_map_50, best_val_score: ...}
efficiency: {train_time_sec: ..., peak_vram_mb: ..., peak_reserved_mb: ..., epochs_run: ...}
```

## Model export (`io/model_io.py`)

- `save_model(run, model, cfg)` writes `model.pt` (atomically) =
  `{"format": 1, "config": to_dict(cfg), "state_dict": model.state_dict()}`. It is the **full**
  state dict, so reloading never needs the pretrained backbone file or any `paths`.
- `load_model(path, device="cpu") -> (model, cfg)`: reads `model.pt` (`weights_only=True`), builds
  a `Config` with `paths=None`, rebuilds the model with `weights_file=None`, re-applies the
  adaptation (so LoRA keys exist and BN is frozen as in training), and loads the weights strictly.
  `path` may be a run dir or the file.
- The engine no longer calls `save_hyperparameters`. The config is in `config.yaml` and `model.pt`.
- **Which weights are tested:** the best checkpoint if validation produced one, else the final
  in-memory weights. `last.ckpt` is never used: under Lightning 2.6 it is stale when a monitor is
  set (see "Open" in `docs/fixes_and_known_issues.md`). Lightning is configured with
  `save_last=False`, so `checkpoints/` only ever holds `best.ckpt`. `results.yaml` records
  `selection.checkpoint: best | final`.

## Component signatures

```python
ARCHS[arch].build(model: MaskRCNNCfg, num_classes: int, weights_file: str | None) -> (nn.Module, BackboneSpec)
apply_adaptation(model, adaptation: AdaptationCfg, spec, *, pretrained_backbone: bool) -> summary
build_optimizer(model, optim: OptimCfg, adaptation: AdaptationCfg, spec) -> AdamW
ENGINES[task](model, spec, model_cfg, optim: OptimCfg, adaptation: AdaptationCfg)   # LightningModule
OAMTCDDataModule(data: DataCfg, data_root: str)
```

None of these have config defaults in their signatures, and none call `.get()` on a config.
`pretrained_backbone` is always `cfg.model.backbone.pretrained`. The engine receives the model
section for task-specific evaluation settings (`roi_heads.mask_threshold`).

Backbone registry keys become concrete variants: `resnet50`, `swin_v2_b`, `convnext_small`.
Builder args are fixed in the registry (e.g. `partial(ConvNeXtBackbone, backbone_type="small")`),
and `model.backbone.kwargs` is removed. A `BackboneSpec` keeps only facts about the backbone: the
builder, the weight sources and the LLRD layer map. Builders no longer load files themselves: the
arch builder builds the body, then calls `load_backbone_weights` when `weights_file` is set.

## Scripts

```bash
# one run (an experiment file, or a saved <run>/config.yaml)
python scripts/train.py --paths configs/paths/local.yaml --config configs/experiments/maskrcnn_oamtcd.yaml
# sweep: list, chosen combinations (SLURM: --index $SLURM_ARRAY_TASK_ID), or all in sequence
python scripts/train.py --paths ... --config configs/sweeps/main_grid.yaml --list
python scripts/train.py --paths ... --config configs/sweeps/main_grid.yaml --index 17
python scripts/train.py --paths ... --config configs/sweeps/main_grid.yaml --index 3,17,40-45
python scripts/train.py --paths ... --config configs/sweeps/main_grid.yaml --all
# inference
python scripts/predict.py --model <run_dir | model.pt> --image tile.tif [--out pred.png] [--threshold 0.5] [--device cuda]
# results table
python scripts/collect.py --paths configs/paths/local.yaml [--group main_grid] [--include-debug] -o results.csv
```

- `train.py` flow: load → seed → `RunDir.create` → `write_config` → build model → adapt →
  `write_metadata` → fit (logger at `tb_dir`, checkpoints at `ckpt_dir`) → test the selected
  checkpoint → `save_model` → `write_results` → delete `ckpt_dir`. A crash at any point leaves no
  `results.yaml`, so the run reads as unfinished. There is no end-of-run preview image.
- `--index` takes one index, a comma list or ranges. `--all` runs each combination as a child
  `train.py --index i` process, so GPU memory is freed between runs and one failure doesn't stop
  the rest. At the end it prints the failed indices in `--index` format, ready to paste.
- `collect.py` writes one row per run dir: `group`, `name`, `version`, `finished`, `seed_tag`,
  `backbone`, `weights`, `method`, `train_folds`, a few hyperparameters (`lr`, `lora.rank`,
  `layer_decay`), every `results.yaml` field flattened, and `run_dir`. The `debug` group is
  skipped unless `--include-debug` is given.
- `predict.py` binarizes masks with the `roi_heads.mask_threshold` saved in `model.pt`. Its
  `--threshold` is only the drawing score cut-off. `--box-score-thresh` is removed: to change a
  model setting, write a config.

## Risks and open points

- **Grid indices depend on the file.** Editing the grid renumbers the combinations. Submit SLURM
  arrays from a committed file. `metadata.yaml` records `sweep.file` and `sweep.index`, and
  `config.yaml` records the resolved config regardless.
- **LoRA inference needs `peft`,** because `load_model` re-injects the adapters. The alternative,
  merging LoRA into the base weights at export, changes the state-dict layout, so it's not
  proposed.
- **No resume.** Once `model.pt` is written the Lightning checkpoints are deleted, so a finished
  run can't be extended. A crashed run is re-run from scratch into a new `_vN`.
- **Run names change** (`swin` → `swin_v2_b.satlas_aerial`, `full` split → `f0123`), and so do
  metric names (`val/bbox_mAP_50` → `val/bbox_map_50`). This is fine because everything is
  retrained.
- **Strict weight loading may fail on today's checkpoints** if some keys are legitimately absent
  (e.g. classifier heads, or Swin's `norm`/`head`). Each source's `allow_missing`/`allow_unexpected`
  lists are filled in from a real load of each file, and the behaviour change gets an entry in
  `docs/fixes_and_known_issues.md`.
- **`inference/postprocess.py` still hard-codes 0.5** for mask binarization and NMS IoU. It's an
  offline helper outside this redesign. Make it take the thresholds as arguments when it's next
  touched.

## Implementation order (after this doc is approved)

On a `redesign-io` branch, with tests passing after each step:

0. **Record the current behaviour (golden test).** With today's code, on synthetic CPU data and a
   fixed seed, record:
   - a hash of the model state dict after build + adaptation, for each backbone × method,
     pretrained (using a small fake checkpoint) and from scratch;
   - the optimizer param groups (names, LRs, weight decay);
   - the losses of the first 3 training steps.

   Saved as `tests/golden/*.json`. Every later step must reproduce them exactly. The only
   intended differences, such as renamed backbones and strict loading, are mapped explicitly in the
   test.
1. **Config and components together** (one commit, so there is no temporary adapter):
   `io/config.py` + `io/yaml.py` + tests (schema, unknown keys, coercion, `base:` chain, grid
   expansion, LoRA target fill-in, run name, round trip, arch dispatch, cross-field checks).
   Components take typed sections, every config `.get()` default is removed, backbone registry
   keys become variants, weight sources and strict loading, `llrd_num_layers`, `mask_threshold`,
   `NUM_CLASSES`.
2. **Run IO:** `io/rundir.py` + `io/model_io.py` (atomic writes), engine metric declarations and
   full test metrics, rewrite `train.py` and `predict.py`, delete the old utils and `DotDict`.
3. **Sweeps:** CLI (`--list`, `--index` lists/ranges, `--all`) and `collect.py`.
4. **Docs and smoke run:** update CLAUDE.md, README and `docs/fixes_and_known_issues.md`; one
   `configs/debug/smoke.yaml` run on real data.
