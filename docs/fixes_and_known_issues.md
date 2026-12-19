# Fixes and known issues

A running log of bugs found, what was changed, and **which existing runs are affected**. Check this
before comparing results across runs or re-running old configs.

Entries dated before 2026-12-18 describe the code before the IO/config redesign
(`docs/io_config_redesign.md`): they mention files that no longer exist (`accuracy_metrics.yaml`,
`last.ckpt`, `utils/io.py`, `make_run_dir`, ...). Every run made before the redesign is to be
retrained.

To add an entry, copy the template:

```markdown
### YYYY-MM-DD — short title
- **Symptom:** what you see
- **Cause:** why it happens
- **Fix:** what changed (files)
- **Affected runs:** which existing results are invalid / need renaming / are fine
- **Verify:** test or check that guards it
```

---

## Fixed

### 2026-12-18 — MAP counted only the top 100 detections per image
- **Symptom:** Val/test MAP and recall were capped on dense tiles. 32 of 1,308 test tiles (44 of
  2,218 in fold 4) have more than 100 annotated trees (up to 193; together 12 % of all test
  annotations), but only each image's 100 highest-scoring detections were counted.
- **Cause:** torchmetrics `MeanAveragePrecision` defaults to `max_detection_thresholds=[1, 10,
  100]`, and `map*`/`mar_100` use the last one. The model kept up to `detections_per_img` = 150.
  Simply raising the torchmetrics threshold is not enough: pycocotools hard-codes 100 for the
  overall `map`, which then comes out as -1 (thresholds `[1, 10, 200]`) or silently stays capped
  at 100 next to `map_50`/`map_75` computed at 200 (thresholds `[1, 100, 200]`).
- **Fix:** `training/metrics.py`: thresholds `(1, 10, 200)` (`MAX_DETECTIONS`), and the 12 summary
  numbers are computed from torchmetrics' precision/recall arrays (`extended_summary=True`), all
  at 200, the way pycocotools computes them at 100. The metric `mar_100` is now `mar_200`
  (`val/bbox_mar_200`, `test/segm_mar_200`, ...). `model.roi_heads.detections_per_img` default
  150 → 200 (only affects inference/evaluation, not the training loss). The engine refuses a
  `detections_per_img` above 200, which evaluation would silently truncate.
- **Affected runs:** All earlier runs' MAP numbers understate AP on dense tiles. They are all
  being retrained; don't compare old and new numbers.
- **Verify:** `tests/test_metrics.py` (the summary equals torchmetrics' own at thresholds
  `(1, 10, 100)`, bbox and segm; a 180-tree tile scores 1.0 at 200 and 0.554 at 100).

### 2026-12-18 — Lightning 2.6: stale `last.ckpt` could be tested
- **Symptom (latent):** Under Lightning 2.6 (`dl4rest`), with a monitored `ModelCheckpoint`
  (`save_top_k=1`) and `save_last=True`, `last.ckpt` is only rewritten when the best checkpoint is
  (seen 2026-12-17: 3 epochs, best at epoch 1 → `last.ckpt` holds epoch 1). `train.py` fell back to
  `last.ckpt` when no best checkpoint existed, and `predict.py` loaded it when `best.ckpt` was
  missing, so both could have used stale weights.
- **Fix:** Step 2 of the IO redesign. `scripts/train.py` keeps only `best.ckpt`
  (`save_last=False`, in `<run>/checkpoints/`). `select_test_weights` tests the best checkpoint
  if validation saved one, else the final in-memory weights. `results.yaml` records
  `selection: {checkpoint: best | final, epoch, monitor, best_val_score}`. The tested weights
  are exported to `model.pt` (`io/model_io.py`), the only file `predict.py` loads, and
  `checkpoints/` is deleted afterwards.
- **Affected runs:** None: runs made so far used Lightning 2.4 (`ssl-forest`), where `last.ckpt`
  is the final epoch, and they are all being retrained.
- **Verify:** `tests/test_checkpointing.py` (best vs final selection, no `last.ckpt`);
  `tests/test_scripts.py::test_train_then_predict` (`model.pt` equals the tested `best.ckpt`).

### 2026-12-17 — Backbone checkpoints loaded with `strict=False`, missing keys only printed
- **Symptom (latent):** A backbone checkpoint with a different key layout (another prefix, a renamed
  module) loaded nothing, or only part of the backbone, and training went on from random init. The
  only sign was a "Missing keys: [...]" print.
- **Cause:** Each backbone wrapper loaded its file itself with `load_state_dict(strict=False)` after
  stripping one hard-coded prefix (`backbone.body.` for ResNet, `backbone.backbone.` for Swin).
- **Fix:** Named weight sources (`BackboneSpec.weight_sources` in `models/backbones/registry.py`)
  say how each kind of file is read: its key prefix and fnmatch allow-lists for keys the file may
  lack or have extra. `models/backbones/weights.py::load_backbone_weights` is the only loader. It
  reads only keys under the prefix and raises on any other missing or unexpected key. Allow-lists
  come from the real files: DeepForest R50 lacks BatchNorm `num_batches_tracked`; SatlasNet Swin
  has the classifier `norm`/`head` that our body drops. Configs name the source
  (`model.backbone.weights`); the file comes from `paths.backbone_weights`.
- **Affected runs:** None. With the real DeepForest, SatlasNet and DINOv3 files, the built models
  are bit-identical to the old loader's (checked 2026-12-17, hash over every key).
- **Verify:** `tests/test_weights.py`; `tests/test_golden.py` (pretrained cases).

### 2026-12-15 — Dataset: masks/area/iscrowd not aligned with boxes that survive augmentation
- **Symptom (latent):** If albumentations dropped a box, `boxes`/`labels` shrank but `masks`, `area`
  and `iscrowd` kept every instance. Mask i would then no longer belong to box i (Mask R-CNN would
  train each RoI's mask head on another instance's mask), and the length mismatch would break
  consumers of `area`/`iscrowd` (torchmetrics ≥ 1.0 reads both).
- **When albumentations drops boxes:** only when a box ends up (partly) outside the image or below
  a `BboxParams` threshold (`min_visibility`, `min_area`, `min_width`/`min_height`). That needs
  crops, scale/shift/affine or non-90° rotations, or non-zero thresholds. The current train pipeline
  (flip, rot90, photometric; all thresholds 0) **never drops a box**. Checked: sub-pixel and
  edge-touching boxes survive 200 random draws; the annotations have no zero-size or out-of-bounds
  boxes (a few hundred are < 1 px wide/high, all kept). Val/test use no transforms.
- **Fix:** `datasets/dataset.py`: an extra label field `ann_idx` (`ANN_IDX_FIELD`) carries each
  box's annotation index through the transform. `labels`, `area`, `iscrowd` and `masks` are selected
  by the surviving indices. The dataset raises if the given transforms lack that label field.
  `area` stays the COCO area, which is valid only for area-preserving augmentations (noted in code);
  recompute it if crops/resizes are added.
- **Affected runs:** None. On 61 real training images (fold 1), the new code returns tensors
  identical to the old code under the same augmentation seeds, so training data is unchanged. Also
  confirmed on real data: the precomputed `_masks.npz` order matches the annotation order (each
  mask's own box is its best match for 1,346/1,346 instances; low IoUs are only 1–4 px slivers).
- **Verify:** `tests/test_dataset.py` (synthetic COCO folder: train pipeline keeps all instances
  aligned; a crop drops boxes together with their masks/area/iscrowd; transforms without `ann_idx`
  are rejected).

### 2026-12-15 — Histogram matcher changed scale; YAML files not `safe_load`-able
- **Symptom:**
  - `postprocess.match_rgb_histogram_with_exclusions` returned uint8 0–255 for a float [0, 1]
    image. `exclude_values` were compared on the 0–255 grid, so `[0, 1]` (as the docstring
    suggested for float images) excluded pixel value 1/255, not white.
  - `make_yaml_safe` kept tuples and NumPy bools, and `write_dict_to_yaml` used `yaml.dump`, which
    writes them as `!!python/tuple` / `!!python/object/apply:numpy...`. `yaml.safe_load` can't
    read those back.
- **Fix:**
  - Histogram: float [0, 1] input is matched on the 0–255 grid (rounded, not truncated) and
    returned as float [0, 1] in the input dtype. `exclude_values` are on the input's own scale.
    The uint8 path is unchanged (results of earlier offline analyses still reproduce).
  - YAML (`utils/io.py`): `make_yaml_safe` turns tuples/sets into lists, NumPy scalars into Python
    scalars, and any other non-YAML object into `str`. `write_dict_to_yaml` applies it and uses
    `yaml.safe_dump`.
- **Affected runs:** None found: no YAML under `Fine_Tuning_Strategies/`, `resources/` or
  `configs/` contains a `!!python` tag. Offline results computed from float images with the
  histogram matcher (none in the tracked code) would have been on the wrong scale.
- **Verify:** `tests/test_io.py`;
  `tests/test_postprocess.py::test_histogram_match_float_keeps_scale_and_exclusions`.

### 2026-12-15 — `postprocess.py` imported from untracked `archive/`; `collect_preds` saw one image
- **Symptom:** `inference/postprocess.py` failed to import on a fresh clone
  (`from archive.test_reading_ckpt import mask_to_polygons`). `collect_preds` hard-coded
  `batch_size = 1`, so only the first image of a batch was collected.
- **Fix:**
  - `mask_to_polygons` moved to `adapt_itc/utils/coco_tools.py` (identical to the archive
    version). It needs OpenCV, now declared as the `postprocess` extra
    (`opencv-python-headless`).
  - `collect_preds(outputs, score_threshold, filter_tree_groups=True)` returns one entry per element
    of `outputs` (the `batch_size` argument is gone).
- **Affected runs:** None (offline post-processing only). Older offline results from batched
  outputs covered only the first image per batch.
- **Verify:** `tests/test_postprocess.py`.

### 2026-12-15 — Re-running into an existing run dir mixed two runs
- **Symptom:** Running the same experiment name twice reused `output_root/<name>/`. The second run
  overwrote `config.yaml`/`metadata.yaml`/metric YAMLs but Lightning wrote `best-v1.ckpt` /
  `last-v1.ckpt` (reproduced), so `predict.py` loaded the first run's `best.ckpt` with the second
  run's config. The same applied to every planned re-run, since the old runs in
  `Fine_Tuning_Strategies/` already occupy those names.
- **Cause:** `utils/run.make_run_dir` used `os.makedirs(..., exist_ok=True)`.
- **Fix:** `make_run_dir` never reuses a directory: if `<name>` exists (even empty), it uses
  `<name>_v2`, `<name>_v3`, ... Existing directories are left untouched. The name is claimed with
  `os.makedirs` (no `exist_ok`), which is atomic, so concurrent jobs can't share a directory.
  `metadata.yaml` records the actual `run_dir`; `config.yaml`'s `experiment.name` stays the base name.
- **Affected runs:** None known to be mixed: every existing run directory has a single
  `version_0/` and no `-v1` checkpoints. Re-runs of existing experiments will now land in
  `<name>_v2/`. When collecting results, take the highest `_vN` for each name, or filter by
  `metadata.yaml`'s `created`/`git` commit.
- **Verify:** `tests/test_checkpointing.py::test_make_run_dir_never_reuses_a_directory`.

### 2026-12-15 — Swin LoRA adapters never trained (Swin `lora` == Swin `frozen`)
- **Symptom:** With `adaptation.method: lora` and the Swin backbone, all 96 LoRA tensors (1.16M
  params on `qkv`/`proj`) got no gradient and stayed at init (`lora_B` = 0). Existing Swin `lora`
  results match Swin `frozen` within 0.005 bbox/mask mAP50 for every seed and split.
- **Cause:** torchvision's `ShiftedWindowAttentionV2.forward` passes `self.qkv.weight` /
  `self.proj.weight` to the functional `shifted_window_attention` and never calls `self.qkv(x)`.
  PEFT's LoRA acts only in the wrapped layer's `forward`, so it was silently bypassed. ResNet and
  ConvNeXt call their targets as modules and were unaffected.
- **Fix:**
  - `models/backbones/custom.py`: `TorchvisionSwinV2Backbone` swaps each attention module's class
    to `LoRAAwareShiftedWindowAttentionV2`. It runs the same functional but gets weights from
    `effective_linear_params`: base weight + active, unmerged LoRA delta (`B @ A * scale`).
    Parameters, state-dict keys and the RNG stream are unchanged, and without adapters the output
    is bit-identical.
  - LoRA dropout (0.05) can't apply to `qkv`/`proj` in this weight form. It still applies to the
    MLP targets.
  - `models/backbones/registry.py`: Swin `lora_targets` are now `qkv`, `proj`, `mlp.0`, `mlp.3`
    (attention + MLP; chosen 2026-12-15). Trainable body params under Swin `lora`: 3.08M (rank 16).
- **Affected runs:** All Swin `lora` runs (`s1`–`s3` × `full`/`quarter`): **invalid, re-run.** They
  are effectively frozen-backbone runs. Any Swin LoRA vs. frozen comparison drawn from them is void.
- **Verify:**
  - `tests/test_swin.py`: stock-vs-patched attention equality, LoRA output equals merged weights,
    adapters get gradients, and the adapted-module set (24 blocks × 4, no `cpb_mlp`/`reduction`).
  - `tests/test_task_model.py` now asserts that **every** trainable parameter gets a gradient, for
    every backbone × method (Swin/ConvNeXt cases are `slow`).

### 2026-12-15 — Swin classifier norm and head inside the body
- **Symptom:** Swin's ImageNet classifier `norm` (2k params) and `head` (1.03M params) sat in
  `backbone.body` but are never used by detection. Under `full` they counted as trainable and got no
  gradient; they inflated total parameter counts for every method. DDP would have needed
  `find_unused_parameters=True`.
- **Fix:** `TorchvisionSwinV2Backbone` replaces `body.norm` and `body.head` with `nn.Identity()`
  after loading weights (no RNG draws, so seeded runs are unaffected).
- **Affected runs:** Swin parameter counts only. Subtract 1,027,048 from old Swin body/total counts
  (and from trainable counts under `full`). Training was unaffected: AdamW skips params with no
  gradient. Loading an old Swin checkpoint now reports those keys as unexpected (a warning).
- **Verify:** `tests/test_swin.py::test_swin_backbone_layout`; the every-parameter-gets-a-gradient
  check in `tests/test_task_model.py`.

### 2026-12-15 — Tested `last.ckpt` instead of the best; augmented validation
- **Symptom:** Runs that stopped early were tested on weights from 15 epochs past their best
  validation score. Example: `s1_convnext_lora_full` peaked at val bbox mAP50 0.531 (epoch 10) but
  was tested at epoch 25 (val 0.515). Validation scores were also noisy.
- **Cause:**
  - `ModelCheckpoint` had no `monitor`, so only the latest weights were kept, and
    `trainer.test(ckpt_path="last")` used them.
  - With validation every 5 epochs and patience 3, early stopping fires 15 epochs after the best
    check.
  - The val dataset used `get_train_transforms()` (flips, rotate90, brightness/contrast, gamma,
    tone curve).
  - The old entry claimed early stopping could never fire. That was only true for the YAML defaults
    (`max_epochs: 10`). Every real run used `max_epochs=50`, `batch_size=2` and a pretrained
    backbone via the CLI, and most `full`/`lora` runs stopped between epochs 24 and 39.
- **Fix:**
  - `scripts/train.py`: new `trainer.best_checkpoint` config (monitor `val/bbox_mAP_50`, mode
    `max`) adds a monitored `ModelCheckpoint` that keeps `best.ckpt` (top-1) alongside
    `last.ckpt`. `select_test_checkpoint` tests `best.ckpt`. It falls back to `last.ckpt` when
    there's no monitor or no validation ran. `accuracy_metrics.yaml` now records `checkpoint`,
    `checkpoint_epoch` (0-indexed), `monitor` and `best_val_score`.
  - `inference/predict.py`: a run dir loads `best.ckpt` if present, else `last.ckpt`.
  - `datasets/datamodule.py`: validation uses no augmentation (same path as test).
  - The schedule is deliberately unchanged: validate every 5 epochs, patience 3.
  - `configs/experiments/maskrcnn_oamtcd.yaml` defaults now match the experiments: `batch_size: 2`,
    `max_epochs: 50`, `pretrained: true`.
- **Affected runs:** All existing runs in `Fine_Tuning_Strategies/`.
  - Runs that stopped early (most `full`/`lora`): test metrics are from the last checkpoint, not
    the best. Their best weights were never saved, so **re-run** to get best-checkpoint numbers.
  - Runs that went the full 50 epochs (most `frozen`, Swin `lora`): last ≈ best when val was
    still rising, but not guaranteed.
  - Val curves in all old TensorBoard logs come from augmented validation.
  - Training itself (gradients, RNG) is unchanged: val augmentation ran in dataloader workers.
- **Verify:** `tests/test_checkpointing.py` (best vs last selection on a tiny Lightning fit, and
  `predict.py` picking the tested checkpoint); `tests/test_config.py::test_experiment_defaults`.

### 2026-12-15 — LLRD layer maps matched substrings
- **Symptom:** Under `adaptation.method: full`, some backbone parameters got the wrong
  layer-wise learning rate:
  - ResNet50: every bottleneck's `conv1`/`bn1` (in all of `layer1`–`layer4`) got layer 0, the stem's
    id (LR × 0.24 at `layer_decay` 0.75), about a third of the body.
  - ConvNeXt: `downsample_layers.1`–`3` and the final `norm` fell through to the top id, so they
    trained at the full base LR, like the FPN and heads.
- **Cause:** `registry._substring_layer_id` tested `key in name`, so `"conv1"` matched
  `layer3.2.conv1`. The ConvNeXt map had no entries for `downsample_layers.1-3` or `norm`.
- **Fix:** `models/backbones/registry.py` now uses `_prefix_layer_id`, which matches
  `name.startswith(prefix + ".")`.
  - ConvNeXt: `downsample_layers.k` goes with `stages.k`, the stage it feeds (ids 2, 3, 4), as in
    the ConvNeXt LLRD recipe. `norm` (== `norms.3`, the stage-3 output norm) gets id 4.
  - Swin: assignments are unchanged (checked parameter by parameter). Its unused `norm`/`head`
    still get the top id.
- **Affected runs:**
  - ConvNeXt `full` (`s1`–`s3` × `full`/`quarter` in `Fine_Tuning_Strategies/`): **re-run**.
    They are not comparable with ConvNeXt `full` runs trained after this fix.
  - ResNet `full`: already unusable (see the BatchNorm entry).
  - `frozen`/`lora` runs and all Swin runs: unaffected (no LLRD, or the same map).
- **Verify:** `tests/test_strategies.py::test_llrd_layer_ids` checks every body parameter against
  an independently written map for each backbone (ConvNeXt/Swin cases are `slow`).

### 2026-12-15 — Legacy stack and backward compatibility removed
- **Change:** Deleted `adapt_itc/SimplifiedMaskRCNN.py`, `adapt_itc/modules/`,
  `adapt_itc/load_pretrained.py`, `configs/train_oam_tcd.yaml` and `tests/test_legacy_parity.py`.
  `inference/predict.load_model_from_run` no longer reads `args.yaml` (`legacy_args_to_config` and
  `remap_legacy_state_dict` are gone) and requires the run's `config.yaml`.
- **Affected runs:** Runs trained with `SimplifiedMaskRCNN.py` (they have `args.yaml`, no
  `config.yaml`) can no longer be loaded for prediction from this code. Use a commit before this
  change to load them, or retrain. Their metric YAMLs are still readable (see the VRAM entry).

### 2026-12-09 — ResNet50 BatchNorm not frozen (and trained on batches of 4)
- **Symptom:** With `adaptation.method` set to `frozen` or `lora`, the ResNet50 body still changes
  during training. Its 53 BatchNorm layers keep updating `running_mean`/`running_var`. Under
  `full`, BN normalizes with statistics from batches of 4, which are noisy.
- **Cause:** `freeze()` only sets `requires_grad=False`. That doesn't stop BN in train mode from
  normalizing with batch statistics or from updating its running stats.
- **Fix:** `training/strategies/freezing.freeze_batchnorm` replaces every `nn.BatchNorm2d` in the
  body with torchvision's `FrozenBatchNorm2d`, copying the weights and stats. `apply_adaptation`
  applies it when `method` is `frozen` or `lora`, **or** when the backbone is pretrained. That
  covers `full` too, matching torchvision's detection models.
  - A from-scratch `full` body keeps trainable BN, because a frozen BN at init is a no-op.
  - The decision comes from the config: `apply_adaptation` now takes a required
    `pretrained_backbone=` argument, and `train.py` and `predict.py` both fill it from
    `is_pretrained_backbone(cfg.model)` (`pretrained` or an explicit `checkpoint`). This way
    prediction builds the same layers even though it skips loading the backbone weights.
  - `summary["frozen_batchnorm"]` (in `metadata.yaml`) records how many layers were converted.
  - State-dict keys stay the same, except that `num_batches_tracked` is gone.
    `FrozenBatchNorm2d` ignores that key on load.
  - BN weight and bias are now buffers. Under pretrained `full`, the BN affine parameters (~53k)
    are no longer trained, and they drop out of total parameter counts in every frozen case.
  - Swin and ConvNeXt have no BatchNorm, so nothing changes for them.
- **Affected runs:** None that matter. No earlier ResNet run (any method) is usable: they were
  broken by an unrelated, already-fixed issue and were never retrained. So ResNet checkpoint
  compatibility and parity with old ResNet runs need not be preserved.
  Swin/ConvNeXt runs are unaffected.
- **Verify:** `tests/test_strategies.py`: `test_resnet_batchnorm_frozen` (running stats unchanged
  after a train-mode forward, for `frozen`/`lora` with and without pretraining and for pretrained
  `full`), `test_full_from_scratch_keeps_trainable_batchnorm`, `test_is_pretrained_backbone`, and
  `test_freeze_batchnorm_preserves_outputs`.

### 2026-12-09 — ConvNeXt LayerNorms uninitialized when not pretrained
- **Symptom:** A from-scratch ConvNeXt (`model.backbone.pretrained: false`) has LayerNorm weights that are leftover memory (~1e-17, sometimes NaN), and
  all feature maps are non-finite.
- **Cause:** The vendored DINOv3 `LayerNorm` allocated its weights with `torch.empty`, and nothing
  ever called `ConvNeXt.init_weights()`. In ConvNeXt-small this affects 40 norms: the stem, 3
  downsample layers and one per block. Only the final `nn.LayerNorm` was fine.
- **Fix:**
  - `models/backbones/dinov3_convnext.py`: `LayerNorm` starts at weight = 1, bias = 0.
  - `models/backbones/custom.py`: `ConvNeXtBackbone` calls `init_weights()` (trunc_normal std=0.02,
    zero biases, layer-scale gammas) **only when no checkpoint is given**.
  - It is limited to that case because `init_weights()` draws from the RNG. Calling it for
    pretrained builds would shift the FPN/head init, so seeded pretrained runs would no longer
    reproduce.
- **Affected runs:**
  - From-scratch ConvNeXt: **invalid, re-run.**
  - Pretrained ConvNeXt: unaffected. The checkpoint loads every norm (`Missing keys: []`), and runs
    reproduce bit-for-bit with the same seed.
  - Loading fine-tuned checkpoints: unaffected, because every weight is overwritten.
- **Verify:** `tests/test_convnext_init.py`. `test_pretrained_rng_stream_unchanged` is the test
  that protects pretrained reproducibility.

### 2026-12-09 — VRAM metric reported in the wrong unit
- **Symptom:** Old `SimplifiedMaskRCNN.py` `efficiency_metrics.yaml` shows `peak_vram_gb` values about 1024× too large.
- **Cause:** `SimplifiedMaskRCNN.on_fit_end` divided by `1024**2` (MB) but named the key `_gb`.
- **Fix:** All runs now report MB.
  - `callbacks.py`: emits `peak_vram_mb` / `peak_reserved_mb` (previously `_gb`,
    divided by `1024**3`).
- **Affected runs:** When collecting results, normalize to MB:
  - Runs from the old `SimplifiedMaskRCNN.py` script (removed 2026-12-15): `peak_vram_gb`
    **is actually MB.**
  - `scripts/train.py` runs from before this change: `peak_vram_gb` /
    `peak_reserved_gb` are real GB.

---

## Gotchas (not bugs, but easy to trip over)

- **Category names in the COCO JSONs are swapped.** The files say `1=singletree, 2=treegroup`.
  The truth is **1 = treegroup, 2 = singletree**. `inference/postprocess.collect_preds` dropping
  `label == 1` as tree groups is correct.
- **ConvNeXt registers its final norm twice.** `norm` and `norms.3` are the same module, so the
  state dict has two keys for one tensor. Any synthetic or edited checkpoint must give both keys the
  same value, otherwise the second one silently wins on load.
- **Swin backbone weights appear under two prefixes.** `TorchvisionSwinV2Backbone.features` aliases
  `body.features`, so its state dict has both `...body.features.*` and `...features.*` keys.
- **Lightning counts `val_check_interval` in micro-batches, `max_steps` in optimizer steps.** With
  gradient accumulation, `train.py` multiplies the interval by the accumulation factor. Lightning
  also takes an optimizer step on a partial accumulation at the end of every epoch, so the
  scheduled validations fall slightly behind their optimizer steps and may miss `max_steps`.
  `callbacks.ValidateAtMaxSteps` forces a validation on the last step (accepted drift otherwise).
  `tests/test_step_schedule.py` guards it.
- **Run length changed meaning on 2026-12-19:** runs train for `trainer.max_steps` optimizer
  steps at an effective batch of 4 (accumulated), not `max_epochs` at batch 2. No run with the
  current code had been trained before the change.
- **Python environment:** use the conda env `dl4rest` (Python 3.14, torch 2.14, Lightning 2.6;
  since 2026-12-17). It replaces `ssl-forest` (Python 3.10, torch 2.4). Base anaconda is Python 3.9
  and cannot import the code. The same seed does **not** give the same numbers in both envs: Swin
  and ConvNeXt from-scratch inits differ, and CPU losses differ by 1e-4 to 30 % (ResNet `full` from
  scratch). `tests/golden/` is recorded in `dl4rest`; don't compare runs across the two envs as if
  they were repeats.

---

## Open

| Issue | Where | Impact on existing runs |
|---|---|---|
| None currently | | |
