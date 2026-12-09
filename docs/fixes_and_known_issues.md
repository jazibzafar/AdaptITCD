# Fixes and known issues

A running log of bugs found, what was changed, and **which existing runs are affected**. Check this
before comparing results across runs or re-running old configs.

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
- **Legacy:** not fixed in `adapt_itc/modules/`. `test_legacy_parity.py` applies
  `freeze_batchnorm` to the legacy ResNet body for `frozen`/`lora`, so parity is checked against
  "legacy + fix". Parity builds are from scratch, so `full` keeps BN on both sides.
- **Verify:** `tests/test_strategies.py`: `test_resnet_batchnorm_frozen` (running stats unchanged
  after a train-mode forward, for `frozen`/`lora` with and without pretraining and for pretrained
  `full`), `test_full_from_scratch_keeps_trainable_batchnorm`, `test_is_pretrained_backbone`, and
  `test_freeze_batchnorm_preserves_outputs_and_loads_old_checkpoints`.

### 2026-12-09 — ConvNeXt LayerNorms uninitialized when not pretrained
- **Symptom:** A from-scratch ConvNeXt (`model.backbone.pretrained: false`, or legacy runs without
  `--use_pretrained`) has LayerNorm weights that are leftover memory (~1e-17, sometimes NaN), and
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
- **Not fixed in legacy:** `adapt_itc/modules/dinov3_convnext.py` still has the bug (legacy stack is
  slated for removal). Because of this, `test_legacy_parity.py::test_initial_weights_match_with_same_seed`
  fails for `convnext-full` and `convnext-frozen`.
- **Verify:** `tests/test_convnext_init.py`. `test_pretrained_rng_stream_unchanged` is the test
  that protects pretrained reproducibility.

### 2026-12-09 — VRAM metric reported in the wrong unit
- **Symptom:** Legacy `efficiency_metrics.yaml` shows `peak_vram_gb` values about 1024× too large.
- **Cause:** `SimplifiedMaskRCNN.on_fit_end` divided by `1024**2` (MB) but named the key `_gb`.
- **Fix:** All runs now report MB.
  - `SimplifiedMaskRCNN.py`: the key is renamed to `peak_vram_mb`.
  - `callbacks.py` (new stack): emits `peak_vram_mb` / `peak_reserved_mb` (previously `_gb`,
    divided by `1024**3`).
- **Affected runs:** When collecting results, normalize to MB:
  - Legacy runs: `peak_vram_gb` **is actually MB.**
  - New-stack runs (`scripts/train.py`) from before this change: `peak_vram_gb` /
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
- **Python environment:** use the conda env `ssl-forest`. Base anaconda is Python 3.9 and cannot
  import the code.

---

## Open (found 2026-12-09, not fixed yet)

| Issue | Where | Impact on existing runs |
|---|---|---|
| LLRD layer maps match substrings: in ResNet, every bottleneck `conv1`/`bn1` gets layer 0 (LR × 0.24); in ConvNeXt, `downsample_layers.1-3` and the final norm get the full LR. Kept on purpose for parity. | `models/backbones/registry.py` | All `full` runs (ResNet, ConvNeXt). |
| Early stopping can never fire: 2 validations (every 5 epochs of 10) vs patience 3. Test uses `last`, not the best checkpoint. Validation uses training augmentations. | `configs/experiments/maskrcnn_oamtcd.yaml`, `datasets/datamodule.py` | Validation is effectively log-only. |
| Swin's unused classifier head and final norm sit inside the body; they count as trainable under `full` (inflating parameter counts) and would need `find_unused_parameters` under DDP. | `models/backbones/custom.py` | Swin `full` parameter-efficiency numbers. |
| Re-running into an existing run dir: Lightning likely writes `last-v1.ckpt` while `config.yaml` is overwritten and `predict.py` loads the old `last.ckpt`. | `utils/run.make_run_dir` | Any re-run experiment name. |
| `postprocess.py` imports `mask_to_polygons` from untracked `archive/` (breaks on a fresh clone); `collect_preds` hard-codes `batch_size = 1`. | `inference/postprocess.py` | Only offline post-processing. |
| Minor/latent: the histogram matcher returns uint8 0–255 for float [0,1] input; `make_yaml_safe` keeps tuples, which `yaml.dump` writes as `!!python/tuple`; dataset `area` isn't updated and masks aren't filtered if albumentations drops a box. | `inference/postprocess.py`, `utils/io.py`, `datasets/dataset.py` | None currently. |
| `test_legacy_parity.py::test_datamodule_folds_match` always skips: the legacy `paths` point to `/data_hdd/...`, which no longer exists. | `tests/test_legacy_parity.py` | None (test coverage gap). |
