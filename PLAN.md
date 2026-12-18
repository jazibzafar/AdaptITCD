# Plan

Work planned but not yet started. Designs that are being implemented have their own docs in `docs/`.

## Done

- **IO/config redesign** (2026-12-18) — `docs/io_config_redesign.md`. Next: retrain the main grid
  (`configs/sweeps/main_grid.yaml`); no earlier run is comparable (see
  `docs/fixes_and_known_issues.md`).

## Later

- **Rewrite the augmentation pipeline.** `datasets/dataset.py::get_train_transforms()` is a
  hard-coded albumentations list (flip, rotate90, brightness/contrast, gamma, tone curve) with no
  config. It was left out of the IO/config redesign on purpose. When rewriting it:
  - decide which parts become config (at least a named preset such as `data.augment: default`, so a
    pipeline change shows up in saved configs);
  - keep the `ann_idx` label field (`dataset.ANN_IDX_FIELD`), so masks/area/iscrowd follow the
    boxes albumentations keeps;
  - `area` is the COCO area, which is only valid for area-preserving augmentations. Recompute it
    from the masks if scale/crop/affine transforms are added (see `docs/fixes_and_known_issues.md`).
