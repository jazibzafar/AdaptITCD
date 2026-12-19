"""Crown-box statistics and RPN anchor coverage (hyperparameter search, step 2).

    python scripts/hparams/anchor_stats.py --paths configs/paths/local.yaml [-o anchor_stats.yaml]

No training. Reads the COCO boxes of the training folds (default 0-3), scales them as the model's
``GeneralizedRCNNTransform`` would, and reports:

* box size (sqrt of area) and aspect ratio (h / w) percentiles, overall and per label;
* the most boxes in one tile per split (``roi_heads.detections_per_img`` must cover val/test);
* anchor coverage: the share of boxes whose best anchor has IoU >= 0.7 (the RPN's
  ``fg_iou_thresh``), for the current defaults (``RPNCfg``) and a grid of candidates: level ``i``
  gets ``k`` sizes ``s0 * f**(i + j/k)``, ``j = 0..k-1`` (``k = 1`` is torchvision's usual one size
  per level), times a few aspect-ratio sets.

Anchors are built exactly as torchvision builds them (``AnchorGenerator.generate_anchors``: rounded
shapes, centred on multiples of each level's stride). Replace the defaults only if a candidate
clearly covers more boxes (see docs/hparam_search_design.md); that is a manual edit of ``RPNCfg``
and needs the golden files re-recorded.
"""

import argparse
import collections
import itertools
import json
import os

import numpy as np
from torchvision.models.detection.anchor_utils import AnchorGenerator

from adapt_itc.datasets.constants import LABELS, NUM_FOLDS
from adapt_itc.io import dump_yaml, load_paths
from adapt_itc.io.config import FPN_LEVELS, MaskRCNNCfg, RPNCfg

# 0.7: an anchor this close to a box is a positive in RPN training
FG_IOU = RPNCfg.fg_iou_thresh
STRIDES = (4, 8, 16, 32)  # FPN levels "0".."3" of every backbone wrapper
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
SIZE_BINS = (0, 16, 32, 64, 128, 256, 512, np.inf)

# Candidate grid: k sizes per level, s0 * f**(level + j/k), times these aspect-ratio sets.
CANDIDATE_S0 = (8, 10, 12, 16, 20, 24, 32)
CANDIDATE_FACTORS = (2.0, 2.5, 3.0)
CANDIDATE_SCALES_PER_LEVEL = (1, 2, 3)
CANDIDATE_RATIOS = ((0.5, 1.0, 2.0), (0.5, 0.75, 1.0, 1.33, 2.0))

assert len(STRIDES) == FPN_LEVELS
_GENERATOR = AnchorGenerator()  # only its generate_anchors() is used


# --------------------------------------------------------------------------- data


def read_boxes(data_root: str, ann_file: str, img_size: int):
    """Boxes (xyxy, in model input pixels), labels and per-tile counts of one COCO file.

    Images without annotations are skipped, as in the dataset. Boxes are scaled like torchvision's
    ``GeneralizedRCNNTransform`` with ``min_size = max_size = img_size``.
    """
    with open(os.path.join(data_root, ann_file)) as f:
        data = json.load(f)
    scale = {
        im["id"]: min(
            img_size / min(im["width"], im["height"]),
            img_size / max(im["width"], im["height"]),
        )
        for im in data["images"]
    }
    boxes, labels, per_tile = [], [], collections.Counter()
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        s = scale[a["image_id"]]
        boxes.append((x * s, y * s, (x + w) * s, (y + h) * s))
        labels.append(a["category_id"])
        per_tile[a["image_id"]] += 1
    return (
        np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        np.asarray(labels, dtype=np.int64),
        per_tile,
    )


# --------------------------------------------------------------------------- anchors


def base_anchors(sizes, aspect_ratios) -> np.ndarray:
    """torchvision's zero-centred anchor shapes for one level's sizes, ``[A, 4]`` xyxy."""
    return (
        _GENERATOR.generate_anchors(list(sizes), list(aspect_ratios)).double().numpy()
    )


def _iou(boxes: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Elementwise IoU of broadcastable ``[..., 4]`` xyxy arrays."""
    lt = np.maximum(boxes[..., :2], anchors[..., :2])
    rb = np.minimum(boxes[..., 2:], anchors[..., 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=-1)
    area_b = np.prod(boxes[..., 2:] - boxes[..., :2], axis=-1)
    area_a = np.prod(anchors[..., 2:] - anchors[..., :2], axis=-1)
    return inter / (area_b + area_a - inter)


def best_anchor_iou(
    boxes: np.ndarray, level_sizes, aspect_ratios, img_size: int, strides=STRIDES
) -> np.ndarray:
    """For each box, the highest IoU with any anchor of any level (``[N]``).

    ``level_sizes`` has one tuple of anchor sizes per FPN level, as torchvision's
    ``AnchorGenerator(sizes=...)`` takes them.

    Anchors of a level sit at ``k * stride`` for ``k = 0 .. img_size // stride - 1``. The best one
    for a box is centred on one of the two grid points around the box centre (per axis), so only
    those 4 positions are checked; ``tests/test_anchor_stats.py`` compares this with all anchors.
    """
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2  # [N, 2]
    best = np.zeros(len(boxes))
    for sizes, stride in zip(level_sizes, strides, strict=True):
        shapes = base_anchors(sizes, aspect_ratios)  # [A, 4]
        last = img_size // stride - 1
        lo = np.clip(np.floor(centres / stride), 0, last)
        for dx, dy in itertools.product((0, 1), repeat=2):
            grid = np.clip(lo + np.array([dx, dy]), 0, last) * stride  # [N, 2]
            anchors = shapes[None] + np.tile(grid, 2)[:, None]  # [N, A, 4]
            best = np.maximum(best, _iou(boxes[:, None], anchors).max(axis=1))
    return best


def coverage(best_iou: np.ndarray, threshold: float = FG_IOU) -> float:
    return float((best_iou >= threshold).mean())


# --------------------------------------------------------------------------- report


def percentiles(values: np.ndarray) -> dict:
    return {
        f"p{q}": round(float(v), 2)
        for q, v in zip(PERCENTILES, np.percentile(values, q=PERCENTILES))
    }


def box_stats(boxes: np.ndarray, labels: np.ndarray) -> dict:
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    size, ratio = np.sqrt(w * h), h / w
    groups = {"all": np.ones(len(boxes), bool)} | {
        LABELS[k]: labels == k for k in sorted(LABELS)
    }
    return {
        name: {
            "boxes": int(m.sum()),
            "size": percentiles(size[m]),
            "aspect_ratio_h_over_w": percentiles(ratio[m]),
        }
        for name, m in groups.items()
        if m.any()
    }


def coverage_report(boxes, labels, level_sizes, ratios, img_size) -> dict:
    best = best_anchor_iou(boxes, level_sizes, ratios, img_size)
    size = np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1))
    by_size = {}
    for lo, hi in itertools.pairwise(SIZE_BINS):
        m = (size >= lo) & (size < hi)
        if m.any():
            by_size[f"{lo}-{hi}"] = {
                "boxes": int(m.sum()),
                "coverage": round(coverage(best[m]), 4),
            }
    per_location = len(level_sizes[0]) * len(ratios)
    return {
        "anchor_sizes": [[int(s) for s in sizes] for sizes in level_sizes],
        "aspect_ratios": list(ratios),
        "anchors_per_location": per_location,
        # every anchor of one image: the RPN matches each box against all of them
        "anchors_per_image": per_location
        * sum((img_size // stride) ** 2 for stride in STRIDES),
        "coverage": round(coverage(best), 4),
        "coverage_iou_0.5": round(coverage(best, 0.5), 4),
        "mean_best_iou": round(float(best.mean()), 4),
        "coverage_per_label": {
            LABELS[k]: round(coverage(best[labels == k]), 4)
            for k in sorted(LABELS)
            if (labels == k).any()
        },
        "coverage_per_size": by_size,
    }


def candidate_grid():
    """``(level_sizes, ratios)``: level i has k sizes ``s0 * f**(i + j/k)``, j = 0..k-1."""
    for s0, f, k, ratios in itertools.product(
        CANDIDATE_S0, CANDIDATE_FACTORS, CANDIDATE_SCALES_PER_LEVEL, CANDIDATE_RATIOS
    ):
        level_sizes = tuple(
            tuple(round(s0 * f ** (i + j / k)) for j in range(k))
            for i in range(FPN_LEVELS)
        )
        yield level_sizes, ratios


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--paths", required=True, help="machine paths YAML (for data_root)")
    p.add_argument(
        "--folds", type=int, nargs="+", default=[0, 1, 2, 3], help="training folds"
    )
    p.add_argument("--top", type=int, default=10, help="candidates to print")
    p.add_argument("-o", "--out", help="write the full report as YAML")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data_root = load_paths(args.paths).data_root
    img_size = MaskRCNNCfg.__dataclass_fields__["img_size"].default
    rpn = RPNCfg()

    # Tiles per split: detections_per_img must cover the densest val/test tile.
    max_per_tile = {}
    for name in [f"fold_{k}" for k in range(NUM_FOLDS)] + ["test"]:
        ann = f"coco_annotations_{name}.json"
        if os.path.exists(os.path.join(data_root, ann)):
            _, _, per_tile = read_boxes(data_root, ann, img_size)
            max_per_tile[name] = max(per_tile.values(), default=0)

    parts = [
        read_boxes(data_root, f"coco_annotations_fold_{k}.json", img_size)
        for k in args.folds
    ]
    boxes = np.concatenate([p[0] for p in parts])
    labels = np.concatenate([p[1] for p in parts])
    stats = box_stats(boxes, labels)
    print(
        f"{len(boxes)} boxes in folds {args.folds} (sizes in input pixels, img_size {img_size})"
    )
    for name, s in stats.items():
        print(f"  {name:<11} n={s['boxes']:<7} size {s['size']}")
        print(f"  {'':<11} {'':<9} h/w  {s['aspect_ratio_h_over_w']}")
    print("Most boxes in one tile:", max_per_tile)

    default = coverage_report(
        boxes, labels, rpn.anchor_sizes, rpn.aspect_ratios, img_size
    )
    candidates = sorted(
        (
            coverage_report(boxes, labels, sizes, ratios, img_size)
            for sizes, ratios in candidate_grid()
        ),
        key=lambda r: r["coverage"],
        reverse=True,
    )

    def row(r, tag=""):
        sizes = r["anchor_sizes"]
        span = (
            f"{sizes[0]} .. {sizes[-1]}"
            if len(sizes[0]) > 1
            else str([s[0] for s in sizes])
        )
        per_label = " ".join(f"{k} {v:.3f}" for k, v in r["coverage_per_label"].items())
        print(
            f"  {span:<30} {tuple(r['aspect_ratios'])!s:<27} {r['anchors_per_location']:>3} "
            f"{r['coverage']:.3f}  {r['coverage_iou_0.5']:.3f}  {r['mean_best_iou']:.3f}  "
            f"{per_label} {tag}"
        )

    print(
        f"\nAnchor coverage: sizes per level, ratios, anchors per location, share with best IoU "
        f">= {FG_IOU}, >= 0.5, mean best IoU, per label:"
    )
    row(default, "<- current default")
    for r in candidates[: args.top]:
        row(r)
    print("\nCoverage by box size, default vs best candidate:")
    best = candidates[0]
    for bin_name, d in default["coverage_per_size"].items():
        b = best["coverage_per_size"][bin_name]
        print(
            f"  {bin_name:>9}: n={d['boxes']:<7} {d['coverage']:.3f} -> {b['coverage']:.3f}"
        )
    print(
        f"\nBest candidate gains {100 * (best['coverage'] - default['coverage']):+.1f} points of "
        f"coverage, with {best['anchors_per_image']} anchors per image "
        f"(default {default['anchors_per_image']})."
    )

    if args.out:
        dump_yaml(
            {
                "folds": args.folds,
                "img_size": img_size,
                "fg_iou_thresh": FG_IOU,
                "max_boxes_per_tile": max_per_tile,
                "box_stats": stats,
                "default": default,
                "candidates": candidates,
            },
            args.out,
        )
        print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
