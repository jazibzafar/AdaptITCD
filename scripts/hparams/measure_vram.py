"""Peak GPU memory per (backbone, weights, method) on the densest tile (hyperparameter search).

    python scripts/hparams/measure_vram.py --paths configs/paths/local.yaml \\
        [--config configs/sweeps/main_grid.yaml] [--fold 4] [--steps 3] [--batch-size N] \\
        [-o vram.yaml]

Checks that ``MICRO_BATCH`` (io/config.py) fits the GPU. Every distinct (backbone, weights,
method) of the config or sweep file is measured once (seeds and folds don't change memory). Each
runs in its own child process, built exactly as ``train.py`` builds a run: pretrained weights,
adaptation, the task engine with its optimizer, ``trainer.precision`` and gradient accumulation.

* **train:** ``--steps`` optimizer steps on micro-batches that are all copies of the densest tile
  of ``--fold`` (most annotations; fold 4, the validation fold, by default). The first step
  allocates the optimizer state, so the peak is reached within a few steps.
* **val:** one validation pass over one micro-batch of the same tile, with the ROI heads' score
  threshold at 0 and NMS off, so every image keeps ``detections_per_img`` detections (an untrained
  model would otherwise keep few, which underestimates the memory). The detections per image are
  recorded (``val_detections``).

Reports peak allocated and reserved memory (GiB). Writes no run dir and trains nothing kept.
``--batch-size`` replaces the micro-batch of every combination (``data.effective_batch_size``
must still be a multiple of it), to try other values than ``MICRO_BATCH``.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import dataclasses
import subprocess
import sys
import tempfile

import lightning as L
import torch
from torch.utils.data import DataLoader, Subset

from adapt_itc.callbacks import TrainingStatsCallback
from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.datasets.dataset import OAMTCDCOCODataset
from adapt_itc.io import dump_yaml, load_sweep, load_yaml
from adapt_itc.models.archs import ARCHS
from adapt_itc.training.engines import ENGINES
from adapt_itc.training.strategies import apply_adaptation
from adapt_itc.utils.misc import collate_fn

DEFAULT_CONFIG = "configs/sweeps/main_grid.yaml"
GIB = 1024**3


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--paths", required=True, help="machine paths YAML")
    p.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"experiment or sweep YAML whose combinations to measure ({DEFAULT_CONFIG})",
    )
    p.add_argument(
        "--fold", type=int, default=4, help="fold to take the densest tile from"
    )
    p.add_argument("--steps", type=int, default=3, help="optimizer steps to train")
    p.add_argument("--batch-size", type=int, help="micro-batch for every combination")
    p.add_argument("-o", "--out", help="write the results as YAML")
    # internal: measure one combination in this process and write its result here
    p.add_argument("--index", type=int, help=argparse.SUPPRESS)
    p.add_argument("--result", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def combinations(paths: str, config: str, batch_size: int | None) -> list:
    """One config per distinct (backbone, weights, method), in file order."""
    seen, cfgs = set(), []
    for cfg in load_sweep(paths, config):
        key = (
            cfg.model.backbone.name,
            cfg.model.backbone.weights,
            cfg.adaptation.method,
        )
        if key in seen:
            continue
        seen.add(key)
        if batch_size is not None:
            cfg = dataclasses.replace(
                cfg, data=dataclasses.replace(cfg.data, batch_size=batch_size)
            )
        cfgs.append(cfg)
    return cfgs


def densest_tile(data_root: str, fold: int) -> tuple[OAMTCDCOCODataset, int, dict]:
    """The dataset of ``fold`` (no augmentation, with masks) and the index of its densest tile."""
    dataset = OAMTCDCOCODataset(
        root_dir=data_root, folds=[fold], transforms=None, return_masks=True
    )
    counts = [len(dataset.anns_by_image[i]) for i in dataset.image_ids]
    idx = max(range(len(counts)), key=counts.__getitem__)
    image = dataset.imgs_by_id[dataset.image_ids[idx]]
    return (
        dataset,
        idx,
        {"fold": fold, "file": image["file_name"], "boxes": counts[idx]},
    )


def measure_one(cfg, fold: int, steps: int) -> dict:
    """Train ``steps`` optimizer steps, then validate once, on copies of the densest tile."""
    L.seed_everything(cfg.experiment.seed, verbose=False)
    dataset, idx, tile = densest_tile(cfg.paths.data_root, fold)
    micro, accumulate = cfg.data.batch_size, cfg.data.accumulate_grad_batches
    result = {
        "backbone": cfg.model.backbone.name,
        "weights": cfg.model.backbone.weights,
        "method": cfg.adaptation.method,
        "batch_size": micro,
        "accumulate_grad_batches": accumulate,
        "precision": cfg.trainer.precision,
        "tile": tile,
    }

    model, spec = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, cfg.weights_file)
    apply_adaptation(
        model, cfg.adaptation, spec, pretrained_backbone=cfg.model.backbone.pretrained
    )
    engine = ENGINES[cfg.task](model, spec, cfg.model, cfg.optim, cfg.adaptation)
    train_loader = DataLoader(
        Subset(dataset, [idx] * (micro * accumulate * steps)),
        batch_size=micro,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        Subset(dataset, [idx] * micro), batch_size=micro, collate_fn=collate_fn
    )
    stats = TrainingStatsCallback()
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision=cfg.trainer.precision,
        max_steps=steps,
        max_epochs=-1,
        accumulate_grad_batches=accumulate,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        callbacks=[stats],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    try:
        trainer.fit(engine, train_dataloaders=train_loader)
        result["train_peak_allocated_gib"] = stats.stats["peak_vram_mb"] / 1024
        result["train_peak_reserved_gib"] = stats.stats["peak_reserved_mb"] / 1024
    except torch.OutOfMemoryError:
        result["train_peak_allocated_gib"] = result["train_peak_reserved_gib"] = "OOM"
        result["val_peak_allocated_gib"] = result["val_peak_reserved_gib"] = "skipped"
        return result

    # Validation: keep every detection up to detections_per_img (worst case for memory). An NMS
    # threshold of 1 suppresses nothing (IoU never exceeds 1).
    model.roi_heads.score_thresh = 0.0
    model.roi_heads.nms_thresh = 1.0
    detections = []
    forward = model.forward

    def counting_forward(images, targets=None):
        outputs = forward(images, targets)
        if not model.training:
            detections.extend(len(o["boxes"]) for o in outputs)
        return outputs

    model.forward = counting_forward
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        # A trainer of its own: the training one has limit_val_batches=0, which validate obeys.
        L.Trainer(
            accelerator="gpu",
            devices=1,
            precision=cfg.trainer.precision,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        ).validate(engine, dataloaders=val_loader, verbose=False)
        result["val_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
        result["val_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        result["val_detections"] = detections
    except torch.OutOfMemoryError:
        result["val_peak_allocated_gib"] = result["val_peak_reserved_gib"] = "OOM"
    return result


def run_child(args, index: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        result_file = os.path.join(tmp, "result.yaml")
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--paths",
            args.paths,
            "--config",
            args.config,
            "--fold",
            str(args.fold),
            "--steps",
            str(args.steps),
            "--index",
            str(index),
            "--result",
            result_file,
        ]
        if args.batch_size is not None:
            cmd += ["--batch-size", str(args.batch_size)]
        proc = subprocess.run(cmd)
        if proc.returncode != 0 or not os.path.exists(result_file):
            return {"error": f"exit code {proc.returncode}"}
        return load_yaml(result_file)


def _gib(value) -> str:
    return f"{value:6.2f}" if isinstance(value, float) else f"{value!s:>6}"


def main(argv=None):
    args = parse_args(argv)
    cfgs = combinations(args.paths, args.config, args.batch_size)

    if args.index is not None:  # child: one combination
        dump_yaml(measure_one(cfgs[args.index], args.fold, args.steps), args.result)
        return

    if not torch.cuda.is_available():
        sys.exit("measure_vram.py needs a CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    gpu = {"name": props.name, "total_gib": round(props.total_memory / GIB, 2)}
    print(f"GPU: {gpu['name']}, {gpu['total_gib']} GiB; {len(cfgs)} combinations")

    results = []
    for i, cfg in enumerate(cfgs):
        print(
            f"\n=== [{i + 1}/{len(cfgs)}] {cfg.model.backbone.name} "
            f"{cfg.adaptation.method} (micro-batch {cfg.data.batch_size}) ===",
            flush=True,
        )
        r = run_child(args, i)
        r.setdefault("backbone", cfg.model.backbone.name)
        r.setdefault("method", cfg.adaptation.method)
        r.setdefault("batch_size", cfg.data.batch_size)
        results.append(r)

    tile = next((r["tile"] for r in results if "tile" in r), None)
    if tile:
        print(f"\nTile: fold {tile['fold']}, {tile['file']}, {tile['boxes']} boxes")
    print(
        f"{'backbone':<16}{'method':<8}{'batch':>5}  "
        f"{'train alloc':>11} {'reserved':>8}  {'val alloc':>9} {'reserved':>8}  (GiB)"
        "  val detections"
    )
    for r in results:
        if "error" in r:
            print(
                f"{r['backbone']:<16}{r['method']:<8}{r['batch_size']:>5}  {r['error']}"
            )
            continue
        print(
            f"{r['backbone']:<16}{r['method']:<8}{r['batch_size']:>5}  "
            f"{_gib(r['train_peak_allocated_gib']):>11} {_gib(r['train_peak_reserved_gib']):>8}  "
            f"{_gib(r['val_peak_allocated_gib']):>9} {_gib(r['val_peak_reserved_gib']):>8}"
            f"  {r.get('val_detections', '-')}"
        )
    if args.out:
        dump_yaml({"gpu": gpu, "steps": args.steps, "results": results}, args.out)
        print(f"Results: {args.out}")


if __name__ == "__main__":
    main()
