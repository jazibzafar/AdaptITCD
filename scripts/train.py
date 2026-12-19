"""Train + test one experiment, or chosen combinations of a sweep.

    # one run: an experiment file, or a run's saved config.yaml
    python scripts/train.py --paths configs/paths/local.yaml \\
        --config configs/experiments/maskrcnn_oamtcd.yaml
    # sweep (a file with grid:): list it, run chosen combinations, or run all of them
    python scripts/train.py --paths ... --config configs/sweeps/main_grid.yaml --list
    python scripts/train.py --paths ... --config configs/sweeps/main_grid.yaml --index 17
    python scripts/train.py --paths ... --config configs/sweeps/main_grid.yaml --index 3,17,40-45
    python scripts/train.py --paths ... --config configs/sweeps/main_grid.yaml --all

One selected combination runs in this process (SLURM arrays: --index $SLURM_ARRAY_TASK_ID).
Several run one after another, each in a child process (`train.py --index i`), so GPU memory is
freed between runs and a failure doesn't stop the rest; the failed indices are printed at the end
in --index format. Every run creates a new run dir (no skip, no resume).

Flow of one run: seed -> create run dir -> config.yaml -> build model -> adaptation ->
metadata.yaml -> fit -> test the selected weights -> model.pt -> results.yaml (last) -> delete the
Lightning checkpoints. A run dir without results.yaml did not finish.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import subprocess
import sys

import lightning as L
import torch
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import TensorBoardLogger

from adapt_itc.callbacks import TrainingStatsCallback, ValidateAtMaxSteps
from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.datasets.datamodule import OAMTCDDataModule
from adapt_itc.io import Config, RunDir, has_grid, load_sweep, save_model
from adapt_itc.io.config import TrainerCfg
from adapt_itc.models.archs import ARCHS
from adapt_itc.training.engines import ENGINES
from adapt_itc.training.strategies import apply_adaptation


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--paths", required=True, help="machine paths YAML (configs/paths/...)"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="experiment or sweep YAML, or a run's config.yaml",
    )
    select = parser.add_mutually_exclusive_group()
    select.add_argument(
        "--list", action="store_true", help="print the combinations and exit"
    )
    select.add_argument(
        "--index", help="combinations to run: 17, or a list with ranges: 3,17,40-45"
    )
    select.add_argument("--all", action="store_true", help="run every combination")
    return parser, parser.parse_args(argv)


def parse_indices(spec: str, total: int) -> list[int]:
    """``"3,17,40-45"`` -> ``[3, 17, 40, 41, 42, 43, 44, 45]`` (sorted, no duplicates)."""
    indices = set()
    for part in spec.split(","):
        part = part.strip()
        try:
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-"))
                if lo > hi:
                    raise ValueError
                indices.update(range(lo, hi + 1))
            else:
                indices.add(int(part))
        except ValueError:
            raise ValueError(
                f"--index {spec!r}: {part!r} is not an index or a range like 40-45"
            ) from None
    bad = sorted(i for i in indices if not 0 <= i < total)
    if bad:
        raise ValueError(
            f"--index {spec!r}: {bad} out of range: the sweep has {total} "
            f"combinations (0-{total - 1})"
        )
    return sorted(indices)


def format_indices(indices) -> str:
    """The inverse of ``parse_indices``: ``[3, 17, 40, 41, 42]`` -> ``"3,17,40-42"``."""
    parts, indices = [], sorted(indices)
    i = 0
    while i < len(indices):
        j = i
        while j + 1 < len(indices) and indices[j + 1] == indices[j] + 1:
            j += 1
        parts.append(str(indices[i]) if i == j else f"{indices[i]}-{indices[j]}")
        i = j + 1
    return ",".join(parts)


def build_checkpoint_callback(
    trainer_cfg: TrainerCfg, ckpt_dir: str
) -> ModelCheckpoint:
    """Keeps only the best checkpoint by ``trainer.monitor``, as best.ckpt. No last.ckpt: under
    Lightning 2.6 it is stale when a monitor is set, and the final weights are in memory anyway."""
    return ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best",
        monitor=trainer_cfg.monitor.metric,
        mode=trainer_cfg.monitor.mode,
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )


def build_callbacks(trainer_cfg: TrainerCfg, ckpt_callback, stats_callback):
    callbacks = [ckpt_callback, ValidateAtMaxSteps()]
    if trainer_cfg.early_stopping_patience is not None:
        callbacks.append(
            EarlyStopping(
                monitor=trainer_cfg.monitor.metric,
                patience=trainer_cfg.early_stopping_patience,
                mode=trainer_cfg.monitor.mode,
                verbose=True,
            )
        )
    callbacks += [LearningRateMonitor(logging_interval="step"), stats_callback]
    return callbacks


def select_test_weights(
    ckpt_callback: ModelCheckpoint, trainer: L.Trainer
) -> tuple[str | None, dict]:
    """The best checkpoint if validation saved one, else the final in-memory weights.

    Returns ``(ckpt_path for trainer.test, selection record for results.yaml)``.
    """
    monitor = ckpt_callback.monitor
    path = ckpt_callback.best_model_path
    if path:
        # mmap avoids reading the weights just to get the epoch.
        ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        return path, {
            "checkpoint": "best",
            "epoch": ckpt["epoch"],
            "step": ckpt["global_step"],
            "monitor": monitor,
            "best_val_score": float(ckpt_callback.best_model_score),
        }
    print("No best checkpoint (validation never ran): testing the final weights")
    return None, {
        "checkpoint": "final",
        "epoch": trainer.current_epoch
        - 1,  # after fit, current_epoch = epochs finished
        "step": trainer.global_step,
        "monitor": monitor,
        "best_val_score": None,
    }


def run_one(cfg: Config, sweep: dict | None) -> None:
    L.seed_everything(cfg.experiment.seed)
    run = RunDir.create(cfg)
    print(f"Run directory: {run.path}")
    run.write_config(cfg)

    model, spec = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, cfg.weights_file)
    adaptation_summary = apply_adaptation(
        model, cfg.adaptation, spec, pretrained_backbone=cfg.model.backbone.pretrained
    )
    print(
        f"Adaptation: {cfg.adaptation.method} | parameters: {adaptation_summary['parameters']}"
    )
    run.write_metadata(cfg, adaptation_summary, sweep=sweep)

    datamodule = OAMTCDDataModule(cfg.data, cfg.paths.data_root)
    engine = ENGINES[cfg.task](model, spec, cfg.model, cfg.optim, cfg.adaptation)

    t = cfg.trainer
    accumulate = cfg.data.accumulate_grad_batches
    ckpt_callback = build_checkpoint_callback(t, run.ckpt_dir)
    stats_callback = TrainingStatsCallback()
    trainer = L.Trainer(
        accelerator=t.accelerator,
        devices=t.devices,
        max_steps=t.max_steps,  # optimizer steps
        max_epochs=-1,
        accumulate_grad_batches=accumulate,
        precision=t.precision,
        # Validation about every val_every_n_steps optimizer steps, counted over the whole run.
        # Lightning counts this interval in micro-batches, hence the accumulation factor (the
        # epoch-end partial accumulations make it drift slightly); ValidateAtMaxSteps adds the
        # validation at the last step.
        check_val_every_n_epoch=None,
        val_check_interval=t.val_every_n_steps * accumulate,
        log_every_n_steps=t.log_every_n_steps,
        fast_dev_run=t.fast_dev_run,
        callbacks=build_callbacks(t, ckpt_callback, stats_callback),
        logger=TensorBoardLogger(
            save_dir=run.tb_dir, name="", version="", default_hp_metric=False
        ),
        default_root_dir=run.path,
    )
    trainer.fit(engine, datamodule=datamodule)

    ckpt_path, selection = select_test_weights(ckpt_callback, trainer)
    print(
        f"Testing the {selection['checkpoint']} weights "
        f"(step {selection['step']}, epoch {selection['epoch']})"
    )
    logged = trainer.test(engine, datamodule=datamodule, ckpt_path=ckpt_path)[0]
    test_metrics = {name: logged[name] for name in engine.TEST_METRICS}

    save_model(run, engine.model, cfg)  # trainer.test loaded the tested weights into it
    run.write_results(
        test=test_metrics, selection=selection, efficiency=stats_callback.stats
    )
    run.remove_checkpoints()
    print(f"Done: {run.path}")


def run_children(paths: str, config: str, indices: list[int]) -> list[int]:
    """Run each index as ``train.py --index i`` in a child process; returns the failed ones."""
    failed = []
    for n, i in enumerate(indices, 1):
        print(f"\n=== [{n}/{len(indices)}] sweep index {i} ===", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--paths", paths]
        result = subprocess.run([*cmd, "--config", config, "--index", str(i)])
        if result.returncode != 0:
            print(f"=== sweep index {i} failed (exit code {result.returncode}) ===")
            failed.append(i)
    return failed


def main(argv=None):
    parser, args = parse_args(argv)
    cfgs = load_sweep(args.paths, args.config)  # every combination validated up front
    is_sweep = has_grid(args.config)

    if args.list:
        width = len(str(len(cfgs) - 1))
        for i, cfg in enumerate(cfgs):
            print(f"{i:>{width}}  {cfg.experiment.group or '-'}/{cfg.name}")
        return
    if args.index is not None:
        try:
            indices = parse_indices(args.index, len(cfgs))
        except ValueError as e:
            parser.error(str(e))
    elif args.all or not is_sweep:
        indices = list(range(len(cfgs)))
    else:
        parser.error(
            f"{args.config} is a sweep of {len(cfgs)} combinations: "
            "pass --list, --index or --all"
        )

    if len(indices) == 1:
        i = indices[0]
        sweep = (
            {"file": os.path.abspath(args.config), "index": i, "total": len(cfgs)}
            if is_sweep
            else None
        )
        run_one(cfgs[i], sweep)
        return

    failed = run_children(args.paths, args.config, indices)
    print(f"\n{len(indices) - len(failed)}/{len(indices)} runs finished")
    if failed:
        print(f"Failed: --index {format_indices(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
