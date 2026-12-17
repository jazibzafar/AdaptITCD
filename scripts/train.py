"""Train + test one experiment.

    python scripts/train.py --paths configs/paths/local.yaml \
        --config configs/experiments/maskrcnn_oamtcd.yaml

Flow: config -> seed -> build model -> adaptation -> data -> engine -> fit -> test -> metric files.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse

import lightning as L
import torch
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import TensorBoardLogger

from adapt_itc.callbacks import TrainingStatsCallback
from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.datasets.datamodule import OAMTCDDataModule
from adapt_itc.io.config import TrainerCfg, load_config
from adapt_itc.io.yaml import dump_yaml
from adapt_itc.models.archs import ARCHS
from adapt_itc.training.engines import ENGINES
from adapt_itc.training.strategies import apply_adaptation
from adapt_itc.utils.run import BEST_CKPT_NAME, make_run_dir, write_run_metadata


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--paths", required=True, help="machine paths YAML (configs/paths/...)"
    )
    parser.add_argument("--config", required=True, help="experiment YAML")
    return parser.parse_args()


def build_checkpoint_callback(trainer_cfg: TrainerCfg, run_dir) -> ModelCheckpoint:
    """Keeps the best checkpoint (by ``trainer.monitor``) as best.ckpt, and last.ckpt."""
    return ModelCheckpoint(
        dirpath=run_dir,
        filename=BEST_CKPT_NAME,
        monitor=trainer_cfg.monitor.metric,
        mode=trainer_cfg.monitor.mode,
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )


def build_callbacks(trainer_cfg: TrainerCfg, stats, ckpt_callback):
    callbacks = [ckpt_callback]
    if trainer_cfg.early_stopping_patience is not None:
        callbacks.append(
            EarlyStopping(
                monitor=trainer_cfg.monitor.metric,
                patience=trainer_cfg.early_stopping_patience,
                mode=trainer_cfg.monitor.mode,
                verbose=True,
            )
        )
    callbacks += [
        LearningRateMonitor(logging_interval="step"),
        TrainingStatsCallback(stats),
    ]
    return callbacks


def select_test_checkpoint(
    ckpt_callback, fast_dev_run: bool
) -> tuple[str | None, dict]:
    """Best checkpoint if one was saved, else last; returns (ckpt_path for trainer.test, record)."""
    if fast_dev_run:
        # fast_dev_run writes no checkpoint, so test the in-memory weights.
        return None, {"checkpoint": None}
    has_best = bool(ckpt_callback.best_model_path)
    path = ckpt_callback.best_model_path if has_best else ckpt_callback.last_model_path
    if not has_best:
        print("Warning: no best checkpoint (validation never ran); testing last")
    # mmap avoids reading the weights just to get the epoch.
    epoch = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["epoch"]
    info = {"checkpoint": os.path.basename(path), "checkpoint_epoch": epoch}
    if has_best:
        info["monitor"] = ckpt_callback.monitor
        info["best_val_score"] = float(ckpt_callback.best_model_score)
    return path, info


def main():
    args = parse_args()
    cfg = load_config(args.paths, args.config)
    L.seed_everything(cfg.experiment.seed)
    run_dir = make_run_dir(cfg)
    print(f"Run directory: {run_dir}")

    model, spec = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, cfg.weights_file)
    adaptation_summary = apply_adaptation(
        model,
        cfg.adaptation,
        spec,
        pretrained_backbone=cfg.model.backbone.pretrained,
    )
    print(
        f"Adaptation: {cfg.adaptation.method} | parameters: {adaptation_summary['parameters']}"
    )
    write_run_metadata(run_dir, cfg, adaptation_summary)

    datamodule = OAMTCDDataModule(cfg.data, cfg.paths.data_root)
    engine = ENGINES[cfg.task](model, spec, cfg.model, cfg.optim, cfg.adaptation)

    t = cfg.trainer
    stats = {}
    ckpt_callback = build_checkpoint_callback(t, run_dir)
    trainer = L.Trainer(
        accelerator=t.accelerator,
        devices=t.devices,
        max_epochs=t.max_epochs,
        precision=t.precision,
        check_val_every_n_epoch=t.check_val_every_n_epoch,
        log_every_n_steps=t.log_every_n_steps,
        fast_dev_run=t.fast_dev_run,
        callbacks=build_callbacks(t, stats, ckpt_callback),
        logger=TensorBoardLogger(save_dir=run_dir, name="", default_hp_metric=False),
    )

    trainer.fit(engine, datamodule=datamodule)
    dump_yaml(stats, os.path.join(run_dir, "efficiency_metrics.yaml"))

    ckpt_path, ckpt_info = select_test_checkpoint(ckpt_callback, t.fast_dev_run)
    print(f"Testing checkpoint: {ckpt_info['checkpoint']}")
    trainer.test(engine, datamodule=datamodule, ckpt_path=ckpt_path)
    dump_yaml(
        {**engine.test_metrics, **ckpt_info},
        os.path.join(run_dir, "accuracy_metrics.yaml"),
    )


if __name__ == "__main__":
    main()
