"""Train + test one experiment.

    python scripts/train.py --paths configs/paths/local.yaml \\
        --config configs/experiments/maskrcnn_oamtcd.yaml

Flow: load config -> seed -> create run dir -> config.yaml -> build model -> adaptation ->
metadata.yaml -> fit -> test the selected weights -> model.pt -> results.yaml (last) -> delete the
Lightning checkpoints. A run dir without results.yaml did not finish.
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
from adapt_itc.io import RunDir, load_config, save_model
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
        "--config", required=True, help="experiment YAML, or a run's config.yaml"
    )
    return parser.parse_args(argv)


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
            "monitor": monitor,
            "best_val_score": float(ckpt_callback.best_model_score),
        }
    print("No best checkpoint (validation never ran): testing the final weights")
    return None, {
        "checkpoint": "final",
        "epoch": trainer.current_epoch
        - 1,  # after fit, current_epoch = epochs finished
        "monitor": monitor,
        "best_val_score": None,
    }


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.paths, args.config)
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
    run.write_metadata(cfg, adaptation_summary)

    datamodule = OAMTCDDataModule(cfg.data, cfg.paths.data_root)
    engine = ENGINES[cfg.task](model, spec, cfg.model, cfg.optim, cfg.adaptation)

    t = cfg.trainer
    ckpt_callback = build_checkpoint_callback(t, run.ckpt_dir)
    stats_callback = TrainingStatsCallback()
    trainer = L.Trainer(
        accelerator=t.accelerator,
        devices=t.devices,
        max_epochs=t.max_epochs,
        precision=t.precision,
        check_val_every_n_epoch=t.check_val_every_n_epoch,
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
    print(f"Testing the {selection['checkpoint']} weights (epoch {selection['epoch']})")
    logged = trainer.test(engine, datamodule=datamodule, ckpt_path=ckpt_path)[0]
    test_metrics = {name: logged[name] for name in engine.TEST_METRICS}

    save_model(run, engine.model, cfg)  # trainer.test loaded the tested weights into it
    run.write_results(
        test=test_metrics, selection=selection, efficiency=stats_callback.stats
    )
    run.remove_checkpoints()
    print(f"Done: {run.path}")


if __name__ == "__main__":
    main()
