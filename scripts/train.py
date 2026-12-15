"""Train + test one experiment from YAML config.

    python scripts/train.py --config configs/paths/local.yaml configs/experiments/maskrcnn_oamtcd.yaml \
        --set model.backbone.name=convnext model.backbone.pretrained=true adaptation.method=lora \
              data.split=full experiment.seed_tag=s1

Flow: config -> seed -> build model -> adaptation -> data -> engine -> fit -> test -> metric files
-> prediction on the candidate image.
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
from adapt_itc.config import load_config, to_plain
from adapt_itc.datasets.datamodule import OAMTCDDataModule
from adapt_itc.inference.predict import predict_image, read_image, save_inference_image
from adapt_itc.models.integrations.torchvision.mask_rcnn import build_mask_rcnn
from adapt_itc.training.engines import get_engine_cls
from adapt_itc.training.strategies import apply_adaptation, is_pretrained_backbone
from adapt_itc.utils.io import make_yaml_safe, write_dict_to_yaml
from adapt_itc.utils.run import BEST_CKPT_NAME, make_run_dir, write_run_metadata

# trainer.* keys that configure callbacks instead of being passed to lightning.Trainer
CALLBACK_KEYS = ("early_stopping", "best_checkpoint")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        nargs="+",
        required=True,
        help="YAML files, merged in order (later wins)",
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="overrides, e.g. optim.lr=1e-4",
    )
    return parser.parse_args()


def build_checkpoint_callback(cfg, run_dir) -> ModelCheckpoint:
    """Always keeps last.ckpt; with ``trainer.best_checkpoint`` also keeps the best one as best.ckpt."""
    best = cfg.trainer.get("best_checkpoint")
    if not best:
        return ModelCheckpoint(dirpath=run_dir, save_last=True)
    return ModelCheckpoint(
        dirpath=run_dir,
        filename=BEST_CKPT_NAME,
        monitor=best.monitor,
        mode=best.get("mode", "max"),
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )


def build_callbacks(cfg, run_dir, stats, ckpt_callback):
    callbacks = [ckpt_callback]
    es = cfg.trainer.get("early_stopping")
    if es:
        callbacks.append(
            EarlyStopping(
                monitor=es.monitor,
                patience=es.patience,
                mode=es.get("mode", "max"),
                verbose=True,
            )
        )
    callbacks += [
        LearningRateMonitor(logging_interval="step"),
        TrainingStatsCallback(stats),
    ]
    return callbacks


def select_test_checkpoint(ckpt_callback, trainer_kwargs) -> tuple[str | None, dict]:
    """Best checkpoint if one was saved, else last; returns (ckpt_path for trainer.test, record)."""
    if trainer_kwargs.get("fast_dev_run"):
        # fast_dev_run writes no checkpoint, so test the in-memory weights.
        return None, {"checkpoint": None}
    # Without a monitor, Lightning's best_model_path is just the latest epoch checkpoint.
    has_best = bool(ckpt_callback.monitor and ckpt_callback.best_model_path)
    path = ckpt_callback.best_model_path if has_best else ckpt_callback.last_model_path
    if ckpt_callback.monitor and not has_best:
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
    cfg = load_config(args.config, args.set)
    L.seed_everything(cfg.experiment.seed)
    run_dir = make_run_dir(cfg)
    print(f"Run directory: {run_dir}")

    model, spec = build_mask_rcnn(cfg.model)
    adaptation_summary = apply_adaptation(
        model,
        cfg.adaptation,
        spec,
        pretrained_backbone=is_pretrained_backbone(cfg.model),
    )
    print(
        f"Adaptation: {cfg.adaptation.method} | parameters: {adaptation_summary['parameters']}"
    )
    write_run_metadata(run_dir, cfg, adaptation_summary)

    datamodule = OAMTCDDataModule(cfg.data)
    engine = get_engine_cls(cfg.task)(model, cfg, spec)

    stats = {}
    trainer_kwargs = {
        k: v for k, v in to_plain(cfg.trainer).items() if k not in CALLBACK_KEYS
    }
    ckpt_callback = build_checkpoint_callback(cfg, run_dir)
    trainer = L.Trainer(
        callbacks=build_callbacks(cfg, run_dir, stats, ckpt_callback),
        logger=TensorBoardLogger(save_dir=run_dir, name="", default_hp_metric=False),
        **trainer_kwargs,
    )

    trainer.fit(engine, datamodule=datamodule)
    write_dict_to_yaml(
        os.path.join(run_dir, "efficiency_metrics.yaml"), make_yaml_safe(stats)
    )

    ckpt_path, ckpt_info = select_test_checkpoint(ckpt_callback, trainer_kwargs)
    print(f"Testing checkpoint: {ckpt_info['checkpoint']}")
    trainer.test(engine, datamodule=datamodule, ckpt_path=ckpt_path)
    write_dict_to_yaml(
        os.path.join(run_dir, "accuracy_metrics.yaml"),
        make_yaml_safe({**engine.test_metrics, **ckpt_info}),
    )

    candidate = (cfg.get("predict") or {}).get("candidate_image")
    if candidate:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        image = read_image(candidate)
        output = predict_image(engine.model.to(device), image, device=device)
        save_inference_image(
            image,
            output,
            os.path.join(run_dir, "candidate_img.png"),
            threshold=cfg.predict.get("score_threshold", 0.5),
        )


if __name__ == "__main__":
    main()
