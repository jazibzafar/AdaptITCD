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
from adapt_itc.utils.run import make_run_dir, write_run_metadata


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


def build_callbacks(cfg, run_dir, stats):
    callbacks = [ModelCheckpoint(dirpath=run_dir, save_last=True)]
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
        k: v for k, v in to_plain(cfg.trainer).items() if k != "early_stopping"
    }
    trainer = L.Trainer(
        callbacks=build_callbacks(cfg, run_dir, stats),
        logger=TensorBoardLogger(save_dir=run_dir, name="", default_hp_metric=False),
        **trainer_kwargs,
    )

    trainer.fit(engine, datamodule=datamodule)
    write_dict_to_yaml(
        os.path.join(run_dir, "efficiency_metrics.yaml"), make_yaml_safe(stats)
    )

    # fast_dev_run writes no checkpoint, so test the in-memory weights in that case.
    ckpt_path = None if trainer_kwargs.get("fast_dev_run") else "last"
    trainer.test(engine, datamodule=datamodule, ckpt_path=ckpt_path)
    write_dict_to_yaml(
        os.path.join(run_dir, "accuracy_metrics.yaml"),
        make_yaml_safe(engine.test_metrics),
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
