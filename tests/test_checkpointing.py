"""Which weights train.py tests: best checkpoint, else the final weights (tiny model, CPU)."""

import os

import lightning as L
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from adapt_itc.io.config import MonitorCfg, TrainerCfg
from scripts.train import build_checkpoint_callback, select_test_weights

MONITOR = "val/bbox_map_50"
VAL_SCORES = [0.3, 0.5, 0.4]  # best at epoch 1, last at epoch 2


class TinyModule(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch[0]).sum()

    def validation_step(self, batch, batch_idx):
        pass

    def on_validation_epoch_end(self):
        self.log(MONITOR, VAL_SCORES[self.current_epoch])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _loader():
    return DataLoader(TensorDataset(torch.randn(4, 2)), batch_size=2)


def _fit(ckpt_dir, check_val_every_n_epoch=1):
    trainer_cfg = TrainerCfg(monitor=MonitorCfg(metric=MONITOR, mode="max"))
    ckpt_callback = build_checkpoint_callback(trainer_cfg, str(ckpt_dir))
    trainer = L.Trainer(
        max_epochs=len(VAL_SCORES),
        check_val_every_n_epoch=check_val_every_n_epoch,
        callbacks=[ckpt_callback],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
    )
    trainer.fit(TinyModule(), _loader(), _loader())
    return ckpt_callback, trainer


def test_best_checkpoint_is_tested_and_no_last_ckpt_is_written(tmp_path):
    ckpt_callback, trainer = _fit(tmp_path)
    assert os.listdir(tmp_path) == ["best.ckpt"]
    path, selection = select_test_weights(ckpt_callback, trainer)
    assert path == str(tmp_path / "best.ckpt")
    assert selection == {
        "checkpoint": "best",
        "epoch": 1,
        "step": 4,  # 2 optimizer steps per epoch
        "monitor": MONITOR,
        "best_val_score": pytest.approx(0.5),
    }


def test_final_weights_are_tested_when_validation_never_ran(tmp_path):
    ckpt_callback, trainer = _fit(tmp_path, check_val_every_n_epoch=10)
    assert not tmp_path.exists() or not os.listdir(tmp_path)
    path, selection = select_test_weights(ckpt_callback, trainer)
    assert path is None  # trainer.test uses the in-memory weights
    assert selection == {
        "checkpoint": "final",
        "epoch": len(VAL_SCORES) - 1,
        "step": 2 * len(VAL_SCORES),
        "monitor": MONITOR,
        "best_val_score": None,
    }
