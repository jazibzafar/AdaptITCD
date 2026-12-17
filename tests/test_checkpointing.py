"""Best/last checkpoint selection in scripts/train.py and predict.py (tiny model, CPU)."""

import os

import lightning as L
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from adapt_itc.inference.predict import _resolve_run_paths
from adapt_itc.utils.misc import DotDict
from scripts.train import build_checkpoint_callback, select_test_checkpoint

MONITOR = "val/bbox_mAP_50"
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


def _fit(run_dir, best_checkpoint):
    cfg = DotDict(
        trainer=DotDict(
            best_checkpoint=DotDict(monitor=MONITOR, mode="max")
            if best_checkpoint
            else None
        )
    )
    ckpt_callback = build_checkpoint_callback(cfg, str(run_dir))
    trainer = L.Trainer(
        max_epochs=len(VAL_SCORES),
        callbacks=[ckpt_callback],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
    )
    trainer.fit(TinyModule(), _loader(), _loader())
    return ckpt_callback


@pytest.mark.xfail(
    tuple(int(x) for x in L.__version__.split(".")[:2]) >= (2, 6),
    reason="Lightning >= 2.6 leaves last.ckpt at the best epoch when a monitor is set; "
    "see 'Open' in docs/fixes_and_known_issues.md (fixed by the IO redesign, step 2)",
    strict=True,
)
def test_best_checkpoint_is_tested_and_predicted(tmp_path):
    ckpt_callback = _fit(tmp_path, best_checkpoint=True)
    assert sorted(f for f in os.listdir(tmp_path) if f.endswith(".ckpt")) == [
        "best.ckpt",
        "last.ckpt",
    ]
    path, info = select_test_checkpoint(ckpt_callback, {})
    assert path == str(tmp_path / "best.ckpt")
    assert info["checkpoint"] == "best.ckpt"
    assert info["checkpoint_epoch"] == 1
    assert info["best_val_score"] == pytest.approx(0.5)
    assert torch.load(tmp_path / "last.ckpt", weights_only=False)["epoch"] == 2
    # predict.py loads the same checkpoint that was tested
    assert _resolve_run_paths(str(tmp_path))[1] == str(tmp_path / "best.ckpt")


def test_without_best_checkpoint_falls_back_to_last(tmp_path):
    ckpt_callback = _fit(tmp_path, best_checkpoint=False)
    path, info = select_test_checkpoint(ckpt_callback, {})
    assert info["checkpoint"] == "last.ckpt" and info["checkpoint_epoch"] == 2
    assert _resolve_run_paths(str(tmp_path))[1] == str(tmp_path / "last.ckpt")
    assert path == str(tmp_path / "last.ckpt")


def test_fast_dev_run_tests_in_memory_weights():
    assert select_test_checkpoint(None, {"fast_dev_run": True}) == (
        None,
        {"checkpoint": None},
    )


def test_make_run_dir_never_reuses_a_directory(tmp_path):
    from adapt_itc.utils.run import make_run_dir

    cfg = DotDict(
        paths=DotDict(output_root=str(tmp_path / "runs")),
        experiment=DotDict(name="s1_swin_lora_full"),
    )
    base = tmp_path / "runs" / "s1_swin_lora_full"
    assert make_run_dir(cfg) == str(base)  # creates output_root too
    assert make_run_dir(cfg) == f"{base}_v2"
    (tmp_path / "runs" / "s1_swin_lora_full_v3").mkdir()  # taken, even though empty
    assert make_run_dir(cfg) == f"{base}_v4"
    assert all(not os.listdir(p) for p in (tmp_path / "runs").iterdir())
