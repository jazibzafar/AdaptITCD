"""Step-based training with gradient accumulation: the last step is always validated.

train.py counts the run in optimizer steps (``max_steps``) and validates about every
``val_every_n_steps`` of them. Lightning counts ``val_check_interval`` in micro-batches and steps
on a partial accumulation at the end of an epoch, so the scheduled validations drift and may miss
``max_steps``. ``ValidateAtMaxSteps`` adds that last validation (tiny model, CPU).
"""

import lightning as L
import torch
from torch.utils.data import DataLoader, TensorDataset

from adapt_itc.callbacks import ValidateAtMaxSteps


class StepRecorder(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)
        self.val_steps = []

    def training_step(self, batch, batch_idx):
        return self.layer(batch[0]).sum()

    def validation_step(self, batch, batch_idx):
        pass

    def on_validation_epoch_end(self):
        self.val_steps.append(self.trainer.global_step)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _fit(n_samples, accumulate, max_steps, num_val_checks, callbacks):
    data = TensorDataset(torch.randn(n_samples, 2))
    module = StepRecorder()
    trainer = L.Trainer(
        max_steps=max_steps,
        max_epochs=-1,
        accumulate_grad_batches=accumulate,
        check_val_every_n_epoch=None,
        val_check_interval=max_steps // num_val_checks * accumulate,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
    )
    trainer.fit(
        module,
        DataLoader(data, batch_size=1, shuffle=True),
        DataLoader(data, batch_size=n_samples),
    )
    assert trainer.global_step == max_steps
    return module.val_steps


def test_without_the_callback_the_last_step_is_not_validated():
    # 7 micro-batches per epoch, accumulation 2: every epoch ends with a 1-micro-batch step,
    # so the micro-batch-counted schedule falls behind and misses step 8.
    assert _fit(7, 2, max_steps=8, num_val_checks=4, callbacks=[]) == [2, 4, 6]


def test_callback_validates_the_last_step():
    steps = _fit(7, 2, max_steps=8, num_val_checks=4, callbacks=[ValidateAtMaxSteps()])
    assert steps == [2, 4, 6, 8]


def test_callback_does_not_repeat_a_scheduled_last_validation():
    # No drift (accumulation 1): the schedule already lands on step 8; validate it once.
    steps = _fit(7, 1, max_steps=8, num_val_checks=4, callbacks=[ValidateAtMaxSteps()])
    assert steps == [2, 4, 6, 8]
