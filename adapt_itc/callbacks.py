import time

import torch
from lightning.pytorch.callbacks import Callback


class TrainingStatsCallback(Callback):
    """Collects training time, epochs/steps run and peak GPU memory in ``self.stats``.

    Writes nothing: ``train.py`` puts ``stats`` into results.yaml (``efficiency``). Peak memory is
    read after each training batch (so it covers training, not validation-only peaks); it is
    ``None`` when the model doesn't train on a CUDA device.
    """

    def __init__(self):
        self.stats: dict = {}
        self._start = 0.0
        self._peak_allocated = self._peak_reserved = 0
        self._cuda = False

    def on_fit_start(self, trainer, pl_module):
        self._start = time.perf_counter()
        self._peak_allocated = self._peak_reserved = 0
        self._cuda = pl_module.device.type == "cuda"
        if self._cuda:
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._cuda:
            self._peak_allocated = max(
                self._peak_allocated, torch.cuda.max_memory_allocated()
            )
            self._peak_reserved = max(
                self._peak_reserved, torch.cuda.max_memory_reserved()
            )

    def on_fit_end(self, trainer, pl_module):
        self.stats = {
            "train_time_sec": time.perf_counter() - self._start,
            "epochs_run": trainer.current_epoch,
            "steps_run": trainer.global_step,
            "peak_vram_mb": self._peak_allocated / 1024**2 if self._cuda else None,
            "peak_reserved_mb": self._peak_reserved / 1024**2 if self._cuda else None,
        }


class ValidateAtMaxSteps(Callback):
    """Makes the last training step a validation step, so the final weights are always scored.

    ``val_check_interval`` is counted in micro-batches, and Lightning also steps the optimizer on a
    partial accumulation at each epoch end, so with accumulation the scheduled validations drift
    off their optimizer steps and none may land on ``max_steps``. Setting ``should_stop`` here
    (before Lightning decides whether to validate after this batch) forces one validation on the
    batch that reaches ``max_steps``; if one was scheduled there anyway, it still runs only once.
    """

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.max_steps > 0 and trainer.global_step >= trainer.max_steps:
            trainer.should_stop = True
