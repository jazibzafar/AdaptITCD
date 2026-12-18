"""Task-independent Lightning engine: loss summing, optimizer and schedule.

Task engines (``InstanceSegEngine``, later ``SemanticSegEngine`` ...) subclass this, add their own
validation/test steps and metrics, and declare the metric names they log in ``VAL_METRICS`` and
``TEST_METRICS`` (the config loader checks ``trainer.monitor.metric`` against ``VAL_METRICS``;
``train.py`` saves the ``TEST_METRICS`` to results.yaml). The engine never builds models or
datasets and never writes files.
"""

import lightning as L

from adapt_itc.io.config import AdaptationCfg, OptimCfg
from adapt_itc.models.backbones.registry import BackboneSpec
from adapt_itc.training.optimizers import build_optimizer, warmup_cosine


class BaseEngine(L.LightningModule):
    VAL_METRICS: tuple[str, ...] = ()
    TEST_METRICS: tuple[str, ...] = ()

    def __init__(
        self,
        model,
        spec: BackboneSpec,
        model_cfg,
        optim: OptimCfg,
        adaptation: AdaptationCfg,
    ):
        super().__init__()
        self.model = model
        self.spec = spec
        self.model_cfg = model_cfg  # for task-specific evaluation settings
        self.optim = optim
        self.adaptation = adaptation

    def forward(self, images, targets=None):
        return self.model(images, targets)

    def training_step(self, batch, batch_idx):
        images, targets = batch
        loss_dict = self.model(images, targets)
        loss = sum(loss_dict.values())
        self.log_dict(
            {k: v.detach() for k, v in loss_dict.items()},
            prog_bar=False,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "train/loss", loss.detach(), prog_bar=True, on_step=False, on_epoch=True
        )
        return loss

    def configure_optimizers(self):
        optimizer = build_optimizer(self.model, self.optim, self.adaptation, self.spec)
        scheduler = warmup_cosine(
            optimizer,
            total_steps=self.trainer.estimated_stepping_batches,
            warmup_frac=self.optim.warmup_frac,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
