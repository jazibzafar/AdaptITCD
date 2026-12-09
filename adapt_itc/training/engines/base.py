"""Task-independent Lightning engine: loss summing, optimizer and schedule.

Task engines (``InstanceSegEngine``, later ``SemanticSegEngine`` ...) subclass this and add their own
validation/test steps and metrics. The engine never builds models, datasets or writes files.
"""

import lightning as L

from adapt_itc.config import to_plain
from adapt_itc.models.backbones.registry import BackboneSpec
from adapt_itc.training.optimizers import build_optimizer, warmup_cosine


class BaseEngine(L.LightningModule):
    def __init__(self, model, cfg, spec: BackboneSpec):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.spec = spec
        # Recorded in checkpoints and TensorBoard; plain dicts only (DotDict is not YAML-safe).
        self.save_hyperparameters(to_plain(cfg))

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
        optimizer = build_optimizer(self.model, self.cfg, self.spec)
        scheduler = warmup_cosine(
            optimizer,
            total_steps=self.trainer.estimated_stepping_batches,
            warmup_frac=float(self.cfg.optim.get("warmup_frac", 0.1)),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
