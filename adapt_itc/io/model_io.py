"""Model export: ``model.pt`` = the config plus the full state dict of the tested weights.

Reloading needs neither the pretrained backbone file nor any machine paths.
"""

import os

import torch
from torch import nn

from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.io.config import Config, config_from_dict, to_dict
from adapt_itc.io.rundir import RunDir
from adapt_itc.models.archs import ARCHS
from adapt_itc.training.strategies import apply_adaptation

FORMAT = 1


def save_model(run: RunDir, model: nn.Module, cfg: Config) -> str:
    """Write ``run.model_file`` atomically. Returns its path."""
    payload = {
        "format": FORMAT,
        "config": to_dict(cfg),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    tmp = f"{run.model_file}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, run.model_file)
    return run.model_file


def load_model(path: str, device: str = "cpu") -> tuple[nn.Module, Config]:
    """Rebuild a saved model. ``path`` is a ``model.pt`` file or a run directory holding one.

    Returns ``(model, cfg)``, the model in eval mode on ``device``; ``cfg.paths`` is None.
    """
    file = path if os.path.isfile(path) else RunDir.open(path).model_file
    payload = torch.load(file, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError(
            f"{file}: unsupported model file format {payload.get('format')!r} "
            f"(expected {FORMAT})"
        )
    cfg = config_from_dict(payload["config"])

    # The backbone weights are in the state dict, so the pretrained file isn't loaded.
    model, spec = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, weights_file=None)
    # Injects LoRA modules (so their keys exist) and freezes BN exactly as in training.
    apply_adaptation(
        model, cfg.adaptation, spec, pretrained_backbone=cfg.model.backbone.pretrained
    )
    model.load_state_dict(payload["state_dict"])  # strict
    return model.to(device).eval(), cfg
