"""Load a trained run and predict on single images.

``load_model_from_run`` accepts a run directory or a ``.ckpt`` inside one; the run directory must
contain the resolved ``config.yaml`` written by ``scripts/train.py``.
"""

import os

import torch
import torchvision.transforms.functional as F
from tifffile import imread
from torchvision.io import write_png
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.io.config import Config, config_from_dict
from adapt_itc.io.yaml import load_yaml
from adapt_itc.models.archs import ARCHS
from adapt_itc.training.strategies import apply_adaptation
from adapt_itc.utils.run import BEST_CKPT_NAME, CONFIG_FILENAME, LAST_CKPT_NAME


def _resolve_run_paths(path: str) -> tuple[str, str]:
    """A ``.ckpt`` is used as given; a run dir uses ``best.ckpt`` (what was tested) or else ``last.ckpt``."""
    if path.endswith(".ckpt"):
        return os.path.dirname(os.path.abspath(path)), path
    best = os.path.join(path, f"{BEST_CKPT_NAME}.ckpt")
    if os.path.exists(best):
        return path, best
    return path, os.path.join(path, f"{LAST_CKPT_NAME}.ckpt")


def load_model_from_run(path: str, device: str) -> tuple[torch.nn.Module, Config]:
    """Rebuild the model of a run and load its weights. Returns ``(model, cfg)``; model is in eval mode.

    The config has no paths (they aren't saved with it): nothing machine-specific is needed."""
    run_dir, ckpt_path = _resolve_run_paths(path)
    cfg_path = os.path.join(run_dir, CONFIG_FILENAME)
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"{CONFIG_FILENAME} not found in {run_dir}")
    cfg = config_from_dict(load_yaml(cfg_path))

    # Backbone weights come from the trained checkpoint, so skip loading the pretrained backbone file.
    model, spec = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, weights_file=None)
    # Injects LoRA modules (so the keys exist) and freezes BN exactly as in training.
    apply_adaptation(
        model,
        cfg.adaptation,
        spec,
        pretrained_backbone=cfg.model.backbone.pretrained,
    )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = {
        k[len("model.") :]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        raise RuntimeError(
            f"{len(missing)} model keys missing from {ckpt_path}, e.g. {missing[:5]}"
        )
    if unexpected:
        print(
            f"Warning: {len(unexpected)} unexpected keys in {ckpt_path}, e.g. {unexpected[:5]}"
        )
    print(f"Loaded run from {ckpt_path}")
    return model.to(device).eval(), cfg


def read_image(image_path: str) -> torch.Tensor:
    """Read a GeoTIFF/TIFF (H, W, 3) uint8 into a float tensor [3, H, W] in [0, 1]."""
    return F.to_tensor(imread(image_path))


@torch.no_grad()
def predict_image(model, image: torch.Tensor, device=None) -> dict:
    device = device or next(model.parameters()).device
    model.eval()
    return model([image.to(device)])[0]


def save_inference_image(
    img_tensor, pred, save_path, score_threshold: float, mask_threshold: float
):
    """Draw boxes (red) and masks (blue) with score > score_threshold; always writes a PNG.

    ``mask_threshold`` binarizes the soft masks: pass the model's ``roi_heads.mask_threshold``."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    img_uint8 = (img_tensor.cpu().clamp(0, 1) * 255).byte()
    keep = pred["scores"].cpu() > score_threshold
    boxes = pred["boxes"].cpu()[keep]
    masks = (
        pred["masks"].cpu()[keep].squeeze(1) > mask_threshold
        if "masks" in pred
        else None
    )

    result_img = img_uint8
    if boxes.numel() > 0:
        result_img = draw_bounding_boxes(result_img, boxes, colors="red", width=3)
        if masks is not None and masks.any():
            result_img = draw_segmentation_masks(
                result_img, masks, alpha=0.5, colors="blue"
            )
    write_png(result_img, save_path)
    print(f"Saved inference image to: {save_path}")
