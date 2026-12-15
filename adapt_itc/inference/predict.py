"""Load a trained run and predict on single images.

``load_model_from_run`` accepts a run directory or a ``.ckpt`` inside one; the run directory must
contain the resolved ``config.yaml`` written by ``scripts/train.py``.
"""

import os

import torch
import torchvision.transforms.functional as F
import yaml
from tifffile import imread
from torchvision.io import write_png
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

from adapt_itc.config import deep_merge, to_dotdict
from adapt_itc.models.integrations.torchvision.mask_rcnn import build_mask_rcnn
from adapt_itc.training.strategies import apply_adaptation, is_pretrained_backbone
from adapt_itc.utils.run import BEST_CKPT_NAME, CONFIG_FILENAME, LAST_CKPT_NAME


def _resolve_run_paths(path: str) -> tuple[str, str]:
    """A ``.ckpt`` is used as given; a run dir uses ``best.ckpt`` (what was tested) or else ``last.ckpt``."""
    if path.endswith(".ckpt"):
        return os.path.dirname(os.path.abspath(path)), path
    best = os.path.join(path, f"{BEST_CKPT_NAME}.ckpt")
    if os.path.exists(best):
        return path, best
    return path, os.path.join(path, f"{LAST_CKPT_NAME}.ckpt")


def load_model_from_run(
    path: str, model_overrides: dict | None = None, device: str = "cpu"
):
    """Rebuild the model of a run and load its weights. Returns ``(model, cfg)``; model is in eval mode."""
    run_dir, ckpt_path = _resolve_run_paths(path)
    cfg_path = os.path.join(run_dir, CONFIG_FILENAME)
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"{CONFIG_FILENAME} not found in {run_dir}")
    with open(cfg_path) as f:
        cfg = to_dotdict(yaml.safe_load(f))
    if model_overrides:
        cfg.model = to_dotdict(deep_merge(cfg.model, model_overrides))

    # Backbone weights come from the trained checkpoint, so skip loading the pretrained backbone file.
    model, spec = build_mask_rcnn(cfg.model, checkpoint_path=None)
    # Injects LoRA modules (so the keys exist) and freezes BN exactly as in training.
    apply_adaptation(
        model,
        cfg.adaptation,
        spec,
        pretrained_backbone=is_pretrained_backbone(cfg.model),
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


def save_inference_image(img_tensor, pred, save_path, threshold=0.5):
    """Draw boxes (red) and masks (blue) with score > threshold; always writes a PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    img_uint8 = (img_tensor.cpu().clamp(0, 1) * 255).byte()
    keep = pred["scores"].cpu() > threshold
    boxes = pred["boxes"].cpu()[keep]
    masks = pred["masks"].cpu()[keep].squeeze(1) > 0.5 if "masks" in pred else None

    result_img = img_uint8
    if boxes.numel() > 0:
        result_img = draw_bounding_boxes(result_img, boxes, colors="red", width=3)
        if masks is not None and masks.any():
            result_img = draw_segmentation_masks(
                result_img, masks, alpha=0.5, colors="blue"
            )
    write_png(result_img, save_path)
    print(f"Saved inference image to: {save_path}")
