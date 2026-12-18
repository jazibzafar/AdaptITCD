"""Single-image prediction helpers. Loading a trained model is ``adapt_itc.io.load_model``."""

import torch
import torchvision.transforms.functional as F
from tifffile import imread
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks


def read_image(image_path: str) -> torch.Tensor:
    """Read a GeoTIFF/TIFF (H, W, 3) uint8 into a float tensor [3, H, W] in [0, 1]."""
    return F.to_tensor(imread(image_path))


@torch.no_grad()
def predict_image(model, image: torch.Tensor, device=None) -> dict:
    device = device or next(model.parameters()).device
    model.eval()
    return model([image.to(device)])[0]


def draw_prediction(
    img_tensor: torch.Tensor, pred: dict, score_threshold: float, mask_threshold: float
) -> torch.Tensor:
    """uint8 [3, H, W] image with boxes (red) and masks (blue) of score > ``score_threshold``.

    ``mask_threshold`` binarizes the soft masks: pass the model's ``roi_heads.mask_threshold``."""
    img_uint8 = (img_tensor.cpu().clamp(0, 1) * 255).byte()
    keep = pred["scores"].cpu() > score_threshold
    boxes = pred["boxes"].cpu()[keep]
    if boxes.numel() == 0:
        return img_uint8
    result = draw_bounding_boxes(img_uint8, boxes, colors="red", width=3)
    if "masks" in pred:
        masks = pred["masks"].cpu()[keep].squeeze(1) > mask_threshold
        if masks.any():
            result = draw_segmentation_masks(result, masks, alpha=0.5, colors="blue")
    return result
