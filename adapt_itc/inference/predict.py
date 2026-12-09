"""Load a trained run and predict on single images.

``load_model_from_run`` accepts a run directory or a ``.ckpt`` inside one. New runs carry a
``config.yaml``; old SimplifiedMaskRCNN runs carry ``args.yaml`` and are handled by the legacy path
(config translation + state-dict key remapping for the old PEFT-wrapped backbones).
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
from adapt_itc.utils.misc import DotDict
from adapt_itc.utils.run import CONFIG_FILENAME

LEGACY_ARGS_FILENAME = "args.yaml"
# Old load_pretrained.py built the prediction model with this score threshold.
LEGACY_BOX_SCORE_THRESH = 0.01


def _resolve_run_paths(path: str) -> tuple[str, str]:
    if path.endswith(".ckpt"):
        return os.path.dirname(os.path.abspath(path)), path
    return path, os.path.join(path, "last.ckpt")


def legacy_args_to_config(args: dict) -> DotDict:
    """Translate an old ``args.yaml`` (SimplifiedMaskRCNN CLI args) into the new config layout."""
    return to_dotdict(
        {
            "task": "instance_seg",
            "experiment": {"seed_tag": args.get("seed"), "node": args.get("node")},
            "data": {
                "split": args.get("split"),
                "batch_size": args.get("batch_size"),
                "num_workers": args.get("num_workers"),
            },
            "model": {
                "num_classes": args["num_classes"],
                "img_size": args["img_size"],
                "box_detections_per_img": 150,
                "box_score_thresh": LEGACY_BOX_SCORE_THRESH,
                "anchor_sizes": [32, 64, 128, 256],
                "aspect_ratios": [0.5, 1.0, 2.0],
                "backbone": {
                    "name": args["arch_type"],
                    "pretrained": bool(args.get("use_pretrained")),
                    "checkpoint": None,
                    "kwargs": {},
                },
            },
            "adaptation": {
                "method": args["strategy"],
                "layer_decay": args.get("lr_decay"),
                "lora": {
                    "rank": args.get("lora_rank", 16),
                    "alpha": 32,
                    "dropout": 0.05,
                    "target_modules": None,
                },
            },
            "optim": {"lr": args.get("lr"), "weight_decay": args.get("weight_decay")},
        }
    )


def remap_legacy_state_dict(state_dict: dict) -> dict:
    """Old Lightning checkpoints hold ``backbone.*`` (a duplicate of the model's backbone) and ``model.*``;
    PEFT-wrapped bodies add a ``base_model.model.`` infix. Return keys for a bare MaskRCNN."""
    out = {}
    for k, v in state_dict.items():
        if not k.startswith("model."):
            continue
        out[k[len("model.") :].replace(".base_model.model.", ".")] = v
    return out


def load_model_from_run(
    path: str, model_overrides: dict | None = None, device: str = "cpu"
):
    """Rebuild the model of a run and load its weights. Returns ``(model, cfg)``; model is in eval mode."""
    run_dir, ckpt_path = _resolve_run_paths(path)
    cfg_path = os.path.join(run_dir, CONFIG_FILENAME)
    legacy = not os.path.exists(cfg_path)
    if legacy:
        args_path = os.path.join(run_dir, LEGACY_ARGS_FILENAME)
        if not os.path.exists(args_path):
            raise FileNotFoundError(
                f"Neither {CONFIG_FILENAME} nor {LEGACY_ARGS_FILENAME} found in {run_dir}"
            )
        with open(args_path) as f:
            cfg = legacy_args_to_config(yaml.safe_load(f))
    else:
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
    state_dict = ckpt["state_dict"]
    if legacy:
        state_dict = remap_legacy_state_dict(state_dict)
    else:
        state_dict = {
            k[len("model.") :]: v
            for k, v in state_dict.items()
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
    print(f"Loaded {'legacy ' if legacy else ''}run from {ckpt_path}")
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
