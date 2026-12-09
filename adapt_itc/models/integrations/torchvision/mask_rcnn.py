"""torchvision Mask R-CNN built on a registry backbone + FPN.

This is the single place a Mask R-CNN is constructed (training and prediction both call it).
Adaptation (freezing / LoRA) is applied afterwards by ``adapt_itc.training.strategies``.
"""

from torch import nn
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork

from adapt_itc.models.backbones.registry import BackboneSpec, get_backbone_spec

# Parameter-name prefix of the backbone body inside the built MaskRCNN.
BACKBONE_BODY_PREFIX = "backbone.body."


class BackboneWithFPN(nn.Module):
    """Backbone (dict of 4 maps keyed "0".."3") + 256-ch FPN without the extra max-pool level,
    which matches the 4 anchor sizes."""

    def __init__(self, body, out_channels=256):
        super().__init__()
        self.body = body
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=body.out_channels,
            out_channels=out_channels,
        )
        self.out_channels = out_channels

    def forward(self, x):
        x = self.body(x)
        x = self.fpn(x)
        return x


def build_mask_rcnn(
    model_cfg, checkpoint_path: str | None = "from_cfg"
) -> tuple[MaskRCNN, BackboneSpec]:
    """Build Mask R-CNN from the ``model`` section of the config.

    ``checkpoint_path`` defaults to ``model_cfg.backbone.checkpoint``; pass ``None`` to skip loading
    backbone weights (e.g. when a full trained checkpoint is loaded afterwards).
    """
    backbone_cfg = model_cfg["backbone"]
    spec = get_backbone_spec(backbone_cfg["name"])
    if checkpoint_path == "from_cfg":
        checkpoint_path = backbone_cfg.get("checkpoint")
    body = spec.builder(
        checkpoint_path=checkpoint_path, **(backbone_cfg.get("kwargs") or {})
    )
    backbone = BackboneWithFPN(body=body)

    anchor_sizes = tuple(
        (int(s),) for s in model_cfg.get("anchor_sizes", [32, 64, 128, 256])
    )
    aspect_ratios = (
        tuple(float(a) for a in model_cfg.get("aspect_ratios", [0.5, 1.0, 2.0])),
    ) * len(anchor_sizes)
    anchor_generator = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)

    model = MaskRCNN(
        backbone=backbone,
        num_classes=model_cfg["num_classes"],
        rpn_anchor_generator=anchor_generator,
        min_size=model_cfg["img_size"],
        max_size=model_cfg["img_size"],
        box_detections_per_img=model_cfg.get("box_detections_per_img", 150),
        box_score_thresh=model_cfg.get("box_score_thresh", 0.05),
    )
    return model, spec
