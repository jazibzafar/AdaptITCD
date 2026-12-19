"""torchvision Mask R-CNN built on a registry backbone + FPN.

This is the single place a Mask R-CNN is constructed (training and prediction both call it).
Adaptation (freezing / LoRA) is applied afterwards by ``adapt_itc.training.strategies``.

Every field of ``MaskRCNNCfg`` is passed to torchvision explicitly, so no torchvision default
decides a setting silently (``tests/test_mask_rcnn_cfg.py`` checks each one arrives). Not
configurable, so torchvision's defaults: ImageNet ``image_mean``/``image_std``, ``bbox_reg_weights``.

The RPN's box-to-anchor IoU is replaced by ``box_ops.chunked_box_iou`` (same values, a fraction of
the memory on dense tiles); it is a plain attribute, so the state dict is unchanged.
"""

from torch import nn
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork

from adapt_itc.io.config import MaskRCNNCfg
from adapt_itc.models.backbones.registry import BackboneSpec, get_backbone_spec
from adapt_itc.models.backbones.weights import load_backbone_weights
from adapt_itc.models.integrations.torchvision.box_ops import chunked_box_iou

# Parameter-name prefix of the backbone body inside the built MaskRCNN.
BACKBONE_BODY_PREFIX = "backbone.body."


class BackboneWithFPN(nn.Module):
    """Backbone (dict of 4 maps keyed "0".."3") + FPN without the extra max-pool level,
    which matches the 4 levels of ``rpn.anchor_sizes``."""

    def __init__(self, body, out_channels: int):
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
    cfg: MaskRCNNCfg, num_classes: int, weights_file: str | None
) -> tuple[MaskRCNN, BackboneSpec]:
    """Build Mask R-CNN from the ``model`` section.

    ``weights_file``: the backbone checkpoint for ``cfg.backbone.weights``, or None to load nothing
    (random init, or when a trained model's weights are loaded afterwards). The backbone is built
    as pretrained or not according to the config either way, so a rebuilt model has the same
    module types as the trained one.
    """
    spec = get_backbone_spec(cfg.backbone.name)
    if weights_file is not None and cfg.backbone.weights is None:
        raise ValueError("weights_file given, but model.backbone.weights is null")

    body = spec.builder(cfg.backbone.pretrained)
    if weights_file is not None:
        # Draws no random numbers, so the FPN/heads below get the same init either way.
        load_backbone_weights(
            body.body, weights_file, spec.weight_sources[cfg.backbone.weights]
        )
    backbone = BackboneWithFPN(body=body, out_channels=cfg.neck.out_channels)

    rpn, roi = cfg.rpn, cfg.roi_heads
    anchor_generator = AnchorGenerator(
        sizes=tuple(tuple(level) for level in rpn.anchor_sizes),
        aspect_ratios=(tuple(rpn.aspect_ratios),) * len(rpn.anchor_sizes),
    )
    model = MaskRCNN(
        backbone=backbone,
        num_classes=num_classes,
        min_size=cfg.img_size,
        max_size=cfg.img_size,
        rpn_anchor_generator=anchor_generator,
        rpn_pre_nms_top_n_train=rpn.pre_nms_top_n_train,
        rpn_pre_nms_top_n_test=rpn.pre_nms_top_n_test,
        rpn_post_nms_top_n_train=rpn.post_nms_top_n_train,
        rpn_post_nms_top_n_test=rpn.post_nms_top_n_test,
        rpn_nms_thresh=rpn.nms_thresh,
        rpn_fg_iou_thresh=rpn.fg_iou_thresh,
        rpn_bg_iou_thresh=rpn.bg_iou_thresh,
        rpn_batch_size_per_image=rpn.batch_size_per_image,
        rpn_positive_fraction=rpn.positive_fraction,
        rpn_score_thresh=rpn.score_thresh,
        box_score_thresh=roi.score_thresh,
        box_nms_thresh=roi.nms_thresh,
        box_detections_per_img=roi.detections_per_img,
        box_fg_iou_thresh=roi.fg_iou_thresh,
        box_bg_iou_thresh=roi.bg_iou_thresh,
        box_batch_size_per_image=roi.batch_size_per_image,
        box_positive_fraction=roi.positive_fraction,
        # roi.mask_threshold is used by evaluation and prediction, not by the model
    )
    model.rpn.box_similarity = (
        chunked_box_iou  # training only: matching boxes to anchors
    )
    return model, spec
