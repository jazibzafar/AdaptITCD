import os
import yaml
import sys
from utils import model_replace_prefix
import torch
from adapt_itcd.modules import ConvNeXtBackbone, BackboneWithFPN, ResNet50Backbone, TorchvisionSwinV2Backbone
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.rpn import AnchorGenerator


class DotDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def load_pretrained_maskrcnn_model_re(model_path):
    """
    Load the pretrained mask rcnn checkpoints into a model used for prediction
    :param model_path: /path/to/model/directory/ OR /path/to/model/directory/checkpoint.ckpt
    :return: pretrained Mask RCNN model
    """
    # Ensuring there's not problems with the paths
    if not model_path.endswith(".ckpt"):
        ckpt_path = os.path.join(model_path, "last.ckpt")
        model_args_path = os.path.join(model_path, "args.yaml")
        model_root, model_name = os.path.split(model_path)
    else:
        ckpt_path = model_path
        _model_root, _ = os.path.split(model_path)
        model_args_path = os.path.join(_model_root, "args.yaml")
        model_root, model_name = os.path.split(_model_root)

    # get the arguments
    with open(model_args_path, 'r') as stream:
        model_args = yaml.safe_load(stream)
    model_args = DotDict(model_args)

    # initialize the backbone
    if model_args.arch_type == "resnet50":
        backbone = ResNet50Backbone(
            checkpoint_path=None,
            apply_lora=True if model_args.strategy == "lora" else False,
            lora_rank=model_args.lora_rank
        )
    elif model_args.arch_type == "convnext":
        backbone = ConvNeXtBackbone(
            backbone_type='small',
            checkpoint_path=None,
            apply_lora=True if model_args.strategy == "lora" else False,
            lora_rank=model_args.lora_rank
        )
    elif model_args.arch_type == "swin":
        backbone = TorchvisionSwinV2Backbone(
            checkpoint_path=None,
            apply_lora=True if model_args.strategy == "lora" else False,
            lora_rank=model_args.lora_rank
        )
    else:
        print(f"Incorrect backbone type. Check args.yaml in {model_path} for issues.")
        sys.exit(1)

    backbone_with_fpn = BackboneWithFPN(body=backbone)

    # create the maskrcnn model
    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 4,
    )
    model = MaskRCNN(
        backbone=backbone_with_fpn,
        num_classes=model_args.num_classes,
        rpn_anchor_generator=anchor_generator,
        min_size=model_args.img_size,
        max_size=model_args.img_size,
        box_detections_per_img=150,
        box_score_thresh=0.01,
    )

    # load state dict from the checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ckpt_state_dict_matched = model_replace_prefix(ckpt['state_dict'], "", "model.")
    msg = model.load_state_dict(ckpt_state_dict_matched, strict=False)
    print(msg)
    return model
