"""Backbone feature extractors used with torchvision Mask R-CNN.

Contract: ``forward(x)`` returns a dict of 4 feature maps keyed ``"0".."3"`` (strides 4, 8, 16, 32)
and the module exposes ``out_channels`` (list of 4 ints).

These are plain feature extractors: freezing and LoRA are applied afterwards by
``adapt_itc.training.strategies`` on the assembled model. Keep the module layout (``self.body``
etc.) stable: trained checkpoints depend on these state-dict keys.
"""

import torch
from torch import nn
from torchvision.models import resnet50, swin_v2_b
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.models.swin_transformer import (
    ShiftedWindowAttentionV2,
    shifted_window_attention,
)

from adapt_itc.models.backbones.dinov3_convnext import ConvNeXt
from adapt_itc.utils.ckpt_tools import model_replace_prefix


def _report_load(name, checkpoint_path, missing, unexpected):
    print(f"{name} weights loaded from {checkpoint_path}")
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)


class ResNet50Backbone(nn.Module):
    def __init__(self, checkpoint_path=None):
        super().__init__()
        base_model = resnet50(weights=None)
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            state_dict = model_replace_prefix(state_dict, "", "backbone.body.")
            missing, unexpected = base_model.load_state_dict(state_dict, strict=False)
            _report_load("ResNet50", checkpoint_path, missing, unexpected)

        # ResNet stages: layer1=1/4, layer2=1/8, layer3=1/16, layer4=1/32
        return_nodes = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        self.body = create_feature_extractor(base_model, return_nodes=return_nodes)
        self.out_channels = [256, 512, 1024, 2048]

    def forward(self, x):
        return self.body(x)


def effective_linear_params(
    layer: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(weight, bias)`` of a Linear, plus the delta of any active, unmerged PEFT LoRA adapter.

    For layers whose owner passes ``.weight`` to a functional instead of calling the module: PEFT's
    LoRA only acts in the wrapper's ``forward``, so it would otherwise be silently bypassed. LoRA
    dropout can't be applied in this weight form (it acts on the adapter's input).
    """
    weight = layer.weight  # PEFT layers proxy .weight/.bias to the base layer
    if hasattr(layer, "get_delta_weight") and not (
        layer.disable_adapters or layer.merged
    ):
        for name in layer.active_adapters:
            if name not in layer.lora_A:
                continue
            if layer.use_dora.get(name):
                raise NotImplementedError("DoRA is not supported here")
            weight = weight + layer.get_delta_weight(name)
    return weight, layer.bias


class LoRAAwareShiftedWindowAttentionV2(ShiftedWindowAttentionV2):
    """torchvision's ``ShiftedWindowAttentionV2.forward`` with ``qkv``/``proj`` weights taken from
    ``effective_linear_params``, so LoRA on them trains. Without adapters the computation is
    identical. Same parameters and state-dict keys as the parent: only ``__class__`` is swapped."""

    def forward(self, x: torch.Tensor):
        qkv_weight, qkv_bias = effective_linear_params(self.qkv)
        proj_weight, proj_bias = effective_linear_params(self.proj)
        return shifted_window_attention(
            x,
            qkv_weight,
            proj_weight,
            self.get_relative_position_bias(),
            self.window_size,
            self.num_heads,
            shift_size=self.shift_size,
            attention_dropout=self.attention_dropout,
            dropout=self.dropout,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            logit_scale=self.logit_scale,
            training=self.training,
        )


class TorchvisionSwinV2Backbone(nn.Module):
    def __init__(self, checkpoint_path=None):
        super().__init__()
        base_model = swin_v2_b(weights=None)
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            state_dict = model_replace_prefix(state_dict, "", "backbone.backbone.")
            missing, unexpected = base_model.load_state_dict(state_dict, strict=False)
            _report_load("SwinV2-B", checkpoint_path, missing, unexpected)

        # Detection uses only ``features``: drop the classifier's final norm and head so no
        # parameter goes unused (inflated counts; DDP would need find_unused_parameters).
        base_model.norm = nn.Identity()
        base_model.head = nn.Identity()
        # torchvision's attention feeds qkv/proj weights to a functional, bypassing LoRA wrappers.
        for module in base_model.modules():
            if type(module) is ShiftedWindowAttentionV2:
                module.__class__ = LoRAAwareShiftedWindowAttentionV2
        self.body = base_model
        # Alias of self.body.features (registered twice, as in the old wrapper).
        self.features = self.body.features
        self.out_channels = [128, 256, 512, 1024]

    def forward(self, x):
        x = self.features[0](x)
        x = self.features[1](x)
        out0 = x
        x = self.features[2](x)
        x = self.features[3](x)
        out1 = x
        x = self.features[4](x)
        x = self.features[5](x)
        out2 = x
        x = self.features[6](x)
        x = self.features[7](x)
        out3 = x
        return {
            "0": out0.permute(0, 3, 1, 2),
            "1": out1.permute(0, 3, 1, 2),
            "2": out2.permute(0, 3, 1, 2),
            "3": out3.permute(0, 3, 1, 2),
        }


CONVNEXT_SIZES = {
    "tiny": {"depths": [3, 3, 9, 3], "dims": [96, 192, 384, 768]},
    "small": {"depths": [3, 3, 27, 3], "dims": [96, 192, 384, 768]},
    "base": {"depths": [3, 3, 27, 3], "dims": [128, 256, 512, 1024]},
    "large": {"depths": [3, 3, 27, 3], "dims": [192, 384, 768, 1536]},
}


class ConvNeXtBackbone(nn.Module):
    def __init__(self, checkpoint_path=None, backbone_type="small"):
        super().__init__()
        self.backbone_type = backbone_type
        self.body_params = CONVNEXT_SIZES[backbone_type]
        base_model = ConvNeXt(**self.body_params)
        self.depths = self.body_params["depths"]
        self.out_channels = self.body_params["dims"]
        self.feat_names = ["0", "1", "2", "3"]
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            missing, unexpected = base_model.load_state_dict(state_dict, strict=False)
            _report_load(
                f"ConvNeXt-{backbone_type}", checkpoint_path, missing, unexpected
            )
        else:
            # From scratch: ConvNeXt's own init (trunc_normal std=0.02 for conv/linear, layer-scale
            # gammas). Only here, because it draws from the RNG and would otherwise shift the
            # FPN/head init of seeded pretrained runs.
            base_model.init_weights()
        self.body = base_model

    def forward(self, x):
        output_tuple = self.body.get_intermediate_layers(x, n=4, reshape=True)
        return dict(zip(self.feat_names, output_tuple))
