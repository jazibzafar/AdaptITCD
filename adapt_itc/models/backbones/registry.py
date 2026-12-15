"""Backbone registry: everything the rest of the code needs to know about a backbone family.

Adding a backbone = adding one ``BackboneSpec`` entry.

``layer_id_fn`` receives a parameter name *relative to the backbone body* (the part after
``backbone.body.`` in the Mask R-CNN parameter name, e.g. ``body.layer1.0.conv1.weight``) and returns
an LLRD layer id in ``[0, num_layers - 1]``; ``num_layers - 1`` means full base LR.

NOTE: the maps below intentionally keep two known bugs, so ``full`` results stay comparable with
existing runs (see docs/fixes_and_known_issues.md; fix only as a deliberate, logged change):
  * resnet50: ``"conv1"``/``"bn1"`` are substring matches, so every bottleneck's conv1/bn1 gets id 0;
  * convnext: ``downsample_layers.1-3`` and the final norm fall through to the top id (full LR).
"""

from collections.abc import Callable
from dataclasses import dataclass

from torch import nn

from adapt_itc.models.backbones.custom import (
    ConvNeXtBackbone,
    ResNet50Backbone,
    TorchvisionSwinV2Backbone,
)

NUM_LLRD_LAYERS = 6


def _substring_layer_id(mapping: dict[str, int], default: int) -> Callable[[str], int]:
    def layer_id_fn(name: str) -> int:
        return next((val for key, val in mapping.items() if key in name), default)

    return layer_id_fn


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    builder: Callable[
        ..., nn.Module
    ]  # builder(checkpoint_path=..., **kwargs) -> feature extractor
    layer_id_fn: Callable[[str], int]
    num_layers: int
    lora_targets: tuple[
        str, ...
    ]  # module-name suffixes PEFT should adapt inside the body


BACKBONES: dict[str, BackboneSpec] = {
    "resnet50": BackboneSpec(
        name="resnet50",
        builder=ResNet50Backbone,
        layer_id_fn=_substring_layer_id(
            {"conv1": 0, "bn1": 0, "layer1": 1, "layer2": 2, "layer3": 3, "layer4": 4},
            NUM_LLRD_LAYERS - 1,
        ),
        num_layers=NUM_LLRD_LAYERS,
        lora_targets=("conv1", "conv2", "conv3"),
    ),
    "convnext": BackboneSpec(
        name="convnext",
        builder=ConvNeXtBackbone,
        layer_id_fn=_substring_layer_id(
            {
                "downsample_layers.0": 0,
                "stages.0": 1,
                "stages.1": 2,
                "stages.2": 3,
                "stages.3": 4,
            },
            NUM_LLRD_LAYERS - 1,
        ),
        num_layers=NUM_LLRD_LAYERS,
        lora_targets=("pwconv1", "pwconv2"),
    ),
    "swin": BackboneSpec(
        name="swin",
        builder=TorchvisionSwinV2Backbone,
        layer_id_fn=_substring_layer_id(
            {
                "features.0": 0,
                "features.1": 1,
                "features.2": 1,
                "features.3": 2,
                "features.4": 2,
                "features.5": 3,
                "features.6": 3,
                "features.7": 4,
            },
            NUM_LLRD_LAYERS - 1,
        ),
        num_layers=NUM_LLRD_LAYERS,
        lora_targets=("qkv", "proj"),
    ),
}


def get_backbone_spec(name: str) -> BackboneSpec:
    if name not in BACKBONES:
        raise KeyError(f"Unknown backbone {name!r}; available: {list(BACKBONES)}")
    return BACKBONES[name]


def available_backbones() -> list[str]:
    return list(BACKBONES)
