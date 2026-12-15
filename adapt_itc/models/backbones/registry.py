"""Backbone registry: everything the rest of the code needs to know about a backbone family.

Adding a backbone = adding one ``BackboneSpec`` entry.

``layer_id_fn`` receives a parameter name *relative to the backbone body* (the part after
``backbone.body.`` in the Mask R-CNN parameter name, e.g. ``body.layer1.0.conv1.weight``) and returns
an LLRD layer id in ``[0, num_layers - 1]``; ``num_layers - 1`` means full base LR.

Maps match name *prefixes* (with a trailing ``.``), never substrings: a substring map once sent every
ResNet bottleneck's ``conv1``/``bn1`` to the stem's id (see docs/fixes_and_known_issues.md).
Unmatched names get the top id; ``tests/test_strategies.py::test_llrd_layer_ids`` pins every map.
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


def _prefix_layer_id(mapping: dict[str, int], default: int) -> Callable[[str], int]:
    """Layer id of the first ``prefix`` in ``mapping`` such that ``name`` starts with ``prefix + "."``."""
    prefixes = [(prefix + ".", val) for prefix, val in mapping.items()]

    def layer_id_fn(name: str) -> int:
        return next((val for p, val in prefixes if name.startswith(p)), default)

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
        layer_id_fn=_prefix_layer_id(
            {
                "body.conv1": 0,  # stem
                "body.bn1": 0,
                "body.layer1": 1,
                "body.layer2": 2,
                "body.layer3": 3,
                "body.layer4": 4,
            },
            NUM_LLRD_LAYERS - 1,
        ),
        num_layers=NUM_LLRD_LAYERS,
        lora_targets=("conv1", "conv2", "conv3"),
    ),
    "convnext": BackboneSpec(
        name="convnext",
        builder=ConvNeXtBackbone,
        # Each downsample layer goes with the stage it feeds (as in the ConvNeXt LLRD recipe). The
        # final ``norm`` (== ``norms.3``) normalizes the stage-3 output, so it goes with stage 3.
        layer_id_fn=_prefix_layer_id(
            {
                "body.downsample_layers.0": 0,  # stem
                "body.stages.0": 1,
                "body.downsample_layers.1": 2,
                "body.stages.1": 2,
                "body.downsample_layers.2": 3,
                "body.stages.2": 3,
                "body.downsample_layers.3": 4,
                "body.stages.3": 4,
                "body.norm": 4,
                "body.norms.3": 4,
            },
            NUM_LLRD_LAYERS - 1,
        ),
        num_layers=NUM_LLRD_LAYERS,
        lora_targets=("pwconv1", "pwconv2"),
    ),
    "swin": BackboneSpec(
        name="swin",
        builder=TorchvisionSwinV2Backbone,
        # features.{1,3,5,7} are stages; the patch merges features.{2,4,6} go with the preceding
        # stage, as in the original Swin layout (downsample at the end of each stage).
        layer_id_fn=_prefix_layer_id(
            {
                "body.features.0": 0,  # patch embedding
                "body.features.1": 1,
                "body.features.2": 1,
                "body.features.3": 2,
                "body.features.4": 2,
                "body.features.5": 3,
                "body.features.6": 3,
                "body.features.7": 4,
            },
            NUM_LLRD_LAYERS - 1,
        ),
        num_layers=NUM_LLRD_LAYERS,
        # Attention (via LoRAAwareShiftedWindowAttentionV2) and MLP linears; "mlp.0" can't match
        # "cpb_mlp.0" because targets are anchored on a "." (see lora.scoped_target_regex).
        lora_targets=("qkv", "proj", "mlp.0", "mlp.3"),
    ),
}


def get_backbone_spec(name: str) -> BackboneSpec:
    if name not in BACKBONES:
        raise KeyError(f"Unknown backbone {name!r}; available: {list(BACKBONES)}")
    return BACKBONES[name]


def available_backbones() -> list[str]:
    return list(BACKBONES)
