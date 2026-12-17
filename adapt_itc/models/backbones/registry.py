"""Backbone registry: the facts about each concrete backbone variant.

Adding a backbone = one ``BackboneSpec`` entry here, plus its default LoRA targets in
``adapt_itc.io.config.LORA_TARGETS`` (the config holds every default; a test checks the keys match).

``layer_id_fn`` receives a parameter name *relative to the backbone wrapper* (the part after
``backbone.body.`` in the Mask R-CNN parameter name, e.g. ``body.layer1.0.conv1.weight``) and returns
its LLRD layer id in ``[0, num_body_layers - 1]``, or ``None`` for "not a body layer" (it then gets
the top id, i.e. full base LR; the top id depends on ``adaptation.llrd_num_layers``).

Maps match name *prefixes* (with a trailing ``.``), never substrings: a substring map once sent every
ResNet bottleneck's ``conv1``/``bn1`` to the stem's id (see docs/fixes_and_known_issues.md).
``tests/test_strategies.py::test_llrd_layer_ids`` pins every map.

``weight_sources`` name the checkpoint files a backbone can start from (the files themselves are
machine-specific: ``paths.backbone_weights``). Allow-lists were filled in from the real files.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from torch import nn

from adapt_itc.models.backbones.custom import (
    ConvNeXtBackbone,
    ResNet50Backbone,
    TorchvisionSwinV2Backbone,
)
from adapt_itc.models.backbones.weights import WeightSource

NUM_BODY_LAYERS = 5  # stem + 4 stages, for every backbone below


def _prefix_layer_id(mapping: dict[str, int]) -> Callable[[str], int | None]:
    """Layer id of the first ``prefix`` in ``mapping`` such that ``name`` starts with ``prefix + "."``."""
    prefixes = [(prefix + ".", val) for prefix, val in mapping.items()]

    def layer_id_fn(name: str) -> int | None:
        return next((val for p, val in prefixes if name.startswith(p)), None)

    return layer_id_fn


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    # builder(pretrained) -> wrapper with .body and .out_channels. ``pretrained`` says whether
    # weights will be loaded into .body afterwards (it skips an init that would be overwritten).
    builder: Callable[[bool], nn.Module]
    layer_id_fn: Callable[[str], int | None]
    num_body_layers: int
    weight_sources: Mapping[str, WeightSource]


BACKBONES: dict[str, BackboneSpec] = {
    "resnet50": BackboneSpec(
        name="resnet50",
        builder=lambda pretrained: ResNet50Backbone(),
        layer_id_fn=_prefix_layer_id(
            {
                "body.conv1": 0,  # stem
                "body.bn1": 0,
                "body.layer1": 1,
                "body.layer2": 2,
                "body.layer3": 3,
                "body.layer4": 4,
            }
        ),
        num_body_layers=NUM_BODY_LAYERS,
        weight_sources=MappingProxyType(
            {
                # DeepForest (RetinaNet): the body under "backbone.body."; its FPN/heads are ignored.
                # It has no BatchNorm counters; an ImageNet-style file would add the classifier fc.
                "deepforest": WeightSource(
                    prefix="backbone.body.",
                    allow_missing=("*num_batches_tracked",),
                    allow_unexpected=("fc.*",),
                ),
            }
        ),
    ),
    "convnext_small": BackboneSpec(
        name="convnext_small",
        builder=lambda pretrained: ConvNeXtBackbone(
            backbone_type="small", init_weights=not pretrained
        ),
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
            }
        ),
        num_body_layers=NUM_BODY_LAYERS,
        weight_sources=MappingProxyType(
            {
                "dinov3_lvd1689m": WeightSource()
            }  # DINOv3 LVD-1689M; exactly the body's keys
        ),
    ),
    "swin_v2_b": BackboneSpec(
        name="swin_v2_b",
        builder=lambda pretrained: TorchvisionSwinV2Backbone(),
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
            }
        ),
        num_body_layers=NUM_BODY_LAYERS,
        weight_sources=MappingProxyType(
            {
                # SatlasNet aerial: the backbone under "backbone.backbone."; Satlas heads ignored.
                # Its classifier norm/head are dropped from our body (replaced by Identity).
                "satlas_aerial": WeightSource(
                    prefix="backbone.backbone.",
                    allow_unexpected=("norm.*", "head.*"),
                ),
            }
        ),
    ),
}


def get_backbone_spec(name: str) -> BackboneSpec:
    if name not in BACKBONES:
        raise KeyError(f"unknown backbone {name!r}; available: {list(BACKBONES)}")
    return BACKBONES[name]
