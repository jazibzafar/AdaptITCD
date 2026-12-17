"""Strict backbone weight loading (adapt_itc/models/backbones/weights.py)."""

import pytest
import torch
from conftest import make_cfg

from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.models.archs import ARCHS
from adapt_itc.models.backbones.weights import WeightSource, load_backbone_weights


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.bn = torch.nn.BatchNorm2d(4)


def save(tmp_path, state, name="w.pth"):
    path = tmp_path / name
    torch.save(state, path)
    return str(path)


def body_state(prefix="", **extra):
    torch.manual_seed(0)
    state = {
        prefix + k: torch.randn_like(v.float()).to(v.dtype)
        for k, v in Body().state_dict().items()
    }
    state.update(extra)
    return state


def test_loads_under_prefix_and_ignores_the_rest(tmp_path):
    state = body_state("backbone.body.", **{"head.weight": torch.zeros(1)})
    body = Body()
    summary = load_backbone_weights(
        body, save(tmp_path, state), WeightSource("backbone.body.")
    )
    assert torch.equal(body.conv.weight, state["backbone.body.conv.weight"])
    assert summary["ignored_outside_prefix"] == 1
    assert summary["loaded"] == len(Body().state_dict())


def test_missing_keys_are_errors_unless_allowed(tmp_path):
    state = body_state()
    del state["bn.num_batches_tracked"], state["conv.bias"]
    path = save(tmp_path, state)
    with pytest.raises(ValueError, match="2 missing keys"):
        load_backbone_weights(Body(), path, WeightSource())
    with pytest.raises(ValueError, match="1 missing keys"):
        load_backbone_weights(
            Body(), path, WeightSource(allow_missing=("*num_batches_tracked",))
        )
    load_backbone_weights(
        Body(), path, WeightSource(allow_missing=("*num_batches_tracked", "conv.bias"))
    )


def test_unexpected_keys_are_errors_unless_allowed(tmp_path):
    path = save(tmp_path, body_state(**{"fc.weight": torch.zeros(2)}))
    with pytest.raises(ValueError, match="1 unexpected keys"):
        load_backbone_weights(Body(), path, WeightSource())
    load_backbone_weights(Body(), path, WeightSource(allow_unexpected=("fc.*",)))


def test_wrong_prefix_loads_nothing_and_fails(tmp_path):
    path = save(tmp_path, body_state("backbone.backbone."))
    with pytest.raises(ValueError, match="no keys under prefix"):
        load_backbone_weights(Body(), path, WeightSource("backbone.body."))


def test_shape_mismatch_fails(tmp_path):
    state = body_state()
    state["conv.weight"] = torch.zeros(1, 1, 1, 1)
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_backbone_weights(Body(), save(tmp_path, state), WeightSource())


def test_builder_loads_the_configured_source(tmp_path):
    """End to end: config weight source -> paths file -> strict load into the Mask R-CNN body."""
    from torchvision.models import resnet50

    torch.manual_seed(0)
    raw = resnet50(weights=None).state_dict()
    path = save(tmp_path, {"backbone.body." + k: v for k, v in raw.items()}, "r50.pt")
    cfg = make_cfg("resnet50", "full", weights_file=path)
    model, _ = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, cfg.weights_file)
    assert torch.equal(
        model.state_dict()["backbone.body.body.layer1.0.conv1.weight"],
        raw["layer1.0.conv1.weight"],
    )


def test_weights_file_without_a_source_is_refused():
    cfg = make_cfg("resnet50", "full")
    with pytest.raises(ValueError, match="weights is null"):
        ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, "/some/file.pt")
