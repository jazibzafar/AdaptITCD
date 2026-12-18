"""Freezing / LLRD / LoRA on the built Mask R-CNN (no training)."""

import pytest
import torch
from conftest import ARCHS, make_cfg

from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.io.config import LORA_TARGETS
from adapt_itc.models.archs import ARCHS as ARCH_BUILDERS
from adapt_itc.training.optimizers import build_param_groups
from adapt_itc.training.strategies import apply_adaptation
from adapt_itc.training.strategies.lora import scoped_target_regex
from adapt_itc.utils.misc import count_parameters

BODY = "backbone.body."


def build(arch, method, pretrained=False):
    """``pretrained`` only toggles the BN rule; no weights are loaded."""
    cfg = make_cfg(arch, method)
    model, spec = ARCH_BUILDERS[cfg.model.arch](cfg.model, NUM_CLASSES, None)
    summary = apply_adaptation(
        model, cfg.adaptation, spec, pretrained_backbone=pretrained
    )
    return model, spec, cfg, summary


def archs():
    return [
        pytest.param(a, marks=pytest.mark.slow) if a != "resnet50" else a for a in ARCHS
    ]


@pytest.mark.parametrize("arch", archs())
def test_full_everything_trainable(arch):
    _model, _, _, summary = build(arch, "full")
    assert summary["parameters"]["frozen"] == 0


@pytest.mark.parametrize("arch", archs())
def test_frozen_body_only(arch):
    model, _, _, summary = build(arch, "frozen")
    for name, p in model.named_parameters():
        assert p.requires_grad == (not name.startswith(BODY)), name
    assert summary["body_parameters"]["trainable"] == 0


@pytest.mark.parametrize("arch", archs())
def test_lora_scope_and_trainability(arch):
    model, _, _, summary = build(arch, "lora")
    adapted = summary["lora"]["adapted_modules"]
    assert adapted and all(m.startswith(BODY) for m in adapted)
    assert all(any(m.endswith("." + t) for t in LORA_TARGETS[arch]) for m in adapted)
    for name, p in model.named_parameters():
        if name.startswith(BODY):
            assert p.requires_grad == ("lora_" in name), name
        else:
            assert p.requires_grad, name  # FPN, RPN and ROI heads stay trainable
            assert "lora_" not in name


def test_lora_regex_excludes_heads():
    rx = scoped_target_regex(["conv1", "proj"], "backbone.body")
    import re

    assert re.fullmatch(rx, "backbone.body.body.conv1")
    assert re.fullmatch(rx, "backbone.body.body.layer1.0.conv1")
    assert not re.fullmatch(rx, "backbone.fpn.inner_blocks.0.conv1")
    assert not re.fullmatch(rx, "roi_heads.mask_head.proj")
    assert not re.fullmatch(rx, "backbone.body.body.layer1.0.conv10")


def test_lora_adapter_state_roundtrip():
    model, _, _, _ = build("resnet50", "lora")
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p)  # make adapters non-trivial
    sd = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
    assert sd
    model2, _, _, _ = build("resnet50", "lora")
    _missing, unexpected = model2.load_state_dict(sd, strict=False)
    assert not unexpected
    for k, v in sd.items():
        assert torch.equal(model2.state_dict()[k], v)


@pytest.mark.parametrize("arch", archs())
def test_llrd_groups(arch):
    model, spec, cfg, _ = build(arch, "full")
    groups, table = build_param_groups(model, cfg.optim, cfg.adaptation, spec)
    assert {id(p) for g in groups for p in g["params"]} == {
        id(p) for p in model.parameters()
    }
    base = cfg.optim.lr
    for name, (lr, _wd) in table.items():
        if not name.startswith(BODY):
            assert lr == pytest.approx(base), name
        assert lr <= base * (1 + 1e-12)
    # deepest stage of the body is never decayed more than the stem
    stem_lrs = [lr for n, (lr, _) in table.items() if n.startswith(BODY)]
    assert min(stem_lrs) == pytest.approx(
        base * cfg.adaptation.layer_decay ** (cfg.adaptation.llrd_num_layers - 1)
    )


def _expected_layer_id(arch, name):
    """Independent statement of the intended LLRD map (name relative to the body wrapper)."""
    parts = name.split(".")  # e.g. ["body", "layer1", "0", "conv1", "weight"]
    if arch == "resnet50":
        if parts[1] in ("conv1", "bn1"):
            return 0
        return int(parts[1][len("layer") :])
    if arch == "convnext_small":
        if parts[1] == "downsample_layers":
            k = int(parts[2])
            return 0 if k == 0 else k + 1  # with the stage it feeds
        if parts[1] == "stages":
            return int(parts[2]) + 1
        if parts[1] in ("norm", "norms"):
            return 4  # final norm == norms.3, on the stage-3 output
    if arch == "swin_v2_b" and parts[1] == "features":
        return (int(parts[2]) + 1) // 2  # 0->0, 1,2->1, 3,4->2, 5,6->3, 7->4
    return None  # unmapped: should not exist


@pytest.mark.parametrize("arch", archs())
def test_llrd_layer_ids(arch):
    """Every body parameter gets the intended LLRD layer (guards the substring-match bug)."""
    from adapt_itc.models.backbones.registry import get_backbone_spec

    spec = get_backbone_spec(arch)
    body = spec.builder(False)
    for name, _ in body.named_parameters():
        assert spec.layer_id_fn(name) == _expected_layer_id(arch, name), name
        assert spec.layer_id_fn(name) < spec.num_body_layers, name
    assert all(
        _expected_layer_id(arch, n) is not None for n, _ in body.named_parameters()
    )


@pytest.mark.parametrize("method", ["frozen", "lora"])
def test_simple_groups_only_trainable(method):
    model, spec, cfg, _ = build("resnet50", method)
    groups, table = build_param_groups(model, cfg.optim, cfg.adaptation, spec)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert set(table) == trainable
    assert {g["weight_decay"] for g in groups} == {cfg.optim.weight_decay, 0.0}


def test_count_parameters():
    lin = torch.nn.Linear(10, 10)
    lin.bias.requires_grad = False
    c = count_parameters(lin)
    assert c == {
        "total": 110,
        "trainable": 100,
        "frozen": 10,
        "pct_trainable": pytest.approx(90.9091, abs=1e-3),
    }


@pytest.mark.parametrize(
    ("method", "pretrained"),
    [
        ("frozen", False),
        ("lora", False),
        ("frozen", True),
        ("lora", True),
        ("full", True),
    ],
)
def test_resnet_batchnorm_frozen(method, pretrained):
    """Running stats must not move in train mode: frozen/lora always, full when pretrained."""
    from torchvision.ops.misc import FrozenBatchNorm2d

    model, _, _, summary = build("resnet50", method, pretrained)
    body = model.get_submodule("backbone.body")
    assert summary["frozen_batchnorm"] == 53
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in body.modules())
    assert sum(isinstance(m, FrozenBatchNorm2d) for m in body.modules()) == 53

    before = {k: v.clone() for k, v in body.state_dict().items() if "running_" in k}
    body.train()
    with torch.no_grad():
        body(torch.randn(2, 3, 64, 64) * 5 + 3)
    after = body.state_dict()
    for k, v in before.items():
        assert torch.equal(after[k], v), k


def test_full_from_scratch_keeps_trainable_batchnorm():
    model, _, _, summary = build("resnet50", "full", pretrained=False)
    assert summary["frozen_batchnorm"] == 0
    assert any(
        isinstance(m, torch.nn.BatchNorm2d)
        for m in model.get_submodule("backbone.body").modules()
    )


def test_freeze_batchnorm_preserves_outputs():
    """Eval-mode outputs are unchanged after converting BatchNorm to FrozenBatchNorm2d."""
    from adapt_itc.training.strategies.freezing import freeze_batchnorm

    torch.manual_seed(0)
    model, _, _, _ = build("resnet50", "full")  # plain BN
    body = model.get_submodule("backbone.body")
    for m in body.modules():
        if isinstance(m, torch.nn.BatchNorm2d):  # non-trivial stats
            m.running_mean.uniform_(-1, 1)
            m.running_var.uniform_(0.5, 2)
    x = torch.randn(1, 3, 64, 64)
    body.eval()
    with torch.no_grad():
        ref = body(x)

    freeze_batchnorm(body)
    with torch.no_grad():
        out = body(x)
    for k in ref:
        # FrozenBatchNorm2d folds the BN affine into one scale/shift, so float32 rounding differs:
        # ~1e-6 of the output scale (features reach ~100 here), hence a scale-relative atol.
        scale = ref[k].abs().max().item()
        torch.testing.assert_close(out[k], ref[k], rtol=1e-4, atol=1e-5 * scale)


@pytest.mark.parametrize("num_layers", [6, 8])
def test_llrd_num_layers_scales_the_whole_body(num_layers):
    """Deeper LLRD adds no steps inside the body: it lowers every body LR by a constant factor."""
    model, spec, _, _ = build("resnet50", "full")
    cfg = make_cfg("resnet50", "full", adaptation={"llrd_num_layers": num_layers})
    _, table = build_param_groups(model, cfg.optim, cfg.adaptation, spec)
    lr, decay = cfg.optim.lr, cfg.adaptation.layer_decay
    stem = table["backbone.body.body.conv1.weight"][0]
    stage4 = table["backbone.body.body.layer4.0.conv1.weight"][0]
    head = table["roi_heads.box_predictor.cls_score.weight"][0]
    assert head == pytest.approx(lr)
    assert stage4 == pytest.approx(lr * decay ** (num_layers - 1 - 4))
    assert stem == pytest.approx(lr * decay ** (num_layers - 1))
