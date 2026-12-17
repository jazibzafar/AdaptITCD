"""ConvNeXt initialization (fix for the uninitialized custom LayerNorms).

Guarantees checked:
  1. from scratch: every parameter is initialized (no leftover memory), with ConvNeXt's own init;
  2. from scratch: the same seed gives the same weights;
  3. pretrained: init_weights() is skipped, so the RNG stream is the same as before the fix and seeded
     pretrained runs (FPN/head init included) reproduce exactly.

Uses ConvNeXt-tiny and a synthetic checkpoint in tmp_path, so no data or real weights are needed.
"""

import pytest
import torch

from adapt_itc.models.backbones.custom import CONVNEXT_SIZES, ConvNeXtBackbone
from adapt_itc.models.backbones.dinov3_convnext import ConvNeXt, LayerNorm
from adapt_itc.models.backbones.weights import WeightSource, load_backbone_weights

SIZE = "tiny"
SEED = 1234


def custom_layernorms(module):
    return [(n, m) for n, m in module.named_modules() if isinstance(m, LayerNorm)]


@pytest.fixture
def nan_filled_empty():
    """Make torch.empty return NaN, so any parameter nobody initialized shows up as NaN."""
    try:
        import torch.utils.deterministic as utils_det
    except ImportError:
        utils_det = None
    if utils_det is None or not hasattr(utils_det, "fill_uninitialized_memory"):
        pytest.skip(
            "needs torch >= 2.1 (torch.utils.deterministic.fill_uninitialized_memory)"
        )
    prev_alg = torch.are_deterministic_algorithms_enabled()
    prev_fill = utils_det.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    utils_det.fill_uninitialized_memory = True
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_alg)
        utils_det.fill_uninitialized_memory = prev_fill


def test_layernorm_defaults_to_identity_affine():
    for fmt in ("channels_last", "channels_first"):
        ln = LayerNorm(8, data_format=fmt)
        assert torch.equal(ln.weight, torch.ones(8))
        assert torch.equal(ln.bias, torch.zeros(8))


def test_from_scratch_has_no_uninitialized_tensors(nan_filled_empty):
    backbone = ConvNeXtBackbone(backbone_type=SIZE, init_weights=True)
    bad = [
        n
        for n, t in [*backbone.named_parameters(), *backbone.named_buffers()]
        if t.is_floating_point() and not torch.isfinite(t).all()
    ]
    assert not bad, f"non-finite (uninitialized) tensors: {bad[:5]}"


def test_from_scratch_uses_convnext_init():
    torch.manual_seed(SEED)
    backbone = ConvNeXtBackbone(backbone_type=SIZE, init_weights=True)

    norms = custom_layernorms(backbone)
    # stem + 3 downsample layers + one per block
    assert len(norms) == 4 + sum(CONVNEXT_SIZES[SIZE]["depths"])
    for name, m in norms:
        assert torch.equal(m.weight, torch.ones_like(m.weight)), name
        assert torch.equal(m.bias, torch.zeros_like(m.bias)), name

    for name, m in backbone.named_modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)) and m.bias is not None:
            # PyTorch's default init gives non-zero uniform biases; ConvNeXt's init zeros them.
            assert torch.equal(m.bias, torch.zeros_like(m.bias)), name

    # trunc_normal(std=0.02). Small fan_in (96) so PyTorch's default would be clearly different:
    # kaiming_uniform(a=sqrt(5)) -> std = 1/sqrt(3 * 96) ~= 0.059.
    w = backbone.body.stages[0][0].pwconv1.weight
    assert w.std().item() == pytest.approx(0.02, abs=0.002)

    for stage in backbone.body.stages:
        for block in stage:
            assert torch.allclose(
                block.gamma, torch.full_like(block.gamma, block.layer_scale_init_value)
            )


def test_from_scratch_features_are_finite():
    torch.manual_seed(SEED)
    backbone = ConvNeXtBackbone(backbone_type=SIZE, init_weights=True).eval()
    with torch.no_grad():
        feats = backbone(torch.rand(1, 3, 128, 128))
    assert list(feats) == ["0", "1", "2", "3"]
    for k, v in feats.items():
        assert torch.isfinite(v).all(), k


def test_from_scratch_is_seed_reproducible():
    def build():
        torch.manual_seed(SEED)
        return ConvNeXtBackbone(backbone_type=SIZE, init_weights=True).state_dict()

    a, b = build(), build()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture
def fake_checkpoint(tmp_path):
    # Randomize the parameters in place, not the state-dict entries: ConvNeXt registers its final
    # norm twice (`norm` and `norms.3` are the same module), so the state dict has two keys for one
    # tensor. Independent random values per key would make the checkpoint self-contradictory.
    torch.manual_seed(0)
    model = ConvNeXt(**CONVNEXT_SIZES[SIZE])
    with torch.no_grad():
        for p in model.parameters():  # de-duplicated, so aliased keys stay equal
            p.normal_()
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    path = tmp_path / "convnext_tiny.pth"
    torch.save(sd, path)
    return path, sd


def pretrained_convnext(path):
    """A pretrained build as the Mask R-CNN builder does it: no own init, then load the file."""
    backbone = ConvNeXtBackbone(backbone_type=SIZE, init_weights=False)
    load_backbone_weights(backbone.body, str(path), WeightSource())
    return backbone


def test_pretrained_loads_checkpoint_exactly(fake_checkpoint):
    path, sd = fake_checkpoint
    backbone = pretrained_convnext(path)
    loaded = backbone.body.state_dict()
    assert loaded.keys() == sd.keys()
    assert all(torch.equal(loaded[k], sd[k]) for k in sd)


def test_pretrained_skips_init_weights(fake_checkpoint, monkeypatch):
    path, _ = fake_checkpoint

    def fail(self):
        raise AssertionError("init_weights() must not run when a checkpoint is given")

    monkeypatch.setattr(ConvNeXt, "init_weights", fail)
    pretrained_convnext(path)


def test_pretrained_rng_stream_unchanged(fake_checkpoint):
    """After a pretrained build, the RNG must be where a bare ConvNeXt construction leaves it
    (the pre-fix behaviour), so the FPN/heads built next get the same init with the same seed."""
    path, _ = fake_checkpoint

    torch.manual_seed(SEED)
    ConvNeXt(**CONVNEXT_SIZES[SIZE])
    expected = torch.rand(16)

    torch.manual_seed(SEED)
    pretrained_convnext(path)
    actual = torch.rand(16)

    assert torch.equal(expected, actual)
