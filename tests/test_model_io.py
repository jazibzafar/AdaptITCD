"""model.pt export and reload (adapt_itc/io/model_io.py): the reloaded model is the saved one."""

import dataclasses

import pytest
import torch
from conftest import ARCHS, make_cfg, synthetic_batch

from adapt_itc.datasets.constants import NUM_CLASSES
from adapt_itc.io import RunDir, load_model, save_model
from adapt_itc.models.archs import ARCHS as ARCH_BUILDERS
from adapt_itc.training.strategies import apply_adaptation

CASES = [
    # (arch, method, pretrained): pretrained changes the module types (frozen BN for ResNet)
    *[
        pytest.param(a, "lora", False, marks=pytest.mark.slow)
        if a != "resnet50"
        else (a, "lora", False)
        for a in ARCHS
    ],
    ("resnet50", "full", True),
    ("resnet50", "full", False),
]


def _trained_model(cfg):
    """A built + adapted model whose every weight differs from a fresh build (as after training)."""
    model, spec = ARCH_BUILDERS[cfg.model.arch](cfg.model, NUM_CLASSES, None)
    apply_adaptation(
        model, cfg.adaptation, spec, pretrained_backbone=cfg.model.backbone.pretrained
    )
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():  # incl. LoRA B, which starts at zero
            p.add_(0.01 * torch.randn(p.shape, generator=g))
    return model.eval()


@pytest.mark.parametrize("arch,method,pretrained", CASES)
def test_reloaded_model_equals_the_saved_one(tmp_path, arch, method, pretrained):
    # The weights file is only named in the config: nothing is loaded from it.
    weights_file = "/nonexistent/backbone.pth" if pretrained else None
    cfg = make_cfg(arch, method, weights_file=weights_file, output_root=str(tmp_path))
    model = _trained_model(cfg)
    run = RunDir.create(cfg)
    save_model(run, model, cfg)

    for path in (run.path, run.model_file):
        loaded, loaded_cfg = load_model(path)
        assert loaded_cfg == dataclasses.replace(cfg, paths=None)
        assert not loaded.training
        expected = model.state_dict()
        got = loaded.state_dict()
        assert list(got) == list(expected)
        for k in expected:
            assert torch.equal(got[k], expected[k]), k

    images, _ = synthetic_batch(n_images=1)
    with torch.no_grad():
        out, out_loaded = model(images)[0], loaded(images)[0]
    for k in out:
        assert torch.equal(out[k], out_loaded[k]), k


def test_unknown_format_is_rejected(tmp_path):
    cfg = make_cfg("resnet50", "frozen", output_root=str(tmp_path))
    run = RunDir.create(cfg)
    torch.save({"format": 99, "config": {}, "state_dict": {}}, run.model_file)
    with pytest.raises(ValueError, match="format 99"):
        load_model(run.path)
