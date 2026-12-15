import os

import pytest
import yaml
from conftest import REPO_ROOT

from adapt_itc.config import (
    apply_override,
    deep_merge,
    load_config,
    save_config,
    to_dotdict,
)
from adapt_itc.utils.misc import DotDict

CONFIGS = [
    os.path.join(REPO_ROOT, "configs/paths/local.yaml"),
    os.path.join(REPO_ROOT, "configs/experiments/maskrcnn_oamtcd.yaml"),
]


def test_experiment_defaults():
    cfg = load_config(CONFIGS)
    assert cfg.experiment.name == "s1_resnet50_full_full"
    assert cfg.experiment.seed == 1234
    assert cfg.data.splits[cfg.data.split] == {"train": [0, 1, 2, 3], "val": [4]}
    assert cfg.optim.lr == pytest.approx(1e-4)
    assert cfg.adaptation.method == "full"
    assert cfg.adaptation.layer_decay == 0.75
    assert cfg.data.batch_size == 2
    assert cfg.trainer.max_epochs == 50
    assert cfg.model.backbone.checkpoint.endswith("DeepForest_R50.pt")  # pretrained


def test_nested_dotdict_and_overrides():
    cfg = load_config(
        CONFIGS,
        [
            "optim.lr=1e-3",
            "data.split=quarter",
            "adaptation.method=lora",
            "experiment.seed_tag=s2",
            "model.backbone.pretrained=true",
            "model.backbone.name=convnext",
        ],
    )
    assert isinstance(cfg.model.backbone, DotDict)
    assert isinstance(cfg.optim.lr, float) and cfg.optim.lr == pytest.approx(1e-3)
    assert cfg.experiment.seed == 4319
    assert cfg.experiment.name == "s2_convnext_lora_quarter"
    assert cfg.model.backbone.checkpoint.endswith(
        "dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth"
    )


def test_override_types():
    d = {}
    apply_override(d, "a.b=[0, 1]")
    apply_override(d, "a.c=true")
    apply_override(d, "a.d=null")
    apply_override(d, "a.e=s1")
    apply_override(d, "a.f=5e-5")
    assert d == {"a": {"b": [0, 1], "c": True, "d": None, "e": "s1", "f": 5e-5}}
    with pytest.raises(ValueError):
        apply_override(d, "no_equals_sign")


def test_validation_errors():
    with pytest.raises(ValueError):
        load_config(CONFIGS, ["adaptation.method=bogus"])
    with pytest.raises(ValueError):
        load_config(CONFIGS, ["data.split=tenth"])
    with pytest.raises(KeyError):
        load_config(CONFIGS, ["model.num_classes=null"])


def test_deep_merge_does_not_mutate():
    a = {"x": {"y": 1, "z": 2}}
    b = {"x": {"y": 3}}
    assert deep_merge(a, b) == {"x": {"y": 3, "z": 2}}
    assert a == {"x": {"y": 1, "z": 2}}


def test_save_roundtrip_is_safe_yaml(tmp_path):
    cfg = load_config(CONFIGS)
    p = tmp_path / "config.yaml"
    save_config(cfg, str(p))
    text = p.read_text()
    assert "!!python" not in text
    assert to_dotdict(yaml.safe_load(text)) == cfg
