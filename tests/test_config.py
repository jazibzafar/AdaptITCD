"""Config schema and loading (adapt_itc/io/config.py)."""

import dataclasses
import os

import pytest
import yaml
from conftest import REPO_ROOT, make_cfg

from adapt_itc.io.config import (
    ARCH_CONFIGS,
    LORA_TARGETS,
    MICRO_BATCH,
    SEEDS,
    TUNED_LR,
    Config,
    ConfigError,
    config_from_dict,
    from_dict,
    load_config,
    load_sweep,
    to_dict,
)

PATHS_FILE = os.path.join(REPO_ROOT, "configs/paths/local.yaml")
EXPERIMENT = os.path.join(REPO_ROOT, "configs/experiments/maskrcnn_oamtcd.yaml")

MINIMAL = {
    "experiment": {"seed_tag": "s1"},
    "model": {"arch": "maskrcnn", "backbone": {"name": "resnet50", "weights": None}},
    "adaptation": {"method": "full"},
    "data": {"train_folds": [0, 1, 2, 3]},
}
PATHS = {"output_root": "/out", "data_root": "/data", "backbone_weights": {}}


def write(tmp_path, name, data) -> str:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False))  # grid order matters
    return str(path)


def load(tmp_path, data, paths=PATHS):
    return load_config(
        write(tmp_path, "paths.yaml", paths), write(tmp_path, "c.yaml", data)
    )


def errors_of(tmp_path, data) -> str:
    with pytest.raises(ConfigError) as e:
        load(tmp_path, data)
    return str(e.value)


def merged(*updates):
    out = {k: dict(v) for k, v in MINIMAL.items()}
    for u in updates:
        for section, values in u.items():
            out.setdefault(section, {})
            out[section] = {**out[section], **values}
    return out


# ------------------------------------------------------------------ repo configs


def test_repo_experiment_loads():
    cfg = load_config(PATHS_FILE, EXPERIMENT)
    assert cfg.name == "s1_convnext_small.dinov3_lvd1689m_lora_f0123"
    assert cfg.task == "instance_seg"
    assert cfg.experiment.seed == SEEDS["s1"]
    assert cfg.adaptation.lora.target_modules == LORA_TARGETS["convnext_small"]
    assert cfg.weights_file.endswith(
        "dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth"
    )


def test_repo_smoke_config_loads():
    cfg = load_config(PATHS_FILE, os.path.join(REPO_ROOT, "configs/debug/smoke.yaml"))
    assert cfg.trainer.fast_dev_run and cfg.experiment.group == "debug"


# ------------------------------------------------------------------ defaults and types


def test_defaults_come_from_the_schema(tmp_path):
    cfg = load(tmp_path, MINIMAL)
    assert cfg.optim.lr == 1e-4 and cfg.trainer.max_steps == 140_000
    assert cfg.trainer.num_val_checks == 10 and cfg.trainer.val_every_n_steps == 14_000
    assert cfg.data.effective_batch_size == 4
    assert cfg.model.roi_heads.detections_per_img == 200
    assert cfg.model.roi_heads.mask_threshold == 0.5
    assert cfg.adaptation.llrd_num_layers == 6
    assert cfg.data.val_folds == (4,)
    assert cfg.trainer.monitor.metric == "val/bbox_map_50"


def test_config_is_frozen(tmp_path):
    cfg = load(tmp_path, MINIMAL)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.optim.lr = 1.0
    with pytest.raises(TypeError):
        cfg.paths.backbone_weights["x"] = {}  # mappings are read-only too
    assert isinstance(cfg.data.train_folds, tuple)


def test_no_get_on_config(tmp_path):
    """Library code can't add defaults with .get(): config objects don't have it."""
    cfg = load(tmp_path, MINIMAL)
    assert not hasattr(cfg.optim, "get")


def test_unknown_keys_are_errors_with_hints(tmp_path):
    msg = errors_of(
        tmp_path, merged({"optim": {"lrr": 1e-3}}, {"trainer": {"max_step": 3}})
    )
    assert "optim.lrr: unknown key (did you mean 'lr'?)" in msg
    assert "trainer.max_step: unknown key (did you mean 'max_steps'?)" in msg


def test_type_checks_and_coercion(tmp_path):
    cfg = load(tmp_path, merged({"optim": {"lr": "1e-3", "weight_decay": 0}}))
    assert cfg.optim.lr == 1e-3 and isinstance(cfg.optim.weight_decay, float)
    msg = errors_of(
        tmp_path,
        merged({"trainer": {"max_steps": "ten", "fast_dev_run": 1, "precision": 32}}),
    )
    assert "trainer.max_steps: expected an integer" in msg
    assert "trainer.fast_dev_run: expected true/false" in msg  # no int -> bool
    assert "trainer.precision: expected a string" in msg


def test_literal_values(tmp_path):
    msg = errors_of(tmp_path, merged({"adaptation": {"method": "bogus"}}))
    assert "adaptation.method: 'bogus' is not one of ['full', 'frozen', 'lora']" in msg


def test_required_fields(tmp_path):
    data = merged()
    del data["data"]["train_folds"]
    data["model"]["backbone"] = {
        "name": "resnet50"
    }  # weights must be stated, even if null
    msg = errors_of(tmp_path, data)
    assert "data.train_folds: required" in msg
    assert "model.backbone.weights: required" in msg


def test_all_errors_reported_at_once(tmp_path):
    msg = errors_of(
        tmp_path, merged({"optim": {"lrr": 1}, "data": {"batch_size": "x"}})
    )
    assert "optim.lrr" in msg and "data.batch_size" in msg


# ------------------------------------------------------------------ derived values


def test_name_seed_and_task(tmp_path):
    cfg = load(
        tmp_path,
        merged({"experiment": {"seed_tag": "s2"}, "data": {"train_folds": [1]}}),
    )
    assert cfg.name == "s2_resnet50.scratch_full_f1"
    assert cfg.experiment.seed == SEEDS["s2"]
    assert cfg.task == "instance_seg"
    assert cfg.weights_file is None


def test_micro_batch_follows_the_backbone_unless_set(tmp_path):
    cfg = load(tmp_path, MINIMAL)
    assert cfg.data.batch_size == MICRO_BATCH["resnet50"]
    assert cfg.data.accumulate_grad_batches == 4 // MICRO_BATCH["resnet50"]
    swin = merged({"model": {"backbone": {"name": "swin_v2_b", "weights": None}}})
    cfg = load(tmp_path, swin)
    assert (cfg.data.batch_size, cfg.data.accumulate_grad_batches) == (1, 4)
    own = load(tmp_path, merged({"data": {"batch_size": 4}}))
    assert (own.data.batch_size, own.data.accumulate_grad_batches) == (4, 1)
    # the resolved value is saved, so a run's config.yaml keeps it
    assert to_dict(cfg)["data"]["batch_size"] == 1


def test_sweep_fills_the_micro_batch_per_combination(tmp_path):
    sweep = {
        **MINIMAL,
        "grid": {
            "model.backbone": [
                {"name": "resnet50", "weights": None},
                {"name": "swin_v2_b", "weights": None},
            ]
        },
    }
    cfgs = load_sweep(
        write(tmp_path, "p.yaml", PATHS), write(tmp_path, "s.yaml", sweep)
    )
    assert [c.data.batch_size for c in cfgs] == [2, 1]


def test_effective_batch_must_be_a_multiple_of_the_micro_batch(tmp_path):
    msg = errors_of(tmp_path, merged({"data": {"batch_size": 3}}))
    assert "effective_batch_size: 4 is not a multiple of batch_size 3" in msg


def test_tuned_lr_fills_optim_lr_unless_set(tmp_path, monkeypatch):
    assert load(tmp_path, MINIMAL).optim.lr == 1e-4  # untuned pair: OptimCfg's default
    monkeypatch.setitem(TUNED_LR, ("resnet50", "full"), 3e-4)
    assert load(tmp_path, MINIMAL).optim.lr == 3e-4
    frozen = merged({"adaptation": {"method": "frozen"}})
    # the table is per (backbone, method)
    assert load(tmp_path, frozen).optim.lr == 1e-4
    assert load(tmp_path, merged({"optim": {"lr": 5e-5}})).optim.lr == 5e-5


def test_max_steps_is_a_multiple_of_num_val_checks(tmp_path):
    cfg = load(tmp_path, merged({"trainer": {"max_steps": 900, "num_val_checks": 9}}))
    assert cfg.trainer.val_every_n_steps == 100
    msg = errors_of(
        tmp_path, merged({"trainer": {"max_steps": 1000, "num_val_checks": 3}})
    )
    assert "max_steps: 1000 must be a positive multiple of num_val_checks (3)" in msg


def test_lora_targets_follow_the_backbone_unless_set(tmp_path):
    cfg = load(tmp_path, MINIMAL)
    assert cfg.adaptation.lora.target_modules == LORA_TARGETS["resnet50"]
    own = merged(
        {"adaptation": {"method": "lora", "lora": {"target_modules": ["conv2"]}}}
    )
    assert load(tmp_path, own).adaptation.lora.target_modules == ("conv2",)


def test_weights_resolve_through_paths(tmp_path):
    data = merged()
    data["model"]["backbone"] = {"name": "swin_v2_b", "weights": "satlas_aerial"}
    paths = {**PATHS, "backbone_weights": {"swin_v2_b": {"satlas_aerial": "/w/a.pth"}}}
    cfg = load(tmp_path, data, paths)
    assert cfg.weights_file == "/w/a.pth"
    assert cfg.model.backbone.pretrained
    assert cfg.name == "s1_swin_v2_b.satlas_aerial_full_f0123"


# ------------------------------------------------------------------ cross-field checks


def test_unknown_backbone_and_weight_source(tmp_path):
    data = merged()
    data["model"]["backbone"] = {"name": "vit_h", "weights": None}
    assert "unknown backbone 'vit_h'" in errors_of(tmp_path, data)
    data["model"]["backbone"] = {"name": "resnet50", "weights": "imagenet"}
    assert "'imagenet' is not a weight source of resnet50" in errors_of(tmp_path, data)
    data["model"]["backbone"] = {"name": "resnet50", "weights": "deepforest"}
    assert "no file for resnet50.deepforest" in errors_of(tmp_path, data)


def test_fold_checks(tmp_path):
    assert "val_folds: [4] also in train_folds" in errors_of(
        tmp_path, merged({"data": {"train_folds": [0, 4]}})
    )
    assert "folds [7] outside 0..4" in errors_of(
        tmp_path, merged({"data": {"train_folds": [7]}})
    )
    assert "repeated fold" in errors_of(
        tmp_path, merged({"data": {"train_folds": [1, 1]}})
    )


def test_seed_tag_must_be_known(tmp_path):
    assert "seed_tag: 's9' is not one of" in errors_of(
        tmp_path, merged({"experiment": {"seed_tag": "s9"}})
    )


def test_monitor_metric_must_be_logged(tmp_path):
    msg = errors_of(
        tmp_path, merged({"trainer": {"monitor": {"metric": "val/bbox_mAP_50"}}})
    )
    assert "is not logged by the instance_seg engine" in msg


def test_llrd_num_layers_must_fit_the_backbone(tmp_path):
    msg = errors_of(tmp_path, merged({"adaptation": {"llrd_num_layers": 5}}))
    assert "adaptation.llrd_num_layers: 5 is too small" in msg


def test_anchor_sizes_match_fpn_levels(tmp_path):
    data = merged()
    data["model"]["rpn"] = {"anchor_sizes": [[32], [64]]}
    assert "model.rpn.anchor_sizes: needs one list of sizes per FPN level (4)" in (
        errors_of(tmp_path, data)
    )
    data["model"]["rpn"] = {"anchor_sizes": [[16, 20], [32, 40], [64], [128, 160]]}
    assert "every FPN level needs the same, non-zero number of sizes" in errors_of(
        tmp_path, data
    )
    data["model"]["rpn"] = {"anchor_sizes": [16, 32, 64, 128]}  # old flat form
    assert "model.rpn.anchor_sizes[0]: expected a list" in errors_of(tmp_path, data)


def test_unknown_arch_and_arch_specific_keys(tmp_path):
    data = merged()
    data["model"] = {**data["model"], "arch": "upernet"}
    assert "model.arch: 'upernet' is not one of ['maskrcnn']" in errors_of(
        tmp_path, data
    )
    data["model"] = {**MINIMAL["model"], "decode_head": {}}
    assert "model.decode_head: unknown key" in errors_of(tmp_path, data)


# ------------------------------------------------------------------ files: base, paths, grid


def test_base_chain_is_relative_and_merged(tmp_path):
    (tmp_path / "sub").mkdir()
    write(tmp_path, "root.yaml", MINIMAL)
    write(tmp_path, "sub/mid.yaml", {"base": "../root.yaml", "optim": {"lr": 0.5}})
    leaf = write(
        tmp_path, "leaf.yaml", {"base": "sub/mid.yaml", "optim": {"weight_decay": 0.1}}
    )
    cfg = load_config(write(tmp_path, "p.yaml", PATHS), leaf)
    assert (cfg.optim.lr, cfg.optim.weight_decay) == (0.5, 0.1)


def test_base_cycle_is_an_error(tmp_path):
    write(tmp_path, "a.yaml", {"base": "b.yaml"})
    write(tmp_path, "b.yaml", {"base": "a.yaml"})
    with pytest.raises(ConfigError, match="cycle"):
        load_config(write(tmp_path, "p.yaml", PATHS), str(tmp_path / "a.yaml"))


def test_paths_in_a_config_file_are_an_error(tmp_path):
    with pytest.raises(ConfigError, match="may not contain 'paths'"):
        load(tmp_path, {**MINIMAL, "paths": PATHS})


def test_grid_expands_in_order(tmp_path):
    sweep = {
        **MINIMAL,
        "grid": {
            "experiment.seed_tag": ["s1", "s2"],
            "adaptation.method": ["full", "frozen", "lora"],
        },
    }
    p = write(tmp_path, "p.yaml", PATHS)
    cfgs = load_sweep(p, write(tmp_path, "sweep.yaml", sweep))
    assert [(c.experiment.seed_tag, c.adaptation.method) for c in cfgs] == [
        ("s1", "full"), ("s1", "frozen"), ("s1", "lora"),
        ("s2", "full"), ("s2", "frozen"), ("s2", "lora"),
    ]  # fmt: skip
    with pytest.raises(ConfigError, match="load_sweep"):
        load_config(p, str(tmp_path / "sweep.yaml"))


def test_grid_section_values_vary_together(tmp_path):
    paths = {
        **PATHS,
        "backbone_weights": {
            "resnet50": {"deepforest": "/w/r.pt"},
            "swin_v2_b": {"satlas_aerial": "/w/s.pth"},
        },
    }
    sweep = {
        **MINIMAL,
        "grid": {
            "model.backbone": [
                {"name": "resnet50", "weights": "deepforest"},
                {"name": "swin_v2_b", "weights": "satlas_aerial"},
            ]
        },
    }
    cfgs = load_sweep(
        write(tmp_path, "p.yaml", paths), write(tmp_path, "s.yaml", sweep)
    )
    assert [c.weights_file for c in cfgs] == ["/w/r.pt", "/w/s.pth"]
    # LoRA targets are filled per combination
    assert [c.adaptation.lora.target_modules for c in cfgs] == [
        LORA_TARGETS["resnet50"],
        LORA_TARGETS["swin_v2_b"],
    ]


def test_bad_grid_value_fails_before_anything_runs(tmp_path):
    sweep = {**MINIMAL, "grid": {"adaptation.method": ["full", "bogus"]}}
    with pytest.raises(ConfigError, match=r"\[1\]"):
        load_sweep(write(tmp_path, "p.yaml", PATHS), write(tmp_path, "s.yaml", sweep))


def test_file_without_grid_is_a_sweep_of_one(tmp_path):
    cfgs = load_sweep(
        write(tmp_path, "p.yaml", PATHS), write(tmp_path, "c.yaml", MINIMAL)
    )
    assert len(cfgs) == 1


# ------------------------------------------------------------------ round trip


def test_saved_config_has_no_paths_and_round_trips(tmp_path):
    cfg = make_cfg("swin_v2_b", "lora", weights_file="/w/s.pth")
    saved = to_dict(cfg)
    assert "paths" not in saved
    text = yaml.safe_dump(saved)
    assert "!!python" not in text
    back = config_from_dict(yaml.safe_load(text))
    assert back == dataclasses.replace(cfg, paths=None)
    assert back.name == cfg.name
    with pytest.raises(ConfigError, match="no paths"):
        _ = back.weights_file


def test_saved_config_is_a_valid_config_file(tmp_path):
    """A run's config.yaml re-runs the same experiment on any machine."""
    cfg = load(tmp_path, MINIMAL)
    again = load_config(
        write(tmp_path, "p.yaml", PATHS), write(tmp_path, "saved.yaml", to_dict(cfg))
    )
    assert again == cfg


# ------------------------------------------------------------------ tables agree


def test_tables_match_the_code():
    from adapt_itc.models.archs import ARCHS
    from adapt_itc.models.backbones.registry import BACKBONES
    from adapt_itc.training.engines import ENGINES

    assert set(LORA_TARGETS) == set(BACKBONES) == set(MICRO_BATCH)
    assert {backbone for backbone, _ in TUNED_LR} <= set(BACKBONES)
    assert set(ARCH_CONFIGS) == set(ARCHS)
    assert {c.TASK for c in ARCH_CONFIGS.values()} <= set(ENGINES)


def test_from_dict_rejects_non_mappings():
    with pytest.raises(ConfigError):
        from_dict(Config, ["not", "a", "mapping"])
