"""Parity between the old SimplifiedMaskRCNN.py/modules.py code and the refactored modules.

Run before deleting the legacy files:  pytest tests/test_legacy_parity.py -v
(CPU only; swin/convnext cases build full-size backbones and take a while. Select with -k, e.g. -k resnet50.)

For every backbone x strategy it checks:
  1. the same parameters are trainable;
  2. every trainable parameter gets the same (lr, weight_decay) in the optimizer;
  3. legacy weights load strictly into the new model, and eval outputs + train losses match on a fixed batch;
  4. (full/frozen) the same seed gives identical initial weights, so old runs are reproducible.
     Not expected for lora: the old wrappers injected LoRA before the FPN/heads were built, which
     shifts the RNG stream.
Deliberate fix applied to the legacy side before comparing: frozen/lora BatchNorm becomes
FrozenBatchNorm2d (see docs/fixes_and_known_issues.md), so these check "new == legacy + fix".
Plus: the LR schedule and (if the data is present) the dataset folds match.
"""

import argparse
import math
import os

import lightning as L
import pytest
import torch
from conftest import ARCHS, METHODS, TEST_IMG_SIZE, make_cfg, synthetic_batch

legacy = pytest.importorskip(
    "adapt_itc.SimplifiedMaskRCNN", reason="legacy script already removed"
)
legacy_modules = pytest.importorskip(
    "adapt_itc.modules.modules", reason="legacy modules already removed"
)

from adapt_itc.inference.predict import remap_legacy_state_dict
from adapt_itc.models.integrations.torchvision.mask_rcnn import build_mask_rcnn
from adapt_itc.training.optimizers import build_param_groups, warmup_cosine
from adapt_itc.training.strategies import apply_adaptation
from adapt_itc.training.strategies.freezing import freeze_batchnorm

SEED = 1234
PEFT_INFIX = ".base_model.model."


def canon(name: str) -> str:
    """Legacy MaskRCNN param name -> new name (drop the PeftModel wrapper infix)."""
    return name.replace(PEFT_INFIX, ".")


def legacy_args(arch, method, img_size=TEST_IMG_SIZE):
    return argparse.Namespace(
        num_classes=3,
        node="test",
        num_workers=0,
        batch_size=2,
        lr=1e-4,
        lr_decay=0.75,
        weight_decay=0.05,
        lora_rank=16,
        use_pretrained=False,
        strategy=method,
        split="full",
        seed="s1",
        max_epochs=1,
        img_size=img_size,
        arch_type=arch,
    )


def build_legacy(arch, method):
    """Mirror of the old main(): seed -> backbone (with LoRA inside) -> FPN -> LitMaskRCNN."""
    args = legacy_args(arch, method)
    L.seed_everything(SEED)
    apply_lora = method == "lora"
    if arch == "resnet50":
        body = legacy_modules.ResNet50Backbone(
            checkpoint_path=None, apply_lora=apply_lora, lora_rank=args.lora_rank
        )
    elif arch == "convnext":
        body = legacy_modules.ConvNeXtBackbone(
            backbone_type="small",
            checkpoint_path=None,
            apply_lora=apply_lora,
            lora_rank=args.lora_rank,
        )
    else:
        body = legacy_modules.TorchvisionSwinV2Backbone(
            checkpoint_path=None, apply_lora=apply_lora, lora_rank=args.lora_rank
        )
    if method in ("frozen", "lora"):
        freeze_batchnorm(body)  # the BN fix; no RNG draws, so seeding is unaffected
    backbone = legacy_modules.BackboneWithFPN(body=body)
    return legacy.LitMaskRCNN(
        backbone=backbone,
        train_dataset=None,
        val_dataset=None,
        test_dataset=None,
        args=args,
    )


def build_new(arch, method):
    cfg = make_cfg(arch, method)
    L.seed_everything(SEED)
    model, spec = build_mask_rcnn(cfg.model)
    apply_adaptation(model, cfg.adaptation, spec, pretrained_backbone=False)
    return model, spec, cfg


def legacy_param_table(lit, method):
    """{new-style param name: (lr, wd)} from the old optimizer-group builders."""
    if method == "full":
        groups = lit.build_llrd_groups(
            base_lr=lit.args.lr,
            weight_decay=lit.args.weight_decay,
            layer_decay=lit.args.lr_decay,
        )
    else:
        groups = lit.build_simple_param_groups(
            lr=lit.args.lr, weight_decay=lit.args.weight_decay
        )
    id_to_name = {id(p): canon(n) for n, p in lit.model.named_parameters()}
    table = {}
    for g in groups:
        for p in g["params"]:
            table[id_to_name[id(p)]] = (g["lr"], g["weight_decay"])
    return table


@pytest.fixture(
    scope="module",
    params=[(a, m) for a in ARCHS for m in METHODS],
    ids=lambda p: f"{p[0]}-{p[1]}",
)
def pair(request):
    arch, method = request.param
    lit = build_legacy(arch, method)
    new_model, spec, cfg = build_new(arch, method)
    return arch, method, lit, new_model, spec, cfg


def test_trainable_parameters_match(pair):
    _, _, lit, new_model, _, _ = pair
    old = {canon(n) for n, p in lit.model.named_parameters() if p.requires_grad}
    new = {n for n, p in new_model.named_parameters() if p.requires_grad}
    assert old - new == set(), f"trainable only in legacy: {sorted(old - new)[:10]}"
    assert new - old == set(), f"trainable only in new: {sorted(new - old)[:10]}"


def test_optimizer_param_table_matches(pair):
    _, method, lit, new_model, spec, cfg = pair
    old_table = legacy_param_table(lit, method)
    _, new_table = build_param_groups(new_model, cfg, spec)
    assert set(old_table) == set(new_table)
    diffs = {
        n: (old_table[n], new_table[n])
        for n in old_table
        if not (
            math.isclose(old_table[n][0], new_table[n][0], rel_tol=1e-12)
            and old_table[n][1] == new_table[n][1]
        )
    }
    assert not diffs, (
        f"{len(diffs)} params differ in (lr, wd), e.g. {list(diffs.items())[:5]}"
    )


def test_initial_weights_match_with_same_seed(pair):
    _, method, lit, new_model, _, _ = pair
    if method == "lora":
        pytest.skip(
            "legacy injected LoRA before building FPN/heads, so RNG order differs by design"
        )
    old_sd = {canon(k): v for k, v in lit.model.state_dict().items()}
    new_sd = new_model.state_dict()
    assert set(old_sd) == set(new_sd)
    mismatched = [k for k in new_sd if not torch.equal(old_sd[k], new_sd[k])]
    assert not mismatched, (
        f"{len(mismatched)} tensors differ at init, e.g. {mismatched[:5]}"
    )


def test_outputs_and_losses_match_after_weight_copy(pair):
    _, _, lit, new_model, _, _ = pair
    old_model = lit.model
    # Same key remapping the legacy checkpoint loader uses (with the Lightning "model." prefix added back).
    remapped = remap_legacy_state_dict(
        {f"model.{k}": v for k, v in old_model.state_dict().items()}
    )
    new_model.load_state_dict(remapped, strict=True)

    images, targets = synthetic_batch()

    old_model.eval()
    new_model.eval()
    with torch.no_grad():
        old_out = old_model([i.clone() for i in images])
        new_out = new_model([i.clone() for i in images])
    for o, n in zip(old_out, new_out):
        assert o.keys() == n.keys()
        for k in o:
            assert o[k].shape == n[k].shape, k
            assert torch.allclose(o[k].float(), n[k].float(), atol=1e-5), (
                f"eval output {k} differs"
            )

    old_model.train()
    new_model.train()
    torch.manual_seed(0)
    old_losses = old_model(
        [i.clone() for i in images],
        [{k: v.clone() for k, v in t.items()} for t in targets],
    )
    torch.manual_seed(0)
    new_losses = new_model(
        [i.clone() for i in images],
        [{k: v.clone() for k, v in t.items()} for t in targets],
    )
    assert old_losses.keys() == new_losses.keys()
    for k in old_losses:
        assert torch.allclose(old_losses[k], new_losses[k], atol=1e-5), (
            f"{k}: legacy {old_losses[k].item():.6f} vs new {new_losses[k].item():.6f}"
        )


def _legacy_lr_lambda(total_steps):
    """Copied from the old LitMaskRCNN.configure_optimizers."""
    warmup_steps = int(total_steps / 10)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


@pytest.mark.parametrize("total_steps", [1, 7, 10, 70, 123, 1000, 4567, 29999])
def test_lr_schedule_matches(total_steps):
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    new_lambda = warmup_cosine(opt, total_steps, warmup_frac=0.1).lr_lambdas[0]
    old_lambda = _legacy_lr_lambda(total_steps)
    for step in range(total_steps + 1):
        assert math.isclose(
            old_lambda(step), new_lambda(step), rel_tol=1e-12, abs_tol=1e-15
        ), step


def test_warmup_steps_rounding_matches():
    for total in range(1, 200_000):
        assert int(total / 10) == int(total * 0.1 + 1e-9), total


@pytest.mark.skipif(
    not os.path.isdir(legacy.paths["data"]),
    reason="OAM-TCD data not available on this machine",
)
@pytest.mark.parametrize("split", ["full", "half", "quarter"])
def test_datamodule_folds_match(split):
    from adapt_itc.datasets.datamodule import OAMTCDDataModule
    from adapt_itc.utils.misc import DotDict

    data_cfg = DotDict(
        {
            "root": legacy.paths["data"],
            "split": split,
            "batch_size": 2,
            "num_workers": 0,
            "splits": {
                k: {"train": v["train"], "val": v["val"]}
                for k, v in legacy.split_dict.items()
            },
        }
    )
    dm = OAMTCDDataModule(data_cfg)
    dm.setup("fit")
    dm.setup("test")

    from adapt_itc.datasets.dataset import OAMTCDCOCODataset

    old_train = OAMTCDCOCODataset(
        root_dir=legacy.paths["data"],
        folds=legacy.split_dict[split]["train"],
        return_masks=True,
    )
    old_val = OAMTCDCOCODataset(
        root_dir=legacy.paths["data"],
        folds=legacy.split_dict[split]["val"],
        return_masks=True,
    )
    old_test = OAMTCDCOCODataset(
        root_dir=legacy.paths["data"], split="test", folds=None, return_masks=True
    )
    assert dm.train_dataset.image_ids == old_train.image_ids
    assert dm.val_dataset.image_ids == old_val.image_ids
    assert dm.test_dataset.image_ids == old_test.image_ids
    assert dm.test_dataset.transforms is None
