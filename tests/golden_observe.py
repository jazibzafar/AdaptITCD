"""Observations recorded by the golden test (see tests/test_golden.py).

For one (backbone, method, pretrained) combination, with a fixed seed and synthetic CPU data:
  * ``state``: hashes of the state dict right after build + adaptation (key layout and values,
    overall and per module prefix);
  * ``param_groups``: the optimizer parameter groups (name, lr, weight decay, sizes, member names);
  * ``train``: losses and learning rates of the first ``TRAIN_STEPS`` optimizer steps.

``build()`` is the only function that touches the model/optimizer API. The IO/config redesign
rewrites it for each new API; everything else (seeding, fake checkpoints, data, hashing) must stay
unchanged, so the recorded files remain a valid reference.
"""

import hashlib
import os

import lightning as L
import torch
from conftest import TEST_IMG_SIZE, make_cfg, synthetic_batch
from torchvision.models import resnet50, swin_v2_b

from adapt_itc.models.backbones.dinov3_convnext import ConvNeXt

SEED = 1234
TRAIN_STEPS = 4
TOTAL_STEPS = (
    20  # schedule length; warmup_frac 0.1 -> 2 warmup steps, so the LR ramp is covered
)
PREFIX_DEPTH = 4  # state-dict keys are grouped by their first 4 dotted components

GOLDEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")


# --------------------------------------------------------------------------- fake checkpoints


def _raw_backbone(arch: str) -> tuple[torch.nn.Module, str]:
    """The un-wrapped base model each real checkpoint is saved from, and its key prefix."""
    if arch == "resnet50":  # DeepForest R50: keys under "backbone.body."
        return resnet50(weights=None), "backbone.body."
    if arch == "swin":  # SatlasNet Swin-v2-B: keys under "backbone.backbone."
        return swin_v2_b(weights=None), "backbone.backbone."
    if arch == "convnext":  # DINOv3 ConvNeXt-small: no prefix
        return ConvNeXt(depths=[3, 3, 27, 3], dims=[96, 192, 384, 768]), ""
    raise KeyError(arch)


def write_fake_checkpoint(arch: str, path: str) -> str:
    """Deterministic checkpoint in the real file's key format.

    Only parameters are randomized (independent of the model's own init). Buffers keep their
    constructed values: some are structural (Swin's relative position index), and random values
    there would break the forward. A parameter registered under two names (ConvNeXt's ``norm`` is
    also ``norms.3``) gets the same value under both, as in a real checkpoint.
    """
    model, prefix = _raw_backbone(arch)
    g = torch.Generator().manual_seed(0)
    param_ids = {id(p) for p in model.parameters()}
    randomized: dict[int, torch.Tensor] = {}  # id(parameter) -> its fake value
    state = {}
    for name, value in model.state_dict(keep_vars=True).items():
        key = id(value)
        if key in param_ids:
            if key not in randomized:
                noise = torch.randn(value.shape, generator=g, dtype=value.dtype)
                if value.ndim == 1 and name.endswith("weight"):  # norm scales around 1
                    randomized[key] = 1.0 + 0.02 * noise
                else:
                    randomized[key] = 0.02 * noise
            value = randomized[key]
        state[prefix + name] = value.detach().clone()
    torch.save(state, path)
    return path


# --------------------------------------------------------------------------- API-dependent part


# Golden files and fake checkpoints are keyed by the pre-redesign backbone names.
GOLDEN_ARCHS = ["resnet50", "swin", "convnext"]
GOLDEN_METHODS = ["full", "frozen", "lora"]
REGISTRY_NAME = {
    "resnet50": "resnet50",
    "swin": "swin_v2_b",
    "convnext": "convnext_small",
}


def build(arch: str, method: str, checkpoint: str | None):
    """Build model + adaptation + param groups + optimizer + scheduler with the current API.

    ``arch`` is a golden (pre-redesign) name. Returns ``(model, groups, optimizer, scheduler)``;
    ``groups`` are the non-empty param groups.
    """
    from adapt_itc.datasets.constants import NUM_CLASSES
    from adapt_itc.models.archs import ARCHS
    from adapt_itc.training.optimizers import (
        build_optimizer,
        build_param_groups,
        warmup_cosine,
    )
    from adapt_itc.training.strategies import apply_adaptation

    cfg = make_cfg(REGISTRY_NAME[arch], method, weights_file=checkpoint)
    model, spec = ARCHS[cfg.model.arch](cfg.model, NUM_CLASSES, cfg.weights_file)
    apply_adaptation(
        model, cfg.adaptation, spec, pretrained_backbone=cfg.model.backbone.pretrained
    )
    groups, _ = build_param_groups(model, cfg.optim, cfg.adaptation, spec)
    groups = [g for g in groups if g["params"]]
    optimizer = build_optimizer(model, cfg.optim, cfg.adaptation, spec, verbose=False)
    scheduler = warmup_cosine(
        optimizer, total_steps=TOTAL_STEPS, warmup_frac=cfg.optim.warmup_frac
    )
    return model, groups, optimizer, scheduler


# --------------------------------------------------------------------------- observation


def _sha(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c if isinstance(c, bytes) else str(c).encode())
    return h.hexdigest()[:16]


def _tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    raw = (
        t.reshape(-1).view(torch.uint8).numpy().tobytes()
    )  # reshape: 0-d can't be viewed
    return f"{t.dtype}{tuple(t.shape)}".encode() + raw


def _state_summary(model: torch.nn.Module) -> dict:
    sd = model.state_dict()
    keys = sorted(sd)
    by_prefix: dict[str, list[str]] = {}
    for k in keys:
        by_prefix.setdefault(".".join(k.split(".")[:PREFIX_DEPTH]), []).append(k)
    return {
        "num_keys": len(keys),
        "keys_sha": _sha(keys),
        "values_sha": _sha(_tensor_bytes(sd[k]) for k in keys),
        "prefixes": {
            p: {
                "keys_sha": _sha(ks),
                "values_sha": _sha(_tensor_bytes(sd[k]) for k in ks),
            }
            for p, ks in by_prefix.items()
        },
    }


def _groups_summary(model: torch.nn.Module, groups: list[dict]) -> list[dict]:
    names = {id(p): n for n, p in model.named_parameters()}
    out = []
    for g in groups:
        members = sorted(names[id(p)] for p in g["params"])
        out.append(
            {
                "name": g.get("name"),
                "lr": g["lr"],
                "weight_decay": g["weight_decay"],
                "num_tensors": len(members),
                "num_params": sum(p.numel() for p in g["params"]),
                "names_sha": _sha(members),
            }
        )
    return sorted(out, key=lambda d: d["name"] or "")


def _train(model, optimizer, scheduler) -> list[dict]:
    images, targets = synthetic_batch(size=TEST_IMG_SIZE)
    model.train()
    steps = []
    for _ in range(TRAIN_STEPS):
        lrs = [g["lr"] for g in optimizer.param_groups]
        optimizer.zero_grad()
        losses = model(images, targets)
        total = sum(losses.values())
        total.backward()
        optimizer.step()
        scheduler.step()
        steps.append(
            {
                "lrs": lrs,
                "losses": {k: float(v) for k, v in sorted(losses.items())},
                "total": float(total),
            }
        )
    return steps


def observe(arch: str, method: str, pretrained: bool, tmp_dir: str) -> dict:
    checkpoint = None
    if pretrained:
        checkpoint = write_fake_checkpoint(arch, os.path.join(tmp_dir, f"{arch}.pth"))
    L.seed_everything(SEED, verbose=False)  # what train.py does before building
    model, groups, optimizer, scheduler = build(arch, method, checkpoint)
    return {
        "arch": arch,
        "method": method,
        "pretrained": pretrained,
        "torch": torch.__version__,
        "state": _state_summary(model),
        "param_groups": _groups_summary(model, groups),
        "train": _train(model, optimizer, scheduler),
    }


def golden_path(arch: str, method: str, pretrained: bool) -> str:
    tag = "pretrained" if pretrained else "scratch"
    return os.path.join(GOLDEN_DIR, f"{arch}_{method}_{tag}.json")
