"""Loading pretrained backbone checkpoints, strictly.

A ``WeightSource`` says how to read one kind of checkpoint file into a backbone wrapper's ``.body``
(the module whose keys the checkpoint uses). Only keys under ``prefix`` are read (the rest of the
file, e.g. a detector's own FPN and heads, is ignored), and the prefix is stripped. Every other
difference between the file and the body is an error unless a pattern allows it, so a file with
the wrong layout can't silently leave the backbone at random init.
"""

from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch
from torch import nn


@dataclass(frozen=True)
class WeightSource:
    prefix: str = ""
    # fnmatch patterns: body keys the file may lack / file keys the body doesn't have
    allow_missing: tuple[str, ...] = ()
    allow_unexpected: tuple[str, ...] = ()


def _matches(key: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(key, p) for p in patterns)


def load_backbone_weights(body: nn.Module, path: str, source: WeightSource) -> dict:
    """Load ``path`` into ``body`` in place. Returns a summary of what was loaded and ignored."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{path}: expected a state dict, got {type(state).__name__}")
    selected = {
        k[len(source.prefix) :]: v
        for k, v in state.items()
        if k.startswith(source.prefix)
    }
    if not selected:
        raise ValueError(f"{path}: no keys under prefix {source.prefix!r}")

    expected = set(body.state_dict())
    missing = sorted(expected - set(selected))
    unexpected = sorted(set(selected) - expected)
    bad_missing = [k for k in missing if not _matches(k, source.allow_missing)]
    bad_unexpected = [k for k in unexpected if not _matches(k, source.allow_unexpected)]
    if bad_missing or bad_unexpected:
        raise ValueError(
            f"{path} does not fit the backbone: {len(bad_missing)} missing keys "
            f"(e.g. {bad_missing[:5]}), {len(bad_unexpected)} unexpected keys "
            f"(e.g. {bad_unexpected[:5]}). Fix the weight source's prefix or allow-lists."
        )
    to_load = {k: v for k, v in selected.items() if k in expected}
    body.load_state_dict(to_load, strict=False)  # shape mismatches still raise
    summary = {
        "loaded": len(to_load),
        "allowed_missing": len(missing),
        "ignored_unexpected": len(unexpected),
        "ignored_outside_prefix": len(state) - len(selected),
    }
    print(f"Backbone weights from {path}: {summary}")
    return summary
