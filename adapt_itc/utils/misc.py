from torch import nn


class DotDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def collate_fn(batch):
    return tuple(zip(*batch))


def count_parameters(model: nn.Module) -> dict[str, float]:
    """Total / trainable / frozen parameter counts (shared parameters counted once)."""
    total = trainable = 0
    for p in model.parameters():  # .parameters() de-duplicates shared tensors
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "pct_trainable": round(100.0 * trainable / total, 4) if total else 0.0,
    }


def trainable_parameter_names(model: nn.Module):
    return sorted(n for n, p in model.named_parameters() if p.requires_grad)
