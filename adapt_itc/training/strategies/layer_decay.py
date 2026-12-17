"""Layer-wise learning-rate decay (LLRD) and weight-decay parameter grouping, in plain PyTorch.

LR_i = base_lr * layer_decay ** (num_layers - 1 - i). Parameters outside the backbone body (neck,
RPN, heads), and body parameters the layer map doesn't place (``layer_id_fn`` returns None), get the
top layer id, i.e. the full base LR.
"""

from collections.abc import Callable

from torch import nn

NO_DECAY_KEYWORDS = (
    "norm",
    "bn",
    "ln",
    "gn",  # normalization
    "pos_embed",
    "position_embedding",  # positional info
    "rel_pos",
    "relative_position",  # Swin/ViT variants
    "cls_token",
    "mask_token",
    "dist_token",  # special tokens
    "logit_scale",  # CLIP/timm models
)


def no_weight_decay(name: str, param) -> bool:
    """1-D params (biases, norm scales) and known embedding/norm params get no weight decay."""
    if param.ndim <= 1:
        return True
    name = name.lower()
    return any(k in name for k in NO_DECAY_KEYWORDS)


ParamTable = dict[str, tuple[float, float]]  # param name -> (lr, weight_decay)


def build_simple_param_groups(
    model: nn.Module, lr: float, weight_decay: float
) -> tuple[list[dict], ParamTable]:
    """Two groups: decay / no-decay, same LR. Only trainable parameters are included."""
    decay, no_decay, table = [], [], {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if no_weight_decay(name, param):
            no_decay.append(param)
            table[name] = (lr, 0.0)
        else:
            decay.append(param)
            table[name] = (lr, weight_decay)
    groups = [
        {"params": decay, "lr": lr, "weight_decay": weight_decay, "name": "decay"},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0, "name": "no_decay"},
    ]
    return groups, table


def build_layer_decay_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    layer_decay: float,
    num_layers: int,
    layer_id_fn: Callable[[str], int | None],
    backbone_prefix: str = "backbone.body.",
) -> tuple[list[dict], ParamTable]:
    """LLRD groups keyed by (layer id, decay/no-decay). Only trainable parameters are included.

    ``layer_id_fn`` gets the name with ``backbone_prefix`` stripped; names outside the prefix, and
    names it returns None for, get ``num_layers - 1`` (full LR).
    """
    top = num_layers - 1
    scales = {i: layer_decay ** (top - i) for i in range(num_layers)}
    groups: dict[str, dict] = {}
    table: ParamTable = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        decay_type = "no_decay" if no_weight_decay(name, param) else "decay"
        if name.startswith(backbone_prefix):
            layer_id = layer_id_fn(name[len(backbone_prefix) :])
            if layer_id is None:
                layer_id = top
            if not 0 <= layer_id <= top:
                raise ValueError(
                    f"layer_id_fn returned {layer_id} for {name}; expected 0..{top}"
                )
            group_name = f"body_layer_{layer_id}_{decay_type}"
        else:
            layer_id = top
            group_name = f"head_{decay_type}"
        lr = base_lr * scales[layer_id]
        wd = 0.0 if decay_type == "no_decay" else weight_decay
        if group_name not in groups:
            groups[group_name] = {
                "params": [],
                "lr": lr,
                "weight_decay": wd,
                "name": group_name,
            }
        groups[group_name]["params"].append(param)
        table[name] = (lr, wd)
    return list(groups.values()), table


def describe_param_groups(groups: list[dict]) -> str:
    lines = ["--- OPTIMIZER PARAMETER GROUPS ---"]
    for g in groups:
        n = sum(p.numel() for p in g["params"])
        lines.append(
            f"{g.get('name', '?'):<28} | LR: {g['lr']:.2e} | WD: {g['weight_decay']:.2g} "
            f"| tensors: {len(g['params']):>4} | params: {n:,}"
        )
    return "\n".join(lines)
