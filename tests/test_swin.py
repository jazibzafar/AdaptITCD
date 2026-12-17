"""Swin specifics: LoRA must reach torchvision's functional attention; no unused parameters."""

import pytest
import torch
from torch import nn
from torchvision.models.swin_transformer import ShiftedWindowAttentionV2

from adapt_itc.models.backbones.custom import LoRAAwareShiftedWindowAttentionV2
from adapt_itc.training.strategies.lora import apply_lora


class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = ShiftedWindowAttentionV2(
            dim=32, window_size=[4, 4], shift_size=[2, 2], num_heads=2
        )


def _pair():
    torch.manual_seed(0)
    stock = Wrapper().eval()
    aware = Wrapper().eval()
    aware.load_state_dict(stock.state_dict())
    aware.body.__class__ = LoRAAwareShiftedWindowAttentionV2
    return stock, aware


def test_matches_stock_attention_without_lora():
    stock, aware = _pair()
    x = torch.randn(2, 8, 8, 32)
    assert torch.equal(aware.body(x), stock.body(x))
    assert aware.state_dict().keys() == stock.state_dict().keys()


def test_lora_on_qkv_proj_changes_output_and_trains():
    stock, aware = _pair()
    apply_lora(
        aware, ["qkv", "proj"], rank=4, alpha=8, dropout=0.0, scope_prefix="body"
    )
    for name, p in aware.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(p)  # nonzero delta
    x = torch.randn(2, 8, 8, 32)
    out = aware.body(x)

    # Reference: stock attention with the LoRA deltas merged into the weights.
    with torch.no_grad():
        for lin in ("qkv", "proj"):
            layer = getattr(aware.body, lin)
            getattr(stock.body, lin).weight += layer.get_delta_weight("default")
    torch.testing.assert_close(out, stock.body(x))

    out.sum().backward()
    lora = [(n, p) for n, p in aware.named_parameters() if "lora_" in n]
    assert len(lora) == 4
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for _, p in lora)


@pytest.mark.slow
def test_swin_backbone_layout():
    from adapt_itc.io.config import LORA_TARGETS
    from adapt_itc.models.backbones.registry import get_backbone_spec

    spec = get_backbone_spec("swin_v2_b")
    backbone = spec.builder(False)
    assert isinstance(backbone.body.norm, nn.Identity)
    assert isinstance(backbone.body.head, nn.Identity)
    attn = [m for m in backbone.modules() if isinstance(m, ShiftedWindowAttentionV2)]
    assert len(attn) == 24
    assert all(type(m) is LoRAAwareShiftedWindowAttentionV2 for m in attn)

    adapted = apply_lora(
        backbone,
        LORA_TARGETS["swin_v2_b"],
        rank=4,
        alpha=8,
        dropout=0.0,
        scope_prefix="body",
    )
    suffixes = sorted({n.split(".", 4)[-1] for n in adapted})
    assert suffixes == ["attn.proj", "attn.qkv", "mlp.0", "mlp.3"]
    assert len(adapted) == 24 * 4  # never cpb_mlp.* or the patch-merging reduction
