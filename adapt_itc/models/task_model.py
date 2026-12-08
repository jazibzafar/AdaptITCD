"""The boundary every task model satisfies (see .claude/plan.md, "Standardize the boundary").

Engines and evaluation code depend only on this contract, never on library-specific outputs.
torchvision's ``MaskRCNN`` already satisfies the instance-segmentation form, so it needs no adapter;
Hugging Face / smp models get a thin adapter in ``models/integrations/<library>/``.
"""
from typing import Dict, List, Optional, Protocol, runtime_checkable

from torch import Tensor


@runtime_checkable
class TaskModel(Protocol):
    def train(self, mode: bool = True): ...

    def eval(self): ...

    def __call__(self, images: List[Tensor], targets: Optional[List[Dict[str, Tensor]]] = None):
        """
        Train mode (``targets`` given): return ``dict[str, Tensor]`` of losses; the engine sums them.
        Eval mode: return one dict per image.
          * instance segmentation: ``{"boxes": [N,4] xyxy, "labels": [N], "scores": [N], "masks": [N,1,H,W] float}``
          * detection: same without ``"masks"``
          * semantic segmentation: class map / logits at full input resolution (defined when added)
        Images are float tensors in [0, 1], shape [3, H, W]; normalization happens inside the model.
        """
        ...
