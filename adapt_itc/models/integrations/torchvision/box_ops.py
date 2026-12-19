"""Memory-lean box IoU for the RPN's box-to-anchor matching.

torchvision's RPN compares every ground-truth box with every anchor of the image
(``RegionProposalNetwork.box_similarity``, ``torchvision.ops.box_iou``). ``box_iou`` builds
``[boxes, anchors, 2]`` float32 temporaries, so a dense tile with many anchors needs GiBs just for
this: 5 GiB at 193 boxes x 783k anchors (3 sizes x 3 ratios per location). ``chunked_box_iou``
computes the same IoU one chunk of anchors at a time into a single ``[boxes, anchors]`` matrix,
with ``box_iou`` itself on each chunk, so every value is identical.
"""

import torch
from torch import Tensor
from torchvision.ops import box_iou

# Anchors per chunk: temporaries of ~0.1 GiB for 200 boxes.
CHUNK_SIZE = 65_536


def chunked_box_iou(
    boxes1: Tensor, boxes2: Tensor, chunk_size: int = CHUNK_SIZE
) -> Tensor:
    """``box_iou(boxes1, boxes2)`` (``[N, M]``), computed over chunks of ``boxes2``."""
    if boxes2.shape[0] <= chunk_size:
        return box_iou(boxes1, boxes2)
    out = torch.empty(
        (boxes1.shape[0], boxes2.shape[0]),
        dtype=torch.promote_types(boxes1.dtype, boxes2.dtype),
        device=boxes1.device,
    )
    for start in range(0, boxes2.shape[0], chunk_size):
        out[:, start : start + chunk_size] = box_iou(
            boxes1, boxes2[start : start + chunk_size]
        )
    return out
