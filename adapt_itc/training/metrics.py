"""COCO-style mean average precision with more than 100 detections per image.

OAM-TCD tiles can hold close to 200 trees (up to 193 annotated in the test set), so evaluation
counts up to ``MAX_DETECTIONS`` = 200 detections per image instead of COCO's 100.

torchmetrics' ``MeanAveragePrecision`` (pycocotools underneath) does the matching correctly for
any ``max_detection_thresholds``, but its summary does not: pycocotools hard-codes 100 for the
overall ``map``, which then comes out as -1 when 100 isn't a threshold, or capped at 100 next to
``map_50``/``map_75`` computed at the last threshold. So the summary numbers are computed here,
from torchmetrics' precision/recall arrays (``extended_summary=True``), all at the last threshold,
the way pycocotools computes them at 100.
"""

from torchmetrics.detection.mean_ap import MeanAveragePrecision

MAX_DETECTIONS = 200
MAX_DETECTION_THRESHOLDS = (1, 10, MAX_DETECTIONS)

# Indices into torchmetrics' (COCO's) precision [T, R, K, A, M] and recall [T, K, A, M] arrays.
_IOU_INDEX = {"50": 0, "75": 5}  # IoU thresholds 0.50:0.05:0.95
_AREA_INDEX = {"all": 0, "small": 1, "medium": 2, "large": 3}


def map_keys(max_detection_thresholds=MAX_DETECTION_THRESHOLDS) -> tuple[str, ...]:
    """The names of the summary numbers, in COCO's order."""
    return (
        "map",
        "map_50",
        "map_75",
        "map_small",
        "map_medium",
        "map_large",
        *(f"mar_{t}" for t in max_detection_thresholds),
        "mar_small",
        "mar_medium",
        "mar_large",
    )


def mean_average_precision(
    iou_type: str, max_detection_thresholds=MAX_DETECTION_THRESHOLDS
) -> MeanAveragePrecision:
    return MeanAveragePrecision(
        iou_type=iou_type,
        max_detection_thresholds=list(max_detection_thresholds),
        extended_summary=True,
    )


def summarize(
    result: dict, max_detection_thresholds=MAX_DETECTION_THRESHOLDS
) -> dict[str, float]:
    """COCO summary numbers from ``MeanAveragePrecision.compute()`` (with ``extended_summary``).

    Everything except ``mar_<t>`` uses the last threshold. A number with nothing to average (e.g.
    no large objects) is -1, as in pycocotools. When torchmetrics skips pycocotools (for ``segm``:
    no image has a single predicted mask; for both: no images), it returns no arrays and -1 for
    every number, and so does this.
    """
    keys = map_keys(max_detection_thresholds)
    if "precision" not in result:
        return dict.fromkeys(keys, -1.0)
    precision, recall = result["precision"], result["recall"]

    def mean(values) -> float:
        valid = values[values > -1]
        return float(valid.mean()) if valid.numel() else -1.0

    def ap(iou=None, area="all"):
        p = precision[..., _AREA_INDEX[area], -1]
        return mean(p if iou is None else p[_IOU_INDEX[iou]])

    def ar(area="all", max_dets_index=-1):
        return mean(recall[..., _AREA_INDEX[area], max_dets_index])

    values = [
        ap(),
        ap("50"),
        ap("75"),
        ap(area="small"),
        ap(area="medium"),
        ap(area="large"),
        *(ar(max_dets_index=i) for i in range(len(max_detection_thresholds))),
        ar("small"),
        ar("medium"),
        ar("large"),
    ]
    return dict(zip(keys, values, strict=True))
