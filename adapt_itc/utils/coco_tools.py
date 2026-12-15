import cv2
import numpy as np


def mask_to_polygons(mask):
    """Convert a binary mask to polygon segmentation."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    polygons = []
    for contour in contours:
        # Polygon needs at least 3 points
        if contour.shape[0] < 3:
            continue
        polygon = contour.reshape(-1, 2).flatten().tolist()
        if len(polygon) >= 6:
            polygons.append(polygon)
    return polygons
