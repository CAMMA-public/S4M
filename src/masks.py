import cv2
import numpy as np
from pycocotools import mask as mask_utils


def mask_from_rle(rle):
    """Decode a COCO RLE ({"size": [h, w], "counts": str | bytes}) into a boolean (h, w) array."""
    return mask_utils.decode(rle).astype(bool)


def largest_contour(mask):
    """Outer contour of the biggest connected element of `mask`, as an (N, 2) array of (x, y) points.

    Returns None if the mask is empty.
    """
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    return biggest[:, 0, :]
