import cv2
import numpy as np

from src.masks import largest_contour


def convexity_defect(area, hull_area):
    """1 - A_mask / A_convex_hull, the lesion complexity of the S4M paper (0 for a convex lesion)."""
    return 1.0 - area / hull_area


def mask_convexity_defect(mask):
    """Convexity defect of the biggest connected element of a boolean mask (nan if it is empty),
    with the same contour as `lesion_complexity`."""
    contour = largest_contour(mask)
    if contour is None:
        return np.nan
    contour = contour.astype(np.int32).reshape(-1, 1, 2)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if hull_area <= 0:
        return np.nan
    return convexity_defect(cv2.contourArea(contour), hull_area)


def lesion_complexity(mask, pixel_size_mm=1.0):
    """Complexity / shape measures of the biggest connected element of a boolean mask.

    All measures but `size` are dimensionless and 0 for a perfectly "simple" lesion
    (convex, round or ellipse-like); larger means more complex. `size` (equivalent
    diameter, in the unit of `pixel_size_mm`) is not a complexity measure but the usual confounder, kept as a reference.
    """
    contour = largest_contour(mask)
    if contour is None or len(contour) < 5:
        return None
    contour = contour.astype(np.int32).reshape(-1, 1, 2)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    hull_perimeter = cv2.arcLength(hull, True)
    if area <= 0 or hull_area <= 0:
        return None

    # equivalent diameter, to express the concavity depths relative to the lesion size
    equiv_diameter = 2 * np.sqrt(area / np.pi)

    # depth of the concavities (convexity defects) deeper than 2% of the equivalent diameter
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    defects = cv2.convexityDefects(contour, hull_idx)
    depths = np.array([]) if defects is None else defects.reshape(-1, 4)[:, 3] / 256.0
    deep = depths > 0.02 * equiv_diameter

    # moment-matched ellipse (same area, centroid and second moments) as a reference shape
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [contour], -1, 1, cv2.FILLED)
    m = cv2.moments(filled, binaryImage=True)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-6, None)
    ellipse = np.zeros_like(filled)
    cv2.ellipse(
        ellipse,
        (int(round(cx)), int(round(cy))),
        (max(int(round(2 * np.sqrt(evals[1]))), 1), max(int(round(2 * np.sqrt(evals[0]))), 1)),
        np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1])),
        0,
        360,
        1,
        cv2.FILLED,
    )
    inter = np.count_nonzero(filled & ellipse)
    union = np.count_nonzero(filled | ellipse)

    return {
        "convexity_defect": convexity_defect(area, hull_area),
        "perimeter_defect": 1.0 - hull_perimeter / perimeter,
        "circularity_defect": max(0.0, 1.0 - 4 * np.pi * area / perimeter**2),
        "ellipse_defect": 1.0 - inter / union,
        "elongation": 1.0 - np.sqrt(evals[0] / evals[1]),
        "n_concavities": int(deep.sum()),
        "max_concavity_depth": float(depths.max() / equiv_diameter) if len(depths) else 0.0,
        "size": equiv_diameter * pixel_size_mm,
    }
