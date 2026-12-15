import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial.distance import dice


def dice_iou(gt, pred):

    binarize_threshold = 0.5
    gt_bin = gt > binarize_threshold
    pred_bin = pred > binarize_threshold
    inter = np.count_nonzero(np.logical_and(gt_bin, pred_bin))
    union = np.count_nonzero(np.logical_or(gt_bin, pred_bin))
    iou = (inter / union) if union > 0 else 1.0

    # scipy's dice is a dissimilarity (0 = identical); the Dice score is 1 - that.
    # It is nan when both masks are empty (0/0), so treat that as a perfect match.
    dice_score = (
        1.0 - dice(gt_bin.ravel(), pred_bin.ravel())
        if (gt_bin.any() or pred_bin.any())
        else 1.0
    )

    return dice_score, iou


def hd95(gt, pred, spacing=1.0):
    """95th percentile Hausdorff distance between the boundaries of two masks: the larger
    of the two directed 95th percentiles of the boundary-to-boundary distances (same
    definition as MedPy / MONAI). In pixels, or in the unit of `spacing` (size of a pixel,
    e.g. mm; a number, or one value per axis (rows, columns)). 0 if both masks are empty,
    nan if only one is."""
    binarize_threshold = 0.5
    gt_bin = np.asarray(gt) > binarize_threshold
    pred_bin = np.asarray(pred) > binarize_threshold
    if not gt_bin.any() and not pred_bin.any():
        return 0.0
    if not gt_bin.any() or not pred_bin.any():
        return float("nan")

    def surface(mask):
        # border_value=0: mask pixels on the image border count as boundary
        return mask & ~binary_erosion(mask, border_value=0)

    gt_surface, pred_surface = surface(gt_bin), surface(pred_bin)
    to_pred = distance_transform_edt(~pred_surface, sampling=spacing)  # distance to the nearest pred boundary pixel
    to_gt = distance_transform_edt(~gt_surface, sampling=spacing)
    return float(
        max(np.percentile(to_pred[gt_surface], 95), np.percentile(to_gt[pred_surface], 95))
    )
