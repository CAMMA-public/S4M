import numpy as np
import torch
from mmdet.structures.mask import mask2bbox
from scipy import ndimage as ndi

from S4M.models.dense_heads.sam_mask_decoder import SAMHead


def use_smoothed_masks(mode="s4m", sigma=2.0):
    """Smooth the masks S4M returns, in every prediction. The logits used by the refinement rounds
    are not changed, only the returned masks (and their boxes).

    mode="s4m": S4M's own post-processing (``post_pro_smooth``). After the resize to the original
        image, ``largest_cc_fill_smooth`` thresholds the mask at 0.5, keeps the two largest connected
        components, closes and fills it, and smooths the contour (Gaussian filter, sigma px, on its
        signed distance map). Thresholding at 0.5 drops the pixels the raw masks gain from the
        bilinear upsampling (every non-zero value is kept), so the masks come out ~6% smaller.
    mode="keep-area": the same cleaning and smoothing applied to the raw mask (``smooth_keep_area``),
        and the contour is then cut at the level of the smoothed signed distance map that gives the
        raw mask its area back: smoother contours, same number of pixels."""
    predict = SAMHead.predict

    if mode == "s4m":

        def predict_smoothed(self, *args, **kwargs):
            kwargs.setdefault("post_pro_smooth", True)
            return predict(self, *args, **kwargs)

    elif mode == "keep-area":

        def predict_smoothed(self, *args, **kwargs):
            results, embedding = predict(self, *args, **kwargs)
            for r in results:
                masks = r.masks.cpu().numpy()
                smoothed = np.stack([smooth_keep_area(m, sigma) for m in masks])
                r.masks = torch.from_numpy(smoothed).to(r.masks.device)
                r.bboxes = mask2bbox(r.masks)
            return results, embedding

    else:
        raise ValueError(mode)
    SAMHead.predict = predict_smoothed


def smooth_keep_area(mask, sigma=2.0, n_components=2):
    """Keep the largest components of a boolean mask, close and fill it, then smooth its contour
    (Gaussian filter on the signed distance map, as S4M's ``largest_cc_fill_smooth``) cut at the level
    that keeps the number of pixels of the cleaned mask."""
    structure = np.ones((3, 3), dtype=bool)
    labels, n = ndi.label(mask, structure=structure)
    if n == 0:
        return mask.copy()
    sizes = ndi.sum(mask, labels, index=np.arange(1, n + 1))
    keep = np.isin(labels, np.argsort(sizes)[-n_components:] + 1)
    filled = ndi.binary_fill_holes(
        ndi.binary_closing(keep, structure=structure), structure=structure
    )
    inside = filled.astype(np.uint8)
    sdf = ndi.distance_transform_edt(inside) - ndi.distance_transform_edt(1 - inside)
    sdf = ndi.gaussian_filter(sdf, sigma=sigma)
    area = int(filled.sum())
    level = np.partition(sdf.ravel(), -area)[-area]
    return sdf >= level
