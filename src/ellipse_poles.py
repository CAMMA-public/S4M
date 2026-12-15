from typing import Tuple

import numpy as np
from mmdet.registry import TRANSFORMS

from S4M.datasets.transforms.prompt import GetAnatomicalPoles
from src.sampling import grow_along_boundary
from src.shape_features import fitzgibbon_ellipsoid_fitting


@TRANSFORMS.register_module()
class GetEllipsePoles(GetAnatomicalPoles):
    """S4M's major/minor poles, with the axes of a fitted ellipse instead of PCA axes.

    The ellipse (Fitzgibbon) is fitted to the boundary pixels of the lesion; the major axis is the
    ellipse axis along which the boundary spreads the most. Ranking, pool selection, dilation and
    random sampling at the four ends of the axes are those of GetAnatomicalPoles, so the points
    keep the MAJMIN prompt type and order (min-major, max-major, min-minor, max-minor).
    """

    def get_projection(
        self, pts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        center = pts.mean(axis=0)
        angle = np.radians(fitzgibbon_ellipsoid_fitting(*pts.T)["angle_deg"])
        axis_a = np.array([np.cos(angle), np.sin(angle)])
        axis_b = np.array([-np.sin(angle), np.cos(angle)])
        # the fit's angle isn't guaranteed to track the major vs minor axis, so the major one
        # is the direction with the larger spread of the boundary
        centered = pts - center
        if np.ptp(centered @ axis_a) >= np.ptp(centered @ axis_b):
            dirs = np.stack([axis_a, axis_b])
        else:
            dirs = np.stack([axis_b, axis_a])
        proj = centered @ dirs.T
        return center, dirs, proj


class AxisCrossingMixin:
    """Poles at the outermost crossing of each axis with the lesion boundary (mix with a pole class).

    The rule of the precomputed ellipsis points of the dataset, in two stages, on the pixels on the given
    side of the center along the axis:

    1. the *strip*: the ``strip_percentile``% of them closest to the axis line (smallest orthogonal
       projection). Ranking by ``step(projection on the axis) - |orthogonal projection|`` selects the same
       pixels (a step instead of S4M's linear weights);
    2. among the strip, the ``100 - far_percentile``% farthest from the center, which skips the crossings
       of the axis with concavities near the center and keeps the outermost one.

    These pixels are the pool, by default 2-3 boundary pixels (the percentiles are relative to the
    perimeter, so the pool is a point, not a region). ``lateral_px`` widens it along the boundary: the
    pool becomes every boundary pixel within that many pixels of it, measured along the boundary (a
    half-width in pixels, so the region is about twice as long), independently of the lesion size. The
    extent across the boundary is the dilation of the pool (``pole_erosion``). With ``average_pool`` (default, as for the precomputed ellipsis points) the
    point is the rounded mean of the pool after S4M's dilation, a deterministic point; otherwise it is a random
    pixel of the dilated pool, as in GetAnatomicalPoles (``average_pool=False``, to study the sensitivity to the
    point). The boundary comes from the pipeline's edge mask (``edge_key``); scripts/segment.py uses the outer
    edge, one pixel outside the mask, for these classes. ``w_main``, ``w_ortho``
    and the pool size ``top_k`` are not used. ``kind="min"`` is the end with the largest projection and
    ``"max"`` the one with the smallest (the naming of GetAnatomicalPoles, whose scores keep the lowest
    values), so the points come in the same order as the other strategies."""

    def __init__(
        self, *args, strip_percentile=5, far_percentile=90, average_pool=True, lateral_px=None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.lateral_px = lateral_px
        self.strip_percentile = strip_percentile
        self.far_percentile = far_percentile
        self.average_pool = average_pool

    def transform(self, results):
        results = super().transform(results)
        if not self.average_pool:
            return results
        # the point is the mean of the pool (rounded to a pixel) instead of a random pixel of it, as
        # for the precomputed ellipsis points; the (dilated) pool masks are in anatomical_pole_area
        poles = results["anatomical_pole_pools"]
        for i, masks in enumerate(results["anatomical_pole_area"]):
            for j, mask in enumerate(masks):
                yx = np.column_stack(np.nonzero(mask))
                if len(yx) == 0:
                    continue
                x, y = np.round(yx[:, ::-1].mean(axis=0))
                if self.test:
                    x, y = x * results["scale_factor"][0], y * results["scale_factor"][1]
                poles[i, j] = (x + 0.5, y + 0.5)
        return results

    def pick_pool(self, proj, axis_idx, kind, top_k, w_main=0.6, w_ortho=0.4):
        main = proj[:, axis_idx]
        ortho = np.abs(proj[:, 1 - axis_idx])
        side = main if kind == "min" else -main
        on_side = np.flatnonzero(side > 0)
        if len(on_side) == 0:  # degenerate: no pixel on this side of the center
            return np.argsort(-side, kind="stable")[:top_k]
        strip = on_side[ortho[on_side] <= np.percentile(ortho[on_side], self.strip_percentile)]
        dist = np.linalg.norm(proj[strip], axis=1)
        pool = strip[dist >= np.percentile(dist, self.far_percentile)]
        if self.lateral_px:
            # proj is an orthonormal change of basis of the boundary pixels, so it keeps their distances
            pool = grow_along_boundary(proj, pool, self.lateral_px)
        return pool


@TRANSFORMS.register_module()
class GetEllipseAxisCrossingPoles(AxisCrossingMixin, GetEllipsePoles):
    """Axis-crossing poles on the axes of the fitted ellipse."""


@TRANSFORMS.register_module()
class GetPCAAxisCrossingPoles(AxisCrossingMixin, GetAnatomicalPoles):
    """Axis-crossing poles on the PCA axes of S4M's major/minor points."""
