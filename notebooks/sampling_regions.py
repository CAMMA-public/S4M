import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import json
    from functools import lru_cache
    from pathlib import Path

    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    from mmdet.structures.mask import BitmapMasks
    from PIL import Image

    from S4M.datasets.transforms.prompt import GetEdgeMask
    from src.ellipse_poles import GetEllipseAxisCrossingPoles
    from src.figure_export import save_figure
    from src.polygons import polygon_from_delin, rasterize_polygon

    DATA = Path(__file__).parents[1] / "datasets" / "sahzu_dataset"
    # the sweep of run.sh (--pole-lateral, --pole-erosion)
    TANGENTS = [1, 5, 10, 20, 30, 50]
    NORMALS = [1, 3, 5, 7, 10]
    POLES = ["major, start", "major, end", "minor, start", "minor, end"]
    return (
        BitmapMasks,
        DATA,
        GetEdgeMask,
        GetEllipseAxisCrossingPoles,
        Image,
        NORMALS,
        Patch,
        TANGENTS,
        cv2,
        json,
        lru_cache,
        np,
        plt,
        polygon_from_delin,
        rasterize_polygon,
        save_figure,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sampling regions of the robustness sweep

    Each of the four prompt points is a uniformly random pixel of a *sampling region* around the
    crossing of an ellipse axis with the lesion boundary (`scripts/segment.py --poles
    ellipse-axis-crossing --pool-random`). The region is built in two steps, in the frame S4M
    works in (image resized to 1024 px on the long side, so the sizes below are in these pixels):

    1. **T (tangent, `--pole-lateral`)**: every boundary pixel within `T` pixels of the crossing,
       *measured along the boundary*. It is a half-width: the strip is about `2T` long and follows
       the curvature.
    2. **N (normal, `--pole-erosion`)**: that strip is dilated by a square kernel of side `N`
       (1 = no dilation), so it extends about `N/2` pixels on each side of the boundary, i.e.
       *across* it.

    The boundary is the outer edge (one pixel outside the delineation), so the region is centred on
    the boundary pixels just outside the lesion. Below, the regions are the ones S4M builds, taken
    from its own transforms.
    """)
    return


@app.cell
def _(DATA, mo):
    _cases = sorted(p.name.split("_")[0] for p in DATA.glob("*_lesion_delin.json"))
    case = mo.ui.dropdown(_cases, value="DCM-035", label="Case")
    pole = mo.ui.dropdown(
        {"major, start": 0, "major, end": 1, "minor, start": 2, "minor, end": 3},
        value="major, end",
        label="Pole shown in the zooms",
    )
    window = mo.ui.slider(60, 300, value=170, step=10, label="Zoom window (px, 1024 frame)")
    show_image = mo.ui.checkbox(True, label="Show the image")
    mo.hstack([case, pole, window, show_image], justify="start")
    return case, pole, show_image, window


@app.cell
def _(
    BitmapMasks,
    DATA,
    GetEdgeMask,
    GetEllipseAxisCrossingPoles,
    Image,
    case,
    cv2,
    json,
    lru_cache,
    np,
    polygon_from_delin,
    rasterize_polygon,
):
    _image = np.array(Image.open(DATA / f"{case.value}_bmode_seg_frame.png").convert("L"))
    with open(DATA / f"{case.value}_lesion_delin.json") as _f:
        _delin = json.load(_f)
    _h, _w = _image.shape
    _gt = rasterize_polygon(polygon_from_delin(_delin), _h, _w).astype(np.uint8)

    # Resize(scale=(1024, 1024), keep_ratio=True), as in the test pipeline
    scale = 1024 / max(_h, _w)
    _size = (round(_w * scale), round(_h * scale))
    image = cv2.resize(_image, _size, interpolation=cv2.INTER_LINEAR)
    gt = cv2.resize(_gt, _size, interpolation=cv2.INTER_NEAREST)


    @lru_cache(maxsize=None)
    def regions(tangent, normal):
        """Boolean (4, H, W) sampling regions of the four poles for the pair (T, N), as built by
        S4M's pipeline on the ground truth."""
        results = dict(
            gt_masks=BitmapMasks(gt[None], *gt.shape),
            img=np.zeros(gt.shape),
            scale_factor=(1.0, 1.0),
        )
        results = GetEdgeMask(edge_type="outer").transform(results)
        step = GetEllipseAxisCrossingPoles(
            edge_key="edge_masks_outer",
            pole_erosion=normal,
            lateral_px=tangent,
            average_pool=False,
            test=True,
        )
        results = step.transform(results)
        return np.stack([m > 0 for m in results["anatomical_pole_area"][0]])

    return gt, image, regions


@app.cell
def _(NORMALS, TANGENTS, gt, np, pole, regions, window):
    # zoom window, the same for every panel: centred on the pole of the smallest region
    _yx = np.argwhere(regions(1, 1)[pole.value]).mean(0)
    _half = window.value / 2
    _x0 = int(np.clip(_yx[1] - _half, 0, gt.shape[1] - window.value))
    _y0 = int(np.clip(_yx[0] - _half, 0, gt.shape[0] - window.value))
    box = (_x0, _x0 + window.value, _y0 + window.value, _y0)  # imshow extent order for ylim

    # sizes of the regions along and across the boundary, for the labels
    sizes = {
        (_t, _n): int(regions(_t, _n)[pole.value].sum())
        for _t in TANGENTS
        for _n in NORMALS
    }
    return (box,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Option B: nested regions, one factor at a time

    Outlines of the regions on the same zoom, to compare the two directions directly. Left: `T`
    grows with `N = 1` (the region stretches *along* the boundary, thickness stays at one pixel).
    Right: `N` grows with `T = 1` (it grows *across* the boundary only, to a square of side `N`).
    Same colour scale, same pixel units, so the different reach in both directions is visible.
    """)
    return


@app.cell
def _(
    NORMALS,
    Patch,
    TANGENTS,
    box,
    gt,
    image,
    mo,
    plt,
    pole,
    regions,
    save_figure,
    show_image,
):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    _cmap = plt.get_cmap("viridis")
    for _ax, _vals, _fixed, _name in [
        (_axes[0], TANGENTS, "N = 1", "T"),
        (_axes[1], NORMALS, "T = 1", "N"),
    ]:
        if show_image.value:
            _ax.imshow(image, cmap="gray", vmin=0, vmax=255, alpha=0.8)
        _ax.contour(gt, levels=[0.5], colors="red", linewidths=1.5)
        _handles = []
        # largest first so the smaller regions stay visible on top
        for _k, _v in reversed(list(enumerate(_vals))):
            _color = _cmap(_k / max(len(_vals) - 1, 1))
            _reg = (
                regions(_v, 1)[pole.value] if _name == "T" else regions(1, _v)[pole.value]
            )
            _ax.contourf(_reg.astype(float), levels=[0.5, 1.5], colors=[_color], alpha=0.55)
            _ax.contour(_reg.astype(float), levels=[0.5], colors=[_color], linewidths=1.2)
            _handles.insert(0, Patch(facecolor=_color, alpha=0.7, label=f"{_name} = {_v}"))
        _ax.legend(handles=_handles, fontsize=8, loc="lower right", title=_fixed)
        _ax.set_xlim(box[0], box[1])
        _ax.set_ylim(box[2], box[3])
        _ax.set_xticks([])
        _ax.set_yticks([])
    _axes[0].set_title("Along the boundary (T grows)")
    _axes[1].set_title("Across the boundary (N grows)")
    save_figure(_fig, __file__, "nested")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Option C: the points actually drawn

    The regions are only candidate sets; what S4M gets is a uniform draw from them. Here 200 draws
    per pole for a few chosen `(T, N)` pairs (the other three poles are shown too, on the whole
    lesion), to see where the prompts land relative to the delineation.
    """)
    return


@app.cell
def _(mo):
    pairs = mo.ui.text(
        value="1:1, 10:1, 1:7, 10:7, 30:3, 50:10", label="(T:N) pairs", full_width=True
    )
    n_draws = mo.ui.slider(20, 500, value=150, step=10, label="Draws per pole")
    seed = mo.ui.number(0, 1000, value=0, label="Seed")
    mo.hstack([pairs, n_draws, seed], justify="start")
    return n_draws, pairs, seed


@app.cell
def _(
    box,
    gt,
    image,
    mo,
    n_draws,
    np,
    pairs,
    plt,
    pole,
    regions,
    save_figure,
    seed,
    show_image,
):
    _pairs = [
        tuple(int(v) for v in p.split(":")) for p in pairs.value.split(",") if p.strip()
    ]
    _ncol = min(3, len(_pairs))
    _nrow = int(np.ceil(len(_pairs) / _ncol))
    _fig, _axes = plt.subplots(
        _nrow,
        _ncol,
        figsize=(3.6 * _ncol, 3.6 * _nrow),
        squeeze=False,
        constrained_layout=True,
    )
    _rng = np.random.default_rng(seed.value)
    for _ax in _axes.ravel():
        _ax.axis("off")
    for _ax, (_t, _n) in zip(_axes.ravel(), _pairs):
        _ax.axis("on")
        if show_image.value:
            _ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        _reg = regions(_t, _n)[pole.value]
        _overlay = np.zeros((*gt.shape, 4))
        _overlay[_reg] = (1.0, 0.55, 0.0, 0.35)
        _ax.imshow(_overlay, interpolation="nearest")
        _ax.contour(gt, levels=[0.5], colors="red", linewidths=1.2)
        _yx = np.argwhere(_reg)
        _pick = _yx[_rng.integers(len(_yx), size=n_draws.value)]
        _ax.scatter(_pick[:, 1], _pick[:, 0], s=6, c="cyan", edgecolors="k", linewidths=0.2)
        _ax.set_xlim(box[0], box[1])
        _ax.set_ylim(box[2], box[3])
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_title(f"T = {_t}, N = {_n}", fontsize=10)
    save_figure(_fig, __file__, "draws")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Option D: the four regions on the whole lesion

    For a few `(T, N)` pairs, all four poles on the full lesion, to show the regions relative to
    the lesion size (a `T` of 50 is a large part of a small lesion's perimeter).
    """)
    return


@app.cell
def _(gt, image, mo, np, plt, regions, save_figure, show_image):
    _pairs = [(1, 1), (10, 3), (30, 3), (30, 10), (50, 10), (70, 20)]
    _ys, _xs = np.nonzero(gt)
    _pad = 90
    _x0, _x1 = max(_xs.min() - _pad, 0), min(_xs.max() + _pad, gt.shape[1])
    _y0, _y1 = max(_ys.min() - _pad, 0), min(_ys.max() + _pad, gt.shape[0])
    _fig, _axes = plt.subplots(
        1,
        len(_pairs),
        figsize=(3.2 * len(_pairs), 3.6),
        squeeze=False,
        constrained_layout=True,
    )
    _colors = [(1.0, 0.55, 0.0), (0.0, 0.75, 1.0), (0.4, 0.85, 0.2), (0.9, 0.2, 0.8)]
    for _ax, (_t, _n) in zip(_axes[0], _pairs):
        if show_image.value:
            _ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        _overlay = np.zeros((*gt.shape, 4))
        for _k, _reg in enumerate(regions(_t, _n)):
            _overlay[_reg] = (*_colors[_k], 0.85)
        _ax.imshow(_overlay, interpolation="nearest")
        _ax.contour(gt, levels=[0.5], colors="red", linewidths=1.0)
        _ax.set_xlim(_x0, _x1)
        _ax.set_ylim(_y1, _y0)
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_title(f"T = {_t}, N = {_n}", fontsize=10)
    save_figure(_fig, __file__, "lesion")
    mo.mpl.interactive(_fig)
    return


@app.cell
def _(gt, image, mo, np, plt, regions, save_figure, show_image):
    _pairs = [(70, 20)]
    _ys, _xs = np.nonzero(gt)
    _pad = 90
    _x0, _x1 = max(_xs.min() - _pad, 0), min(_xs.max() + _pad, gt.shape[1])
    _y0, _y1 = max(_ys.min() - _pad, 0), min(_ys.max() + _pad, gt.shape[0])
    _fig, _axes = plt.subplots(
        1,
        len(_pairs),
        figsize=(3.2 * len(_pairs), 3.6),
        squeeze=False,
        constrained_layout=True,
    )
    _colors = [(1.0, 0.55, 0.0), (0.0, 0.75, 1.0), (0.4, 0.85, 0.2), (0.9, 0.2, 0.8)]
    for _ax, (_t, _n) in zip(_axes[0], _pairs):
        if show_image.value:
            _ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        _overlay = np.zeros((*gt.shape, 4))
        for _k, _reg in enumerate(regions(_t, _n)):
            _overlay[_reg] = (*_colors[_k], 0.85)
        _ax.imshow(_overlay, interpolation="nearest")
        _ax.contour(gt, levels=[0.5], colors="red", linewidths=1.0)
        _ax.set_xlim(_x0, _x1)
        _ax.set_ylim(_y1, _y0)
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_title(f"T = {_t}, N = {_n}", fontsize=10)
    save_figure(_fig, __file__, "lesion_t70_n20")
    mo.mpl.interactive(_fig)
    return


if __name__ == "__main__":
    app.run()
