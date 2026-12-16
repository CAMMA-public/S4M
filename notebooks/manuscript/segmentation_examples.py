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
    import pickle
    import re
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from pycocotools import mask as mask_utils

    from S4M.models.task_modules.prior_generators.prompt_encoder import EmbeddingIndex
    from src.figure_export import save_figure
    from src.metrics import dice_iou, hd95
    from src.polygons import polygon_from_delin, rasterize_polygon

    return (
        EmbeddingIndex,
        Image,
        Path,
        dice_iou,
        hd95,
        json,
        mask_utils,
        np,
        pickle,
        plt,
        polygon_from_delin,
        rasterize_polygon,
        re,
        save_figure,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Segmentation examples (SAHZU, B-mode)

    Random cases, one row each: ground truth, S4M (major/minor points from the PCA axes) and the ellipse
    segmentation (points at the ends of the fitted-ellipse axes, `ellipse_axis_crossing` runs). Both use the
    stored runs of `outputs/sahzu`. Yellow: the four prompt points; green / red numbered dots: positive /
    negative corrective points (total points = 4 + corrective points). The default is the 4-point version.
    """)
    return


@app.cell
def _(mo):
    seed = mo.ui.number(0, 1000, value=0, label="Seed of the random cases")
    n_cases = mo.ui.number(1, 10, value=5, label="Number of cases")
    s4m_points = mo.ui.dropdown([4, 5, 6, 7, 8], value=4, label="S4M total points")
    ellipse_points = mo.ui.dropdown([4, 5, 6, 7, 8], value=4, label="Ellipse total points")
    corrections = mo.ui.dropdown(
        ["furthest", "s4m"], value="furthest", label="Ellipse corrections (>4 points)"
    )
    mo.hstack(
        [seed, n_cases, s4m_points, ellipse_points, corrections],
        justify="start",
        wrap=True,
    )
    return corrections, ellipse_points, n_cases, s4m_points, seed


@app.cell
def _(Path, corrections, ellipse_points, s4m_points):
    ROOT_DIR = Path(__file__).parents[2]
    DATASET_DIR = ROOT_DIR / "datasets" / "sahzu_dataset"
    _sahzu = ROOT_DIR / "work_dir" / "sahzu"
    S4M_RUN = _sahzu / "majmin" / f"UltraS4M_{s4m_points.value}pts"
    _ellipse = _sahzu / "ellipse_axis_crossing"
    ELLIPSE_RUN = _ellipse / (
        "UltraS4M_4pts"
        if ellipse_points.value == 4
        else f"UltraS4M_{corrections.value}_corr_{ellipse_points.value}pts"
    )
    return DATASET_DIR, ELLIPSE_RUN, S4M_RUN


@app.cell
def _(
    DATASET_DIR,
    Image,
    dice_iou,
    hd95,
    json,
    mask_utils,
    np,
    pickle,
    polygon_from_delin,
    rasterize_polygon,
    re,
):
    case_regex = re.compile(r"(AVI|DCM)-\d{3}")


    def read_run(run_dir):
        """{case: prediction dict} of a run."""
        with open(run_dir / "predictions.pkl", "rb") as f:
            return {
                case_regex.search(p["img_path"].rsplit("/", 1)[-1]).group(0): p
                for p in pickle.load(f)
            }


    def load_case(case):
        """Image, ground-truth mask and contour of a case."""
        image = np.asarray(
            Image.open(DATASET_DIR / f"{case}_bmode_seg_frame.png").convert("L")
        )
        with open(DATASET_DIR / f"{case}_lesion_delin.json") as f:
            delin = json.load(f)
        mask = rasterize_polygon(polygon_from_delin(delin), *image.shape)
        contour = np.stack([delin["x"], delin["y"]], axis=1).astype(float)
        return image, mask, contour, delin["pixel_size_mm"]


    def prediction(p, gt, pixel_size):
        """Mask, metrics, prompt and corrective points of a stored prediction."""
        mask = mask_utils.decode(p["masks"][0]).astype(bool)
        if p.get("interactive_points") is not None:
            points, labels = p["interactive_points"][0], p["interactive_types"][0, :, 0]
        else:
            points, labels = np.empty((0, 2)), np.empty((0,), dtype=int)
        return dict(
            mask=mask,
            dice=dice_iou(gt, mask)[0],
            hd95_mm=hd95(gt, mask, spacing=pixel_size),
            prompt=p["prompt_points"][0],
            points=points,
            labels=labels,
        )

    return load_case, prediction, read_run


@app.cell
def _(
    ELLIPSE_RUN,
    S4M_RUN,
    load_case,
    n_cases,
    np,
    prediction,
    read_run,
    seed,
):
    _s4m, _ellipse = read_run(S4M_RUN), read_run(ELLIPSE_RUN)
    _common = sorted(set(_s4m) & set(_ellipse))
    cases = [
        str(c)
        for c in np.random.default_rng(int(seed.value)).choice(
            _common, int(n_cases.value), replace=False
        )
    ]
    data = {}
    for _case in cases:
        _image, _gt, _contour, _px = load_case(_case)
        data[_case] = dict(
            image=_image,
            gt=_gt,
            contour=_contour,
            s4m=prediction(_s4m[_case], _gt, _px),
            ellipse=prediction(_ellipse[_case], _gt, _px),
        )
    return cases, data


@app.cell
def _(
    EmbeddingIndex,
    cases,
    data,
    ellipse_points,
    mo,
    np,
    plt,
    s4m_points,
    save_figure,
):
    _POS = EmbeddingIndex.POS.value
    _fig, _axes = plt.subplots(len(cases), 3, figsize=(13, 4.2 * len(cases)), squeeze=False)
    for _row, _case in zip(_axes, cases):
        _d = data[_case]
        _contour = _d["contour"]
        _everything = np.vstack(
            [_contour]
            + [_d[k][f] for k in ("s4m", "ellipse") for f in ("prompt", "points")]
        )
        _lo, _hi = _everything.min(0), _everything.max(0)
        _pad = 0.2 * (_hi - _lo).max()
        for _ax, _key, _color, _title in zip(
            _row,
            (None, "s4m", "ellipse"),
            (None, "magenta", "cyan"),
            (
                "Ground truth",
                f"S4M ({s4m_points.value} points)",
                f"Ellipse ({ellipse_points.value} points)",
            ),
        ):
            _ax.imshow(_d["image"], cmap="gray")
            _ax.plot(*np.vstack([_contour, _contour[:1]]).T, color="lime", lw=1.5)
            if _key is None:
                _ax.set_title(f"{_case} | {_title}", fontsize=10)
            else:
                _r = _d[_key]
                _ax.contour(_r["mask"], levels=[0.5], colors=_color, linewidths=1.5)
                _ax.scatter(
                    *_r["prompt"].T,
                    s=90,
                    c="yellow",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=5,
                )
                for _k, ((_x, _y), _label) in enumerate(
                    zip(_r["points"], _r["labels"]), start=1
                ):
                    _ax.scatter(
                        _x,
                        _y,
                        s=190,
                        c="limegreen" if _label == _POS else "red",
                        edgecolors="black",
                        linewidths=0.9,
                        zorder=6,
                    )
                    _ax.annotate(
                        str(_k),
                        (_x, _y),
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold",
                        zorder=7,
                    )
                _ax.set_title(
                    f"{_case} | {_title}\nDice {_r['dice']:.3f} | HD95 {_r['hd95_mm']:.2f} mm",
                    fontsize=10,
                )
            _ax.set_xlim(_lo[0] - _pad, _hi[0] + _pad)
            _ax.set_ylim(_hi[1] + _pad, _lo[1] - _pad)
            _ax.axis("off")
    _fig.tight_layout()
    save_figure(_fig, __file__, "ground_truth_s4m_ellipse")
    mo.mpl.interactive(_fig)
    return


@app.cell
def _(
    EmbeddingIndex,
    cases,
    data,
    ellipse_points,
    mo,
    np,
    plt,
    s4m_points,
    save_figure,
):
    _POS = EmbeddingIndex.POS.value
    _fig, _axes = plt.subplots(len(cases), 4, figsize=(17, 4.2 * len(cases)), squeeze=False)
    for _row, _case in zip(_axes, cases):
        _d = data[_case]
        _everything = np.vstack(
            [_d["contour"]]
            + [_d[k][f] for k in ("s4m", "ellipse") for f in ("prompt", "points")]
        )
        _lo, _hi = _everything.min(0), _everything.max(0)
        _pad = 0.2 * (_hi - _lo).max()
        for _ax, _key, _color, _title in zip(
            _row,
            ("image", "gt", "s4m", "ellipse"),
            (None, (1, 0, 0), (1, 0, 0), (1, 0, 0)),
            (
                "Image",
                "Ground truth",
                f"S4M ({s4m_points.value} points)",
                f"Ellipse ({ellipse_points.value} points)",
            ),
        ):
            _ax.imshow(_d["image"], cmap="gray")
            _label = f"{_case} | {_title}"
            if _key != "image":
                _mask = _d["gt"] if _key == "gt" else _d[_key]["mask"]
                _overlay = np.zeros((*_mask.shape, 4))
                _overlay[_mask > 0] = (*_color, 0.45)
                _ax.imshow(_overlay)
                _ax.contour(_mask > 0, levels=[0.5], colors="white", linewidths=2)
            if _key in ("s4m", "ellipse"):
                _r = _d[_key]
                _ax.scatter(
                    *_r["prompt"].T,
                    s=90,
                    c="yellow",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=5,
                )
                for _k, ((_x, _y), _l) in enumerate(
                    zip(_r["points"], _r["labels"]), start=1
                ):
                    _ax.scatter(
                        _x,
                        _y,
                        s=190,
                        c="limegreen" if _l == _POS else "red",
                        edgecolors="black",
                        linewidths=0.9,
                        zorder=6,
                    )
                    _ax.annotate(
                        str(_k),
                        (_x, _y),
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold",
                        zorder=7,
                    )
                _label += f"\nDice {_r['dice']:.3f} | HD95 {_r['hd95_mm']:.2f} mm"
            _ax.set_title(_label, fontsize=10)
            _ax.set_xlim(_lo[0] - _pad, _hi[0] + _pad)
            _ax.set_ylim(_hi[1] + _pad, _lo[1] - _pad)
            _ax.axis("off")
    _fig.tight_layout()
    save_figure(_fig, __file__, "mask_overlays")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## With 4 refinement points

    The same cases as above, with 8 points in total: S4M major/minor points + 4 refinement points (S4M's
    click simulator) and ellipse points + 4 furthest refinement points. Independent of the point selectors
    above. Yellow: the four prompt points; numbered dots: the refinement points in the order they were added,
    green for a positive point (inside the lesion), red for a negative one.
    """)
    return


@app.cell
def _(DATASET_DIR, cases, data, load_case, prediction, read_run):
    _sahzu = DATASET_DIR.parents[1] / "work_dir" / "sahzu"
    _s4m = read_run(_sahzu / "majmin" / "UltraS4M_8pts")
    _ellipse = read_run(_sahzu / "ellipse_axis_crossing" / "UltraS4M_furthest_corr_8pts")
    data_refined = {}
    for _case in cases:
        _, _gt, _, _px = load_case(_case)
        data_refined[_case] = dict(
            image=data[_case]["image"],
            gt=_gt,
            contour=data[_case]["contour"],
            s4m=prediction(_s4m[_case], _gt, _px),
            ellipse=prediction(_ellipse[_case], _gt, _px),
        )
    return (data_refined,)


@app.cell
def _(EmbeddingIndex, cases, data_refined, mo, np, plt, save_figure):
    _POS = EmbeddingIndex.POS.value
    _fig, _axes = plt.subplots(len(cases), 3, figsize=(13, 4.2 * len(cases)), squeeze=False)
    for _row, _case in zip(_axes, cases):
        _d = data_refined[_case]
        _contour = _d["contour"]
        _everything = np.vstack(
            [_contour]
            + [_d[k][f] for k in ("s4m", "ellipse") for f in ("prompt", "points")]
        )
        _lo, _hi = _everything.min(0), _everything.max(0)
        _pad = 0.2 * (_hi - _lo).max()
        for _ax, _key, _color, _title in zip(
            _row,
            (None, "s4m", "ellipse"),
            (None, "magenta", "cyan"),
            (
                "Ground truth",
                "S4M major/minor + 4 refinement points",
                "Ellipse + 4 refinement points (furthest)",
            ),
        ):
            _ax.imshow(_d["image"], cmap="gray")
            _ax.plot(*np.vstack([_contour, _contour[:1]]).T, color="lime", lw=1.5)
            if _key is None:
                _ax.set_title(f"{_case} | {_title}", fontsize=10)
            else:
                _r = _d[_key]
                _ax.contour(_r["mask"], levels=[0.5], colors=_color, linewidths=1.5)
                _ax.scatter(
                    *_r["prompt"].T,
                    s=90,
                    c="yellow",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=5,
                )
                for _k, ((_x, _y), _label) in enumerate(
                    zip(_r["points"], _r["labels"]), start=1
                ):
                    _ax.scatter(
                        _x,
                        _y,
                        s=190,
                        c="limegreen" if _label == _POS else "red",
                        edgecolors="black",
                        linewidths=0.9,
                        zorder=6,
                    )
                    _ax.annotate(
                        str(_k),
                        (_x, _y),
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold",
                        zorder=7,
                    )
                _ax.set_title(
                    f"{_case} | {_title}\nDice {_r['dice']:.3f} | HD95 {_r['hd95_mm']:.2f} mm",
                    fontsize=10,
                )
            _ax.set_xlim(_lo[0] - _pad, _hi[0] + _pad)
            _ax.set_ylim(_hi[1] + _pad, _lo[1] - _pad)
            _ax.axis("off")
    _fig.tight_layout()
    save_figure(_fig, __file__, "refined_8pts")
    mo.mpl.interactive(_fig)
    return


@app.cell
def _(EmbeddingIndex, cases, data_refined, mo, np, plt, save_figure):
    _POS = EmbeddingIndex.POS.value
    _fig, _axes = plt.subplots(len(cases), 4, figsize=(17, 4.2 * len(cases)), squeeze=False)
    for _row, _case in zip(_axes, cases):
        _d = data_refined[_case]
        _everything = np.vstack(
            [_d["contour"]]
            + [_d[k][f] for k in ("s4m", "ellipse") for f in ("prompt", "points")]
        )
        _lo, _hi = _everything.min(0), _everything.max(0)
        _pad = 0.2 * (_hi - _lo).max()
        for _ax, _key, _title in zip(
            _row,
            ("image", "gt", "s4m", "ellipse"),
            (
                "Image",
                "Ground truth",
                "S4M major/minor + 4 refinement points",
                "Ellipse + 4 refinement points (furthest)",
            ),
        ):
            _ax.imshow(_d["image"], cmap="gray")
            _label = f"{_case} | {_title}"
            if _key != "image":
                _mask = _d["gt"] if _key == "gt" else _d[_key]["mask"]
                _overlay = np.zeros((*_mask.shape, 4))
                _overlay[_mask > 0] = (1, 0, 0, 0.45)
                _ax.imshow(_overlay)
                _ax.contour(_mask > 0, levels=[0.5], colors="white", linewidths=2)
            if _key in ("s4m", "ellipse"):
                _r = _d[_key]
                _ax.scatter(
                    *_r["prompt"].T,
                    s=90,
                    c="yellow",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=5,
                )
                for _k, ((_x, _y), _l) in enumerate(
                    zip(_r["points"], _r["labels"]), start=1
                ):
                    _ax.scatter(
                        _x,
                        _y,
                        s=190,
                        c="limegreen" if _l == _POS else "red",
                        edgecolors="black",
                        linewidths=0.9,
                        zorder=6,
                    )
                    _ax.annotate(
                        str(_k),
                        (_x, _y),
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold",
                        zorder=7,
                    )
                _label += f"\nDice {_r['dice']:.3f} | HD95 {_r['hd95_mm']:.2f} mm"
            _ax.set_title(_label, fontsize=10)
            _ax.set_xlim(_lo[0] - _pad, _hi[0] + _pad)
            _ax.set_ylim(_hi[1] + _pad, _lo[1] - _pad)
            _ax.axis("off")
    _fig.tight_layout()
    save_figure(_fig, __file__, "refined_8pts_overlays")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Ellipse: 4 points vs 8 points (furthest refinement)

    Same cases as above. Reference image, reference segmentation, ellipse segmentation with the four
    prompt points, and ellipse segmentation with 8 points (four prompt points + 4 furthest refinement
    points). Independent of the point selectors above.
    """)
    return


@app.cell
def _(DATASET_DIR, cases, data, load_case, prediction, read_run):
    _ellipse = DATASET_DIR.parents[1] / "work_dir" / "sahzu" / "ellipse_axis_crossing"
    _e4 = read_run(_ellipse / "UltraS4M_4pts")
    _e8 = read_run(_ellipse / "UltraS4M_furthest_corr_8pts")
    data_ellipse = {}
    for _case in cases:
        _, _gt, _, _px = load_case(_case)
        data_ellipse[_case] = dict(
            image=data[_case]["image"],
            gt=_gt,
            contour=data[_case]["contour"],
            pixel_size=_px,
            e4=prediction(_e4[_case], _gt, _px),
            e8=prediction(_e8[_case], _gt, _px),
        )
    return (data_ellipse,)


@app.cell
def _(EmbeddingIndex, cases, data_ellipse, mo, np, plt, save_figure):
    _POS = EmbeddingIndex.POS.value
    _fig, _axes = plt.subplots(len(cases), 4, figsize=(17, 4.2 * len(cases)), squeeze=False)
    for _row, _case in zip(_axes, cases):
        _d = data_ellipse[_case]
        _everything = np.vstack(
            [_d["contour"]] + [_d[k][f] for k in ("e4", "e8") for f in ("prompt", "points")]
        )
        _lo, _hi = _everything.min(0), _everything.max(0)
        _pad = 0.2 * (_hi - _lo).max()
        for _ax, _key, _title in zip(
            _row,
            ("image", "gt", "e4", "e8"),
            ("Image", "Reference", "4 prompts", "8 prompts"),
        ):
            _ax.imshow(_d["image"], cmap="gray")
            if _case == cases[0]:
                _ax.set_title(_title, fontsize=26, fontweight="bold", pad=24)
            if _key != "image":
                _mask = _d["gt"] if _key == "gt" else _d[_key]["mask"]
                _overlay = np.zeros((*_mask.shape, 4))
                _overlay[_mask > 0] = (1, 0, 0, 0.45)
                _ax.imshow(_overlay)
                _ax.contour(_mask > 0, levels=[0.5], colors="white", linewidths=2)
            if _key in ("e4", "e8"):
                _r = _d[_key]
                _ax.scatter(
                    *_r["prompt"].T,
                    s=90,
                    c="yellow",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=5,
                )
                for _k, ((_x, _y), _l) in enumerate(
                    zip(_r["points"], _r["labels"]), start=1
                ):
                    _ax.scatter(
                        _x,
                        _y,
                        s=190,
                        c="limegreen" if _l == _POS else "red",
                        edgecolors="black",
                        linewidths=0.9,
                        zorder=6,
                    )
                    _ax.annotate(
                        str(_k),
                        (_x, _y),
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold",
                        zorder=7,
                    )
            _ax.set_xlim(_lo[0] - _pad, _hi[0] + _pad)
            _ax.set_ylim(_hi[1] + _pad, _lo[1] - _pad)
            # 5 mm scale bar, bottom right of the view
            _len = 5.0 / _d["pixel_size"]
            _margin = 0.05 * (_hi - _lo).max()
            _h, _w = _d["image"].shape
            _x1 = min(_hi[0] + _pad, _w) - _margin
            _y0 = min(_hi[1] + _pad, _h) - _margin
            _ax.plot(
                [_x1 - _len, _x1],
                [_y0, _y0],
                color="white",
                lw=4,
                solid_capstyle="butt",
                zorder=8,
            )
            _ax.annotate(
                "5 mm",
                (_x1 - _len / 2, _y0),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="white",
                fontsize=12,
                fontweight="bold",
                zorder=8,
            )
            _ax.axis("off")
    # _fig.set_facecolor("k")
    _fig.tight_layout()
    save_figure(_fig, __file__, "ellipse_4pts_vs_8pts_overlays")
    mo.mpl.interactive(_fig)
    return


if __name__ == "__main__":
    app.run()
