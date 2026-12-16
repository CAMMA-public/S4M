import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import os
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr
    from src.figure_export import save_figure

    return Path, np, os, pd, plt, save_figure, spearmanr


@app.cell
def _(Path):
    ROOT_DIR = Path(__file__).parents[1]
    SAMPLING_DIR = ROOT_DIR / "work_dir" / "sahzu_robustness" / "sampling"
    # the fixed crossing points, no widening and no dilation (the baseline rows of dice.csv)
    REFERENCE_DIR = ROOT_DIR / "work_dir" / "sahzu_robustness" / "sampling_reference"
    return REFERENCE_DIR, ROOT_DIR, SAMPLING_DIR


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sahzu: how robust is S4M to the size of the region the four prompt points are sampled from?

    S4M's own sampling around the ellipse axis crossings (`--poles ellipse-axis-crossing
    --pool-random`, `scripts/segment.py`): each point is a random pixel of a pool around the
    crossing. The pool is every boundary pixel within `tangent` pixels of the crossing, measured
    along the boundary (`--pole-lateral`, a half-width), dilated by a square kernel of side
    `normal` pixels (`--pole-erosion`, 1 = no dilation), so it extends across the boundary. S4M is
    run 10 times per pair with 4 points only (no corrections); run `R` uses seed `R`, hence other
    random points. A uniform half-width `w` has a std of `w/√3`: these are not the stds of the
    contour-walk sweep (`sahzu_robustness.py`). (`scripts/eval_sahzu_robustness.py`, all called from
    `run.sh`.)

    The reference is the fixed crossing points with no widening and no dilation: the rounded mean
    of the 2-3 boundary pixels of each crossing (no `--pole-lateral`, `--pole-erosion 1`, no
    `--pool-random`), the same points for every `(T, N)` pair: `work_dir/sahzu_robustness/sampling_reference`,
    a single run. `ΔDice` is the Dice of a sampled run minus the Dice of the reference run of the
    same case.
    """)
    return


@app.cell
def _(Path, SAMPLING_DIR, os, pd):
    CSV = Path(os.environ.get("ROBUSTNESS_CSV", SAMPLING_DIR / "dice.csv"))
    df = pd.read_csv(CSV)
    base = df[df.std_tangent == 0].set_index("case")[["dice", "iou"]]
    pert = df[df.std_tangent > 0].copy()
    pert["delta"] = pert.dice - pert.case.map(base.dice)
    pert["condition"] = pert.apply(
        lambda r: f"T{r.std_tangent:g} N{r.std_normal:g}", axis=1
    )
    # conditions ordered by tangent, then normal
    order = (
        pert[["std_tangent", "std_normal", "condition"]]
        .drop_duplicates()
        .sort_values(["std_tangent", "std_normal"])
        .condition.tolist()
    )
    tangents = sorted(pert.std_tangent.unique())
    normals = sorted(pert.std_normal.unique())
    print(
        f"{CSV}\n{len(base)} cases | tangent {[float(t) for t in tangents]} | "
        f"normal {[float(n) for n in normals]} | "
        f"{pert.groupby(['std_tangent', 'std_normal']).run.nunique().min()}+ runs per condition"
    )
    return base, normals, order, pert, tangents


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mean and variance of the Dice over the grid

    Right: the variance of a case's Dice over its 10 runs (each run uses other candidate
    points), averaged over the cases. There is no such variance without perturbation.
    """)
    return


@app.cell
def _(base, mo, normals, np, pert, plt, save_figure, tangents):
    def _grid(series):
        """(std normal x std tangent) grid of a series indexed by (normal, tangent)."""
        return series.unstack().loc[normals, tangents]


    # variance of the Dice of a case over the 10 runs (different candidate points each
    # run), averaged over cases: how much the prediction changes with the perturbation.
    # It is 0 without perturbation, where all runs use the same points.
    _within_var = (
        pert.groupby(["std_normal", "std_tangent", "case"])
        .dice.var()
        .groupby(["std_normal", "std_tangent"])
        .mean()
    )

    _panels = [
        (
            _grid(pert.groupby(["std_normal", "std_tangent"]).dice.mean()),
            "mean Dice" + f" (unperturbed: {base.dice.mean():.3f})",
            "viridis",
            "{:.3f}",
            False,
        ),
        (
            _grid(pert.groupby(["std_normal", "std_tangent"]).delta.mean()),
            "mean ΔDice vs unperturbed",
            "RdBu",
            "{:.3f}",
            True,
        ),
        (
            _grid(_within_var) * 1e3,
            "variance of Dice over runs\n(mean over cases, ×10⁻³)",
            "magma_r",
            "{:.2f}",
            False,
        ),
    ]
    _fig, _axes = plt.subplots(1, len(_panels), figsize=(5.6 * len(_panels), 4))
    for _ax, (_g, _title, _cmap, _fmt, _sym) in zip(_axes, _panels):
        _lim = np.abs(_g.to_numpy()).max() if _sym else None
        _im = _ax.imshow(
            _g, origin="lower", cmap=_cmap, vmin=-_lim if _sym else None, vmax=_lim
        )
        for (_i, _j), _v in np.ndenumerate(_g.to_numpy()):
            # white text on dark cells, black on light ones
            _r, _gr, _b, _ = _im.cmap(_im.norm(_v))
            _dark = 0.299 * _r + 0.587 * _gr + 0.114 * _b < 0.5
            _ax.text(
                _j,
                _i,
                _fmt.format(_v),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if _dark else "black",
            )
        _ax.set(
            xticks=range(len(tangents)),
            xticklabels=[f"{t:g}" for t in tangents],
            yticks=range(len(normals)),
            yticklabels=[f"{n:g}" for n in normals],
            xlabel="tangent half-width (px)",
            ylabel="normal kernel side (px)",
            title=_title,
        )
        _fig.colorbar(_im, ax=_ax, fraction=0.046)
    _fig.tight_layout()
    save_figure(_fig, __file__, "mean_and_variance_over_grid")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Per-case change of Dice

    One box per (tangent, normal) pair: the 179 cases, each averaged over its runs. Below 0 means the
    perturbed points give a worse segmentation than the unperturbed ones; dots are
    outliers.
    """)
    return


@app.cell
def _(mo, order, pert, plt, save_figure):
    _per_case = pert.groupby(["condition", "case"]).delta.mean().unstack(0)[order]
    _fig, _ax = plt.subplots(figsize=(13, 4.5))
    _ax.boxplot(
        [_per_case[c].dropna() for c in order],
        tick_labels=order,
        showmeans=True,
        flierprops=dict(
            marker="o", markersize=4, markerfacecolor="none", markeredgecolor="crimson"
        ),
        medianprops=dict(color="black"),
    )
    _ax.axhline(0, color="gray", ls="--")
    _ax.set(
        ylabel="ΔDice (mean over runs)",
        xlabel="T = tangent half-width, N = normal kernel side (px)",
    )
    _ax.tick_params(axis="x", labelrotation=45)
    _ax.grid(axis="y", alpha=0.3)
    _fig.tight_layout()
    save_figure(_fig, __file__, "per_case_change_of_dice")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Variability between runs

    Left: each point is the mean Dice over all cases of one run (10 runs per pair);
    its spread is how much the overall result depends on which candidates were drawn.
    Right: for each case, the std of its Dice over the runs; it measures how sensitive
    that case is to the exact position of the points.
    """)
    return


@app.cell
def _(base, mo, np, order, pert, plt, save_figure):
    _fig, _axes = plt.subplots(1, 2, figsize=(15, 4.5))
    _runs = pert.groupby(["condition", "run"]).dice.mean().unstack(0)[order]
    for _i, _c in enumerate(order):
        _axes[0].scatter(
            np.full(len(_runs), _i)
            + np.random.default_rng(0).uniform(-0.12, 0.12, len(_runs)),
            _runs[_c],
            s=18,
            color="steelblue",
        )
        _axes[0].hlines(_runs[_c].mean(), _i - 0.3, _i + 0.3, color="black")
    _axes[0].axhline(base.dice.mean(), color="crimson", ls="--", label="unperturbed")
    _axes[0].set(
        xticks=range(len(order)),
        ylabel="mean Dice of a run",
        title="Mean Dice of each run",
    )
    _axes[0].set_xticklabels(order, rotation=45)
    _axes[0].legend()

    _sd = pert.groupby(["condition", "case"]).dice.std().unstack(0)[order]
    _axes[1].boxplot(
        [_sd[c].dropna() for c in order],
        tick_labels=order,
        showmeans=True,
        flierprops=dict(
            marker="o", markersize=4, markerfacecolor="none", markeredgecolor="crimson"
        ),
        medianprops=dict(color="black"),
    )
    _axes[1].tick_params(axis="x", labelrotation=45)
    _axes[1].set(ylabel="std of Dice over runs", title="Per-case sensitivity")
    for _ax in _axes:
        _ax.grid(axis="y", alpha=0.3)
    _fig.tight_layout()
    save_figure(_fig, __file__, "variability_between_runs")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary table

    `drops > 0.05` is the share of (case, run) pairs whose Dice is more than 0.05 below the
    unperturbed Dice of that case.
    """)
    return


@app.cell
def _(base, order, pd, pert):
    _rows = {}
    for _c, _g in pert.groupby("condition"):
        _rows[_c] = {
            "mean Dice": _g.dice.mean(),
            "mean ΔDice": _g.delta.mean(),
            "median ΔDice": _g.delta.median(),
            "drops > 0.05 (%)": 100 * (_g.delta < -0.05).mean(),
            "drops > 0.10 (%)": 100 * (_g.delta < -0.10).mean(),
            "median std over runs": _g.groupby("case").dice.std().median(),
        }
    summary = pd.DataFrame(_rows).T.loc[order]
    summary.loc["unperturbed"] = [base.dice.mean(), 0.0, 0.0, 0.0, 0.0, 0.0]
    summary.round(4)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cases that suffer most from the strongest perturbation (largest tangent, then normal)
    """)
    return


@app.cell
def _(base, order, pert):
    _worst = order[-1]  # largest tangent, then largest normal std
    _g = pert[pert.condition == _worst].groupby("case")
    cases = _g.agg(
        mean_dice=("dice", "mean"),
        min_dice=("dice", "min"),
        mean_delta=("delta", "mean"),
    )
    cases["unperturbed_dice"] = base.dice.reindex(cases.index)
    print("condition:", _worst)
    cases.sort_values("mean_delta").head(10).round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Perturbation distance vs Dice

    The perturbation distance of a (case, run) pair is the mean Euclidean distance between
    its four sampled prompt points (recorded in the run's `predictions.pkl`) and the four crossing
    points of the ellipse axes with the lesion boundary (converted to mm with the case's
    `pixel_size_mm` in the figure). A crossing point is the fixed prompt with no widening and no
    dilation (no `--pole-lateral`, `--pole-erosion 1`, no `--pool-random`): the rounded mean of the
    2-3 boundary pixels of the crossing, on the outer edge. It is the same point for every `(T, N)`
    pair, and it is computed here from the ground truth with S4M's own transforms (`GetEdgeMask`,
    `GetEllipseAxisCrossingPoles`). The sampling regions are rebuilt the same way with the pair's
    `T` and `N`, and every recorded point is checked to be one of its region's candidates. Points
    are mapped as the pipeline maps a drawn pixel before the model (to an integer of the 1024
    frame, recorded back in original pixels, about 0.3 px off the pixel grid), so the crossing
    points are in the frame of the recorded points. They are checked to be the prompts the
    reference run recorded, so distance 0 is exactly the reference prompt of ΔDice. Hexagons count the (case, run) pairs (log colour scale, all pairs of the
    grid together); the line is the median in bins of equal count, with the inter-quartile range as
    a band. Both panels show ΔDice vs the reference run of the same case, which removes the
    difference in difficulty between cases; left against the mean displacement of the four
    points from the crossing points, right against the largest one.
    """)
    return


@app.cell
def _(Path, REFERENCE_DIR, ROOT_DIR, SAMPLING_DIR, np, pd, pert):
    import json
    import pickle
    import re

    from mmdet.structures.mask import BitmapMasks

    from S4M.datasets.transforms.prompt import GetEdgeMask
    from src.ellipse_poles import GetEllipseAxisCrossingPoles
    from src.polygons import polygon_from_delin, rasterize_polygon

    _case_re = re.compile(r"(AVI|DCM)-\d{3}")
    _dataset = ROOT_DIR / "datasets" / "sahzu_dataset"
    _delin = {}
    for _case in pert.case.unique():
        with open(_dataset / f"{_case}_lesion_delin.json") as _f:
            _delin[_case] = json.load(_f)


    def _points(pkl):
        """{case: ((4, 2) recorded prompt points (x, y), original image shape)}."""
        with open(pkl, "rb") as _f:
            return {
                _case_re.search(Path(_p["img_path"]).name).group(0): (
                    _p["prompt_points"][0],
                    _p["ori_shape"],
                )
                for _p in pickle.load(_f)
            }


    def _regions(case, shape, tangent, normal):
        """Boolean (4, H, W) sampling regions of the four poles for the pair (T, N), as S4M's
        test pipeline builds them: on the ground truth at the original resolution (the masks are
        loaded after the resize), outer edge, as scripts/segment.py for axis-crossing poles.
        tangent None is no --pole-lateral (the 2-3 boundary pixels of the crossing)."""
        _gt = rasterize_polygon(polygon_from_delin(_delin[case]), *shape).astype(np.uint8)
        _r = dict(
            gt_masks=BitmapMasks(_gt[None], *shape),
            img=np.zeros(shape),
            scale_factor=(1.0, 1.0),
        )
        _r = GetEdgeMask(edge_type="outer").transform(_r)
        _r = GetEllipseAxisCrossingPoles(
            edge_key="edge_masks_outer",
            pole_erosion=int(normal),
            lateral_px=None if tangent is None else int(tangent),
            average_pool=False,
            test=True,
        ).transform(_r)
        return np.stack([_m > 0 for _m in _r["anatomical_pole_area"][0]])


    def _as_recorded(xy, shape):
        """Pixels (x, y) of the original image as predictions.pkl records them once drawn: the
        pipeline keeps the drawn pixel in an integer array, so the model gets floor(x * s + 0.5)
        in the resized frame (s: mmdet's Resize to 1024, keep_ratio), recorded as (that - 0.5) / s."""
        _h, _w = shape
        _k = 1024 / max(_h, _w)
        _s = np.array([int(_w * _k + 0.5) / _w, int(_h * _k + 0.5) / _h])
        return (np.floor(xy * _s + 0.5) - 0.5) / _s


    def _crossing(case, shape):
        """(4, 2) crossing points (x, y) of the ellipse axes with the boundary, as recorded: the
        fixed prompts with no widening and no dilation (no --pole-lateral, --pole-erosion 1, no
        --pool-random), i.e. the rounded mean of the 2-3 crossing pixels (AxisCrossingMixin)."""
        return np.stack(
            [
                _as_recorded(np.round(np.argwhere(_m)[:, ::-1].mean(0)), shape)
                for _m in _regions(case, shape, None, 1)
            ]
        )


    _anchor = {}  # case -> crossing points, shared by every (T, N) and run
    _rows = []
    _n_outside = 0
    for (_t, _n), _runs in pert.groupby(["std_tangent", "std_normal"]).run:
        _cond_dir = SAMPLING_DIR / f"tangent{_t:g}_normal{_n:g}"
        _used = {
            _run: _points(_cond_dir / f"run{_run}" / "predictions.pkl")
            for _run in _runs.unique()
        }
        for _case in pert.case.unique():
            # the regions are deterministic: built once per (case, T, N), shared by the runs
            _shape = next(iter(_used.values()))[_case][1]
            # candidates of each pole in the frame of the recorded points
            _cands = [
                _as_recorded(np.argwhere(_m)[:, ::-1], _shape)
                for _m in _regions(_case, _shape, _t, _n)
            ]
            if _case not in _anchor:
                _anchor[_case] = _crossing(_case, _shape)
            for _run, _by_case in _used.items():
                _pts = _by_case[_case][0]
                # each recorded point must be one of its region's candidates (up to float32
                # rounding; candidates are > 0.5 px apart)
                _n_outside += sum(
                    np.abs(_c - _p).max(1).min() > 1e-2 for _c, _p in zip(_cands, _pts)
                )
                _d = np.linalg.norm(_pts - _anchor[_case], axis=1)
                _rows.append((_t, _n, _run, _case, _d.mean(), _d.max()))
    assert _n_outside == 0, f"{_n_outside} recorded points outside their sampling region"
    # the crossing points are the prompts of the reference run (the ΔDice baseline)
    _reference = _points(REFERENCE_DIR / "predictions.pkl")
    _off = max(np.abs(_reference[_c][0] - _a).max() for _c, _a in _anchor.items())
    assert _off < 1e-2, (
        f"crossing points up to {_off:.3f} px from the reference run's prompts"
    )
    distances = pd.DataFrame(
        _rows,
        columns=[
            "std_tangent",
            "std_normal",
            "run",
            "case",
            "distance",
            "distance_max",
        ],
    )
    _pixel_size = {_case: _d["pixel_size_mm"] for _case, _d in _delin.items()}
    distances["distance_mm"] = distances.distance * distances.case.map(_pixel_size)
    distances["distance_max_mm"] = distances.distance_max * distances.case.map(_pixel_size)
    pert_dist = pert.merge(distances, on=["std_tangent", "std_normal", "run", "case"])
    assert len(pert_dist) == len(pert), "perturbation distance missing for some runs"
    return (pert_dist,)


@app.cell
def _(mo, np, pert_dist, plt, save_figure):
    # left: ΔDice vs the mean distance of the 4 prompts to the axis crossings; right: the largest
    _panels = [
        ("distance_mm", "Mean distance to the axis crossing [mm]"),
        ("distance_max_mm", "Max distance to the axis crossing [mm]"),
    ]
    # axis limits (min, max) shared by both panels, None for automatic: x in mm, y in ΔDice (%pt).
    # The hexagon grid spans these limits, so pairs outside them are not counted.
    _XLIM = [0.5, 5]
    _YLIM = [-60, 15]
    _delta_pt = 100 * pert_dist.delta  # ΔDice in percentage points
    # automatic x range: set by the max distance (the sparse far tail is cut)
    _xlim = _XLIM or (0, np.ceil(pert_dist.distance_max_mm.quantile(0.995) * 2) / 2)
    _ylim = _YLIM or (_delta_pt.min(), _delta_pt.max())
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3), sharex=True, sharey=True)
    for _ax, (_xcol, _xlabel) in zip(_axes, _panels):
        _x = pert_dist[_xcol]
        _edges = np.quantile(_x, np.linspace(0, 1, 21))
        _bin = np.clip(np.digitize(_x, _edges[1:-1]), 0, len(_edges) - 2)
        _hb = _ax.hexbin(
            _x,
            _delta_pt,
            gridsize=50,
            bins="log",
            cmap="inferno",
            mincnt=1,
            extent=(*_xlim, *_ylim),
        )
        _g = pert_dist.groupby(_bin)
        _xm = _g[_xcol].median()
        _q = _delta_pt.groupby(_bin).quantile([0.25, 0.5, 0.75]).unstack()
        _ax.fill_between(_xm, _q[0.25], _q[0.75], color="white", alpha=0.35)
        _ax.plot(_xm, _q[0.5], color="crimson", lw=2, label="median")
        _ax.axhline(0, color="gray", ls="--")
        _ax.set(xlabel=_xlabel, xlim=_xlim, ylim=_ylim, ylabel="ΔDice (%pt)")
        _fig.colorbar(_hb, ax=_ax, fraction=0.046, label="counts")
        _ax.legend(loc="lower right")
    _fig.tight_layout()
    save_figure(_fig, __file__, "perturbation_distance_vs_dice", dpi=500)
    mo.mpl.interactive(_fig)
    return


@app.cell
def _():
    return


@app.cell
def _(mo, pert_dist, spearmanr):
    _rho_dice = spearmanr(pert_dist.distance_mm, pert_dist.dice)[0]
    _rho_delta = spearmanr(pert_dist.distance_mm, pert_dist.delta)[0]
    mo.md(
        f"Spearman ρ between the distance to the axis crossings and the Dice: **{_rho_dice:.2f}**; "
        f"and the ΔDice vs the reference run: **{_rho_delta:.2f}**."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Spearman ρ and Dice at a perturbation distance of 2 mm

    The distance is the mean distance of the four points to the axis crossings, as in the
    figure above. The distances are sampled, not chosen, so there is no run at exactly 2 mm. The Dice "at 2 mm"
    is estimated from the (case, run) pairs whose distance lies in a window around 2 mm
    (`2 ± HALF_WIDTH`). With a window the estimate is biased by the slope of Dice vs distance
    inside it, so a local-linear fit of Dice on distance in the same window, evaluated at 2 mm,
    is reported next to the window mean and median. Only interpolation is accepted: the
    local-linear value is computed only if the window holds pairs on both sides of 2 mm (else nan),
    so it is never extrapolated. Distances are in mm (the case's `pixel_size_mm`), as in the figure.

    The pairs are not independent (the 10 runs and the 12 conditions of a case share the case), so
    the 95% CI is a percentile bootstrap that resamples **cases** (all their pairs together).
    Mean, median and CI of ρ are taken over the bootstrap distribution; the 'point' column is the
    estimate on the original data.
    """)
    return


@app.cell
def _(np, pd, pert_dist):
    from scipy.stats import rankdata

    HALF_WIDTH = 0.1  # mm, window around the target distance
    TARGET = 2.0  # mm
    N_BOOT = 2000

    _by_case = {
        _c: (_g.distance_mm.to_numpy(), _g.dice.to_numpy(), _g.delta.to_numpy())
        for _c, _g in pert_dist.groupby("case")
    }
    _cases = list(_by_case)


    def _spearman(x, y):
        return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


    def _stats(d, dice, delta):
        """Spearman of Dice and ΔDice vs distance, Dice near TARGET (window mean, median, local-linear)."""
        _m = np.abs(d - TARGET) <= HALF_WIDTH
        _out = {
            "ρ (Dice)": _spearman(d, dice),
            "ρ (ΔDice)": _spearman(d, delta),
            "Dice, window mean": dice[_m].mean() if _m.any() else np.nan,
            "Dice, window median": np.median(dice[_m]) if _m.any() else np.nan,
            "ΔDice, window mean": delta[_m].mean() if _m.any() else np.nan,
        }
        # interpolation only: need pairs on both sides of the target
        if _m.sum() > 2 and (d[_m] < TARGET).any() and (d[_m] > TARGET).any():
            _slope, _icpt = np.polyfit(d[_m] - TARGET, dice[_m], 1)
            _out["Dice, local-linear"] = _icpt
        else:
            _out["Dice, local-linear"] = np.nan
        return _out


    def _stack(cases):
        return [np.concatenate([_by_case[_c][_i] for _c in cases]) for _i in range(3)]


    _point = _stats(*_stack(_cases))
    _rng = np.random.default_rng(0)
    _boot = pd.DataFrame(
        [_stats(*_stack(_rng.choice(_cases, len(_cases)))) for _ in range(N_BOOT)]
    )
    _n_win = int((np.abs(pert_dist.distance_mm - TARGET) <= HALF_WIDTH).sum())
    _n_cases_win = pert_dist[
        np.abs(pert_dist.distance_mm - TARGET) <= HALF_WIDTH
    ].case.nunique()

    distance_stats = pd.DataFrame(
        {
            "point": pd.Series(_point),
            "boot mean": _boot.mean(),
            "boot median": _boot.median(),
            "CI 2.5%": _boot.quantile(0.025),
            "CI 97.5%": _boot.quantile(0.975),
        }
    )
    print(
        f"distance range {pert_dist.distance_mm.min():.2f}-{pert_dist.distance_mm.max():.2f} mm "
        f"(median {pert_dist.distance_mm.median():.2f}) | window {TARGET:g} ± {HALF_WIDTH:g} mm: "
        f"{_n_win} (case, run) pairs from {_n_cases_win} cases | {N_BOOT} case-bootstrap resamples"
    )
    distance_stats.round(3)
    return


if __name__ == "__main__":
    app.run()
