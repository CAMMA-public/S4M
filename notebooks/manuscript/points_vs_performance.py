import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import pickle
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image
    from pycocotools import mask as mask_utils

    from src.figure_export import save_figure
    from src.metrics import dice_iou, hd95

    return (
        Image,
        Path,
        dice_iou,
        hd95,
        mask_utils,
        np,
        pd,
        pickle,
        plt,
        save_figure,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # BUSBRA (fold 1): performance vs number of prompt points

    IoU, Dice and relative HD95 (HD95 in pixels divided by the equivalent diameter
    $\sqrt{4A/\pi}$ of the ground truth) for 4 to 8 points, i.e. 4 prompt points plus 0 to 4 corrective
    points, for three prompt strategies:

    - S4M major/minor points, corrective points from S4M's click simulator (random, one run);
    - ellipse points (`ellipse_axis_crossing`), furthest-point-sampled corrective points;
    - extreme points, corrective points from S4M's click simulator (random, one run).

    Mean over cases with a 95% percentile bootstrap CI.
    """)
    return


@app.cell
def _(Image, Path, dice_iou, hd95, mask_utils, np, pd, pickle):
    ROOT_DIR = Path(__file__).parents[2]
    OUTPUTS = ROOT_DIR / "work_dir/busbra_fold1"
    MASKS = ROOT_DIR / "datasets/BUSBRA/Masks"
    RUNS = {
        "PCA Prompts": lambda n: f"majmin/UltraS4M_{n}pts",
        "Ellipse Prompts, furthest refinement": lambda n: (
            "ellipse_axis_crossing/UltraS4M_4pts"
            if n == 4
            else f"ellipse_axis_crossing/UltraS4M_furthest_corr_{n}pts"
        ),
        "Extreme Prompts": lambda n: f"extreme/UltraS4M_{n}pts",
    }


    def evaluate(pkl):
        "DataFrame (iou, dice, hd95_rel) indexed by case id for one predictions.pkl."
        with open(pkl, "rb") as _f:
            _preds = pickle.load(_f)
        _rows = {}
        for _p in _preds:
            _case = Path(_p["img_path"]).stem
            _gt = (
                np.asarray(Image.open(MASKS / f"mask_{_case.removeprefix('bus_')}.png")) > 0
            )
            _pred = (
                mask_utils.decode(_p["masks"][0]).astype(bool)
                if len(_p["masks"])
                else _gt & False
            )
            _dice, _iou = dice_iou(_gt, _pred)
            _d_eq = np.sqrt(4 * _gt.sum() / np.pi)
            _rows[_case] = (_iou, _dice, hd95(_gt, _pred) / _d_eq)
        return pd.DataFrame(_rows, index=["iou", "dice", "hd95_rel"]).T.sort_index()


    results = {
        _name: {_n: evaluate(OUTPUTS / _run(_n) / "predictions.pkl") for _n in range(4, 9)}
        for _name, _run in RUNS.items()
    }
    return ROOT_DIR, results


@app.cell
def _(np, plt):
    from src.dynamic_refinement import TAU, THR, rule4


    def simulated_refinement(runs, tau=TAU, thr=THR):
        """Simulated user refinement (rule 4, `src.dynamic_refinement.rule4`) from the prefix runs
        {n_points: DataFrame(iou, dice, hd95_rel)}: a corrective point is added only if the case's
        current Dice is below `thr` and the point raises it by more than `tau`; the first rejected
        point stops the case, so every metric is that of the prefix run with the accepted points.
        The ground-truth Dice is the oracle, so this is an upper bound. Returns (DataFrame of the
        same columns, points used per case)."""
        refined, points = rule4(runs, tau, thr)
        return refined, points.to_numpy()


    def plot_points_vs_performance(
        results, styles, hd95_metric=("hd95_rel", "HD95 / $d_{eq}$")
    ):
        """IoU, Dice and relative HD95 against the number of points (mean and 95% bootstrap CI over
        cases) for each run of `results` in `styles` (Dice, IoU, then `hd95_metric` = (column, label)), plus the simulated user refinement of the
        ellipse points with furthest corrective points as one point, with CIs on the metric and on
        the mean number of points (same bootstrap resamples)."""
        metrics = [
            ("dice", "DSC (%)", 100),
            ("iou", "IoU (%)", 100),
            (*hd95_metric, 1),
        ]
        ns = list(range(4, 9))
        refined, points = simulated_refinement(
            results["Ellipse Prompts, furthest refinement"]
        )
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, (metric, label, scale) in zip(axes, metrics):
            for name, (color, marker) in styles.items():
                mean, lo, hi = [], [], []
                for n in ns:
                    x = results[name][n][metric].dropna().to_numpy() * scale
                    rng = np.random.default_rng(0)
                    boot = x[rng.integers(0, len(x), (2000, len(x)))].mean(axis=1)
                    mean.append(x.mean())
                    lo.append(np.percentile(boot, 2.5))
                    hi.append(np.percentile(boot, 97.5))
                ax.plot(ns, mean, marker=marker, color=color, label=name)
                ax.fill_between(ns, lo, hi, color=color, alpha=0.2)
            x = refined[metric].to_numpy() * scale
            idx = np.random.default_rng(0).integers(0, len(x), (2000, len(x)))
            y_ci = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
            p_ci = np.percentile(points[idx].mean(axis=1), [2.5, 97.5])
            ax.errorbar(
                points.mean(),
                x.mean(),
                xerr=[[points.mean() - p_ci[0]], [p_ci[1] - points.mean()]],
                yerr=[[x.mean() - y_ci[0]], [y_ci[1] - x.mean()]],
                fmt=".",
                color="black",
                markersize=1,
                capsize=3,
                zorder=5,
                label="Ellipse Prompts, simulated refinement",
            )
            ax.set_xticks(ns)
            ax.set_xlabel("Number of prompt points", fontsize=13)
            ax.set_ylabel(label, fontsize=13)
            ax.tick_params(labelsize=12)
            ax.grid(axis="y", alpha=0.5)
        handles, labels = axes[0].get_legend_handles_labels()
        # legend on top: one line if it fits the figure width, otherwise two lines
        renderer = fig.canvas.get_renderer()
        for ncol in (len(handles), -(-len(handles) // 2)):
            legend = fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 1),
                ncol=ncol,
                frameon=False,
                fontsize=13,
                columnspacing=1.2,
                handletextpad=0.4,
            )
            if legend.get_window_extent(renderer).width <= fig.bbox.width:
                break
            legend.remove()
        legend_h = legend.get_window_extent(renderer).height / fig.bbox.height
        fig.tight_layout(rect=(0, 0, 1, 1 - legend_h))
        return fig

    return (plot_points_vs_performance,)


@app.cell
def _(mo, plot_points_vs_performance, results, save_figure):
    _styles = {
        "PCA Prompts": ("tab:blue", "o"),
        "Ellipse Prompts, furthest refinement": ("tab:red", "D"),
        "Extreme Prompts": ("tab:orange", "*"),
    }
    _fig = plot_points_vs_performance(results, _styles)
    save_figure(_fig, __file__, "busbra")
    mo.mpl.interactive(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # SAHZU (B-mode): performance vs number of prompt points

    Same as above on SAHZU, with the ellipse points shown with both kinds of corrective points
    (furthest-point-sampled and S4M's click simulator, random, one run). The ground truth is the
    rasterized delineation.
    """)
    return


@app.cell
def _(Path, ROOT_DIR, dice_iou, hd95, mask_utils, np, pd, pickle):
    import json
    import re

    from src.polygons import polygon_from_delin, rasterize_polygon

    SAHZU_OUTPUTS = ROOT_DIR / "work_dir/sahzu"
    SAHZU_DATASET = ROOT_DIR / "datasets/sahzu_dataset"
    SAHZU_RUNS = {
        "PCA Prompts": lambda n: f"majmin/UltraS4M_{n}pts",
        "Ellipse Prompts, random refinement": lambda n: (
            "ellipse_axis_crossing/UltraS4M_4pts"
            if n == 4
            else f"ellipse_axis_crossing/UltraS4M_s4m_corr_{n}pts"
        ),
        "Ellipse Prompts, furthest refinement": lambda n: (
            "ellipse_axis_crossing/UltraS4M_4pts"
            if n == 4
            else f"ellipse_axis_crossing/UltraS4M_furthest_corr_{n}pts"
        ),
        "Extreme Prompts": lambda n: f"extreme/UltraS4M_{n}pts",
    }


    def evaluate_sahzu(pkl):
        "DataFrame (iou, dice, hd95_rel, hd95_mm) indexed by case id for one predictions.pkl."
        with open(pkl, "rb") as _f:
            _preds = pickle.load(_f)
        _rows = {}
        for _p in _preds:
            _case = re.search(r"(AVI|DCM)-\d{3}", Path(_p["img_path"]).name).group(0)
            with open(SAHZU_DATASET / f"{_case}_lesion_delin.json") as _f:
                _delin = json.load(_f)
            _gt = rasterize_polygon(polygon_from_delin(_delin), *_p["ori_shape"])
            _pred = (
                mask_utils.decode(_p["masks"][0]).astype(bool)
                if len(_p["masks"])
                else _gt & False
            )
            _dice, _iou = dice_iou(_gt, _pred)
            _d_eq = np.sqrt(4 * _gt.sum() / np.pi)
            _rows[_case] = (
                _iou,
                _dice,
                hd95(_gt, _pred) / _d_eq,
                hd95(_gt, _pred, spacing=_delin["pixel_size_mm"]),
            )
        return pd.DataFrame(
            _rows, index=["iou", "dice", "hd95_rel", "hd95_mm"]
        ).T.sort_index()


    sahzu_results = {
        _name: {
            _n: evaluate_sahzu(SAHZU_OUTPUTS / _run(_n) / "predictions.pkl")
            for _n in range(4, 9)
        }
        for _name, _run in SAHZU_RUNS.items()
    }
    return (sahzu_results,)


@app.cell
def _(mo, plot_points_vs_performance, sahzu_results, save_figure):
    _styles = {
        "PCA Prompts": ("tab:blue", "o"),
        "Ellipse Prompts, random refinement": ("tab:green", "s"),
        "Ellipse Prompts, furthest refinement": ("tab:red", "D"),
        "Extreme Prompts": ("tab:orange", "*"),
    }
    _fig = plot_points_vs_performance(sahzu_results, _styles, ("hd95_mm", "HD95 [mm]"))
    save_figure(_fig, __file__, "sahzu", dpi=500)
    mo.mpl.interactive(_fig)
    return


if __name__ == "__main__":
    app.run()
