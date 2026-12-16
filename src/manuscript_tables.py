"""Shared code of the manuscript table notebooks (notebooks/manuscript/tables_*.py): per-case
evaluation of the stored runs, bootstrap CIs, tests, and LaTeX tables.

A `Table` holds the cells as LaTeX; `Table.tex()` is the content of the .tex file (only the
tabular, needs booktabs; caption, label and note are `%` comments on top, to be copied into
the table environment of the document) and `Table.display()` a plain-text DataFrame for
reviewing it in a notebook.
"""

import json
import pickle
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils
from scipy import stats
from src.clf_evaluation import (
    CLASSIFICATION_FEATURES,
    birads_ordinal,
    case_group,
    monte_carlo_cross_validate,
    paired_difference_test,
    roc_curve_from_scores,
    summarize,
)
from src.lesion_complexity import lesion_complexity
from src.metrics import dice_iou, hd95
from src.polygons import polygon_from_delin, rasterize_polygon

TABLES_DIR = Path(__file__).parents[1] / "outputs" / "tables"

SAHZU_CASE = re.compile(r"(AVI|DCM)-\d{3}")


# --- per-case Dice / IoU ---------------------------------------------------------------
def evaluate(pkl, case_of, gt_of, pixel_size_of=None):
    """DataFrame (dice, iou, hd95 in pixels, hd95_mm, hd95_rel) indexed by case id for one
    predictions.pkl. hd95_mm is nan when there is no pixel size. hd95_rel is the HD95 in
    pixels divided by the equivalent diameter sqrt(4 A / pi) of the ground-truth mask."""
    with open(pkl, "rb") as f:
        preds = pickle.load(f)
    rows = {}
    for p in preds:
        case = case_of(p["img_path"])
        gt = gt_of(case, p["ori_shape"])
        pred = (
            mask_utils.decode(p["masks"][0]).astype(bool)
            if len(p["masks"])
            else gt & False
        )
        hd95_mm = (
            hd95(gt, pred, spacing=pixel_size_of(case)) if pixel_size_of else np.nan
        )
        hd95_px = hd95(gt, pred)
        d_eq = np.sqrt(4 * gt.sum() / np.pi)
        rows[case] = (
            *dice_iou(gt, pred),
            hd95_px,
            hd95_mm,
            hd95_px / d_eq if d_eq > 0 else np.nan,
        )
    return pd.DataFrame(
        rows, index=["dice", "iou", "hd95", "hd95_mm", "hd95_rel"]
    ).T.sort_index()


def convexity_defects(pkl, case_of, gt_of):
    """Series (indexed by case id) of the convexity defect of the ground-truth masks of the
    cases of one predictions.pkl; cases without a usable contour are left out."""
    with open(pkl, "rb") as f:
        preds = pickle.load(f)
    values = {}
    for p in preds:
        case = case_of(p["img_path"])
        complexity = lesion_complexity(gt_of(case, p["ori_shape"]))
        if complexity is not None:
            values[case] = complexity["convexity_defect"]
    return pd.Series(values).sort_index()


def sahzu_helpers(datasets):
    root = Path(datasets) / "sahzu_dataset"

    def gt_of(case, shape):
        with open(root / f"{case}_lesion_delin.json") as f:
            return rasterize_polygon(polygon_from_delin(json.load(f)), *shape)

    def pixel_size_of(case):
        with open(root / f"{case}_lesion_delin.json") as f:
            return json.load(f)["pixel_size_mm"]

    return (
        (lambda path: SAHZU_CASE.search(Path(path).name).group(0)),
        gt_of,
        pixel_size_of,
    )


def busbra_helpers(datasets):
    from PIL import Image

    root = Path(datasets) / "BUSBRA"

    def gt_of(case, shape):
        return (
            np.asarray(
                Image.open(root / "Masks" / f"mask_{case.removeprefix('bus_')}.png")
            )
            > 0
        )

    return (lambda path: Path(path).stem), gt_of


def rule4(runs, tau, thr):
    """runs: {n_points: DataFrame(dice, iou, hd95, hd95_mm, hd95_rel)} for 4..max points.
    Returns (DataFrame of the same columns, points used per case)."""
    ns = sorted(runs)
    current = {m: runs[ns[0]][m].copy() for m in runs[ns[0]].columns}
    points = pd.Series(float(ns[0]), index=current["dice"].index)
    for prev, n in zip(ns[:-1], ns[1:]):
        gain = {m: runs[n][m] - runs[prev][m] for m in current}
        ok = (current["dice"] < thr) & (gain["dice"] > tau)
        for m in current:
            moved = current[m] + gain[m].where(ok, 0.0)
            current[m] = (
                np.minimum(moved, 1.0)
                if m in ("dice", "iou")
                else np.maximum(moved, 0.0)
            )
        points = points + ok
    return pd.DataFrame(current), points


# --- statistics ------------------------------------------------------------------------
def bootstrap_ci(x, seed, n_boot):
    """95% percentile bootstrap CI of the mean (cases with a nan are left out). Every call
    uses its own generator, so a CI does not depend on which other CIs are computed."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def bootstrap_diff_ci(a, b, seed, n_boot, paired):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if paired:
        return bootstrap_ci(a - b, seed, n_boot)
    rng = np.random.default_rng(seed)
    ma = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), (n_boot, len(b)))].mean(axis=1)
    return np.percentile(ma - mb, [2.5, 97.5])


def cliffs_delta(x, y):
    """Cliff's delta, P(x > y) - P(x < y) in [-1, 1] (effect size matching Mann-Whitney U)."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def rank_biserial(x, y):
    """Matched-pairs rank-biserial correlation in [-1, 1] (effect size matching the Wilcoxon
    signed-rank test): (W+ - W-) / (W+ + W-), zero differences dropped as in the test."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0]
    ranks = stats.rankdata(np.abs(d))
    return (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


# --- latex -----------------------------------------------------------------------------
def fmt_pct(mean, ci):
    return f"{100 * mean:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def fmt_px(mean, ci):
    return f"{mean:.1f} [{ci[0]:.1f}, {ci[1]:.1f}]"


def fmt_mm(mean, ci):
    return f"{mean:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def fmt_ratio(mean, ci):
    return f"{mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# --- shape-feature classification -------------------------------------------------------
CLASSIFICATION_RUNS = [
    ("BUSBRA", "S4M ellipse (refined)", "busbra_shape_features.csv"),
    ("BUSBRA", "ellipse (4 points)", "busbra_axiscross4_shape_features.csv"),
    ("BUSBRA", "Ground truth", "busbra_gt_shape_features.csv"),
    ("SAHZU", "ellipse (4 points)", "sahzu_ellipse_4pts_shape_features.csv"),
    ("SAHZU", "ellipse (cond refined)", "sahzu_ellipse_cond_refin_shape_features.csv"),
    (
        "SAHZU",
        "ellipse + 4 refinement points (furthest)",
        "sahzu_ellipse_furthest_8pts_shape_features.csv",
    ),
    ("SAHZU", "Ground truth", "sahzu_gt_shape_features.csv"),
]


def classification(datasets, dataset, classifier, n_splits, test_fraction, clf_seed):
    """Monte Carlo CV of the shape-feature classifier, as in the classification notebook (same
    splits for every csv of a dataset, features CLASSIFICATION_FEATURES, SAHZU without the
    phyllodes tumor). Returns {segmentation: (DataFrame, per-split metrics, test/train ratio)}."""
    out = {}
    for name, segmentation, csv in CLASSIFICATION_RUNS:
        if name != dataset:
            continue
        df = pd.read_csv(Path(datasets) / csv)
        if dataset == "SAHZU":
            df = df[df["Histology"] != "phyllodes tumor"].reset_index(drop=True)
        res, ratio = monte_carlo_cross_validate(
            df[CLASSIFICATION_FEATURES + ["ID", "Pathology"]],
            classifier,
            n_splits,
            test_fraction,
            clf_seed,
        )
        out[segmentation] = (df, res, ratio)
    return out


def youden_threshold(y, score):
    """Score threshold (positive when score >= threshold) with the highest Youden's index
    sensitivity + specificity - 1; the lowest such threshold on ties."""
    thresholds = np.unique(score)
    j = [
        ((score >= t) & y).sum() / y.sum() + ((score < t) & ~y).sum() / (~y).sum() - 1
        for t in thresholds
    ]
    return thresholds[int(np.argmax(j))]


def birads_performance(df, n_boot, seed):
    """ROC AUC (sweeping the BI-RADS ordinal score, no classifier), sensitivity and specificity
    at the BI-RADS threshold of highest Youden's index, with 95% percentile bootstrap CIs. The
    bootstrap resamples patients (the left/right images of a BUSBRA case stay together) and
    chooses the threshold again in every resample. Returns ({metric: (value, ci)}, n cases,
    BI-RADS label of the threshold)."""
    df = df.assign(score=birads_ordinal(df["BIRADS"])).dropna(subset=["score"])
    y = (df["Pathology"] == "malignant").to_numpy()
    score = df["score"].to_numpy()
    groups = case_group(df["ID"]).to_numpy()
    members = [np.flatnonzero(groups == g) for g in pd.unique(groups)]

    def metrics(idx):
        threshold = youden_threshold(y[idx], score[idx])
        positive = score[idx] >= threshold
        return (
            roc_curve_from_scores(y[idx], score[idx])[3],
            (positive & y[idx]).sum() / y[idx].sum(),
            (~positive & ~y[idx]).sum() / (~y[idx]).sum(),
            threshold,
        )

    rng = np.random.default_rng(seed)
    boot = np.array(
        [
            metrics(
                np.concatenate(
                    [members[i] for i in rng.integers(0, len(members), len(members))]
                )
            )
            for _ in range(n_boot)
        ]
    )
    point = metrics(np.arange(len(df)))
    label = df.groupby("score")["BIRADS"].first().astype(str)[point[3]]
    return (
        {
            m: (point[k], np.percentile(boot[:, k], [2.5, 97.5]))
            for k, m in enumerate(("roc_auc", "sensitivity", "specificity"))
        },
        len(df),
        label,
    )


# --- tables ----------------------------------------------------------------------------
_PLAIN = [
    ("\\Delta", "Δ"),
    ("\\delta", "δ"),
    ("\\geq", "≥"),
    ("\\%", "%"),
    ("\\_", "_"),
    ("--", "–"),
    ("$", ""),
]


def plain(text):
    """LaTeX cell -> plain text, for reviewing a table in a notebook."""
    for latex, ascii_ in _PLAIN:
        text = text.replace(latex, ascii_)
    return text


@dataclass
class Table:
    name: str  # file stem, e.g. table_performance_sahzu
    caption: str
    label: str
    df: pd.DataFrame  # cells are LaTeX
    align: str
    note: str | None = None

    def tex(self):
        comments = [f"Caption: {self.caption}", f"Label: {self.label}"]
        if self.note:
            comments.append(f"Note: {self.note}")
        header = "\n".join(
            f"% {line}"
            for c in comments
            for line in textwrap.wrap(c, 90, subsequent_indent="  ")
        )
        return (
            header
            + "\n"
            + self.df.to_latex(index=False, escape=False, column_format=self.align)
        )

    def write(self):
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        path = TABLES_DIR / f"{self.name}.tex"
        path.write_text(self.tex())
        return path

    def display(self):
        return self.df.rename(columns=plain).map(plain)


PERFORMANCE_COLUMNS = [
    "Prompt points",
    "Cases",
    "Points",
    "Dice (\\%)",
    "IoU (\\%)",
    "HD95 (px)",
    "HD95 / $d_{eq}$",
    "HD95 (mm)",
]


def performance_table(name, dataset, entries, n_boot, seed, note=None):
    """entries: [(prompt points label, per-case DataFrame from `evaluate`, mean number of points)].
    Dice / IoU / HD95 as mean [95% bootstrap CI over cases]."""
    rows = []
    for prompts, df, n_points in entries:
        rows.append(
            [
                prompts,
                str(len(df)),
                f"{n_points:.1f}",
                fmt_pct(df.dice.mean(), bootstrap_ci(df.dice, seed, n_boot)),
                fmt_pct(df.iou.mean(), bootstrap_ci(df.iou, seed, n_boot)),
                fmt_px(df.hd95.mean(), bootstrap_ci(df.hd95, seed, n_boot)),
                fmt_ratio(df.hd95_rel.mean(), bootstrap_ci(df.hd95_rel, seed, n_boot)),
                fmt_mm(df.hd95_mm.mean(), bootstrap_ci(df.hd95_mm, seed, n_boot))
                if df.hd95_mm.notna().any()
                else "--",
            ]
        )
    mm = (
        "and in mm"
        if any(df.hd95_mm.notna().any() for _, df, _ in entries)
        else "(mm not available: BUSBRA has no pixel size)"
    )
    return Table(
        name,
        f"Segmentation performance of S4M (UltraS4M checkpoint) on {dataset}: Dice and IoU in \\%, "
        "95th percentile Hausdorff distance (HD95) in pixels, relative to the equivalent diameter "
        f"$d_{{eq}} = \\sqrt{{4A/\\pi}}$ of the ground-truth lesion (dimensionless), {mm}, "
        "mean [95\\% bootstrap CI over cases]. Points: mean number of prompt points per case.",
        f"tab:performance_{dataset.lower()}",
        pd.DataFrame(rows, columns=PERFORMANCE_COLUMNS),
        "lrrccccc",
        note,
    )


def classification_table(
    name, dataset, clf, n_boot, seed, classifier, n_splits, test_fraction
):
    """Classification metrics of every segmentation of `dataset` in `clf` (from `classification`),
    plus the BI-RADS rows computed on the ground-truth cases."""
    rows = []
    for segmentation, (df, res, ratio) in clf.items():
        s = summarize(res, ratio)
        rows.append(
            [segmentation, str(len(df))]
            + [
                fmt_pct(
                    s.loc[m, "mean"],
                    (
                        s.loc[m, "mean"] - s.loc[m, "ci_95_corr"],
                        s.loc[m, "mean"] + s.loc[m, "ci_95_corr"],
                    ),
                )
                for m in ("roc_auc", "sensitivity", "specificity")
            ]
        )
    perf, n, cutoff = birads_performance(
        clf["Ground truth"][0], min(n_boot, 2000), seed
    )
    rows.append(
        ["BI-RADS score (radiologist)", str(n)]
        + [fmt_pct(*perf[m]) for m in ("roc_auc", "sensitivity", "specificity")]
    )
    return Table(
        name,
        f"Benign / malignant classification of {dataset} lesions from lesion shape features: ROC AUC, "
        "sensitivity and specificity in \\%, mean [95\\% CI] over Monte Carlo cross-validation "
        "splits. BI-RADS row (no classifier): ROC AUC from sweeping the threshold over the BI-RADS "
        "score; sensitivity and specificity at the BI-RADS category with the highest Youden's index "
        f"(call malignant when BI-RADS $\\geq$ the category): {cutoff}.",
        f"tab:classification_{dataset.lower()}",
        pd.DataFrame(
            rows,
            columns=[
                "Segmentation",
                "Cases",
                "ROC AUC (\\%)",
                "Sensitivity (\\%)",
                "Specificity (\\%)",
            ],
        ),
        "lrccc",
        note=(
            f"{classifier} classifier on the shape features of the segmentation "
            f"(height, width, lesion area, ellipse area and convexity defect), {n_splits} random train/test splits "
            f"({test_fraction:g} of the cases as test set, stratified on the class, "
            "left/right images of a BUSBRA case together). Malignant is the positive class. "
            "CI: Nadeau and Bengio corrected, mean $\\pm$ $t_{0.975, J-1}\\,s\\sqrt{1/J + "
            "n_{test}/n_{train}}$, with $s$ the standard deviation over the $J$ splits. BUSBRA is "
            "the held-out fold 1; the phyllodes tumor case of SAHZU is left out. BI-RADS row: BI-RADS "
            "category as an ordinal score (4A, 4B, 4C = 4, 4.33, 4.67; a bare 4 = 4.33), value "
            "[95\\% percentile bootstrap CI over patients, 2000 resamples, the Youden threshold "
            "chosen again in each resample] on all cases. The Youden threshold is chosen on the "
            "same cases it is evaluated on, so its sensitivity and specificity are optimistic."
        ),
    )


# --- tests: each returns a row dict {name, test, n, delta, effect, stat, p} ---------------
def _delta(x, y, unit, seed, n_boot, paired):
    ci = bootstrap_diff_ci(x, y, seed, n_boot, paired)
    d = x.mean() - y.mean()
    return (
        fmt_pct(d, ci) if unit == "pp" else f"{d:.2f} {unit} [{ci[0]:.2f}, {ci[1]:.2f}]"
    )


def paired_test(name, x, y, alternative, seed, n_boot, unit="pp"):
    """Wilcoxon signed-rank on two Series indexed by case (inner join, nan dropped);
    alternative 'two-sided', 'greater' (x > y) or 'less'. Delta is x - y."""
    d = pd.concat([x, y], axis=1, join="inner").dropna()
    x, y = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
    w = stats.wilcoxon(x, y, alternative=alternative)
    side = {
        "two-sided": "two-sided",
        "greater": "one-sided ($>$)",
        "less": "one-sided ($<$)",
    }[alternative]
    return dict(
        name=name,
        test=f"Wilcoxon signed-rank, {side}",
        n=str(len(x)),
        delta=_delta(x, y, unit, seed, n_boot, True),
        effect=f"{rank_biserial(x, y):.2f}",
        stat=f"W = {w.statistic:.0f}",
        p=w.pvalue,
    )


def unpaired_test(name, x, y, seed, n_boot, unit="pp"):
    """Mann-Whitney U, two-sided, on two Series or arrays. Delta is x - y."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    return dict(
        name=name,
        test="Mann--Whitney U, two-sided",
        n=f"{len(x)}/{len(y)}",
        delta=_delta(x, y, unit, seed, n_boot, False),
        effect=f"{cliffs_delta(x, y):.2f}",
        stat=f"U = {u.statistic:.0f}",
        p=u.pvalue,
    )


def pathology_test(name, values, datasets, csv, seed, n_boot):
    """Malignant vs benign `values` (Series indexed by case id; pathology from datasets/<csv>)."""
    pathology = pd.read_csv(Path(datasets) / csv).set_index("ID")["Pathology"]
    values = values[values.index.isin(pathology.index)]
    kind = pathology.loc[values.index]
    return unpaired_test(
        name, values[kind == "malignant"], values[kind == "benign"], seed, n_boot
    )


def auc_tests(dataset, clf, auto_names, n_splits):
    """Corrected resampled t-test of the ROC AUC, ground truth vs each segmentation in
    `auto_names` (same splits, so paired); `auto_names` maps segmentation -> label suffix."""
    rows = []
    gt_df, gt_res, ratio = clf["Ground truth"]
    for auto, suffix in auto_names.items():
        auto_df, auto_res, _ = clf[auto]
        assert (gt_df["ID"] == auto_df["ID"]).all() and (
            gt_df["Pathology"] == auto_df["Pathology"]
        ).all(), "pred and gt csv must have the same cases to share the splits"
        t = paired_difference_test(
            pd.DataFrame(
                {"roc_auc": gt_res["roc_auc"], "reference_roc_auc": auto_res["roc_auc"]}
            ),
            test_train_ratio=ratio,
        )
        rows.append(
            dict(
                name=f"ROC AUC, ground truth vs S4M segmentation{suffix} ({dataset})",
                test="Corrected resampled $t$, two-sided",
                n=f"{n_splits} splits",
                delta=fmt_pct(
                    t["mean_diff"],
                    (
                        t["mean_diff"] - t["ci_95_corr"],
                        t["mean_diff"] + t["ci_95_corr"],
                    ),
                ),
                effect="--",
                stat=f"t = {t['t']:.2f}",
                p=2 * min(t["p_inferior"], 1 - t["p_inferior"]),
            )
        )
    return rows


def stats_table(name, dataset_label, rows, note=None):
    """Table of test rows with the Holm-adjusted p over all of them."""
    adj = holm([r["p"] for r in rows])
    df = pd.DataFrame(
        [
            [
                r["name"],
                r["test"],
                r["n"],
                r["delta"],
                r["effect"],
                r["stat"],
                fmt_p(r["p"]),
                fmt_p(a),
            ]
            for r, a in zip(rows, adj)
        ],
        columns=[
            "Comparison",
            "Test",
            "$n$",
            "$\\Delta$ (pp; mm or px for HD95)",
            "Effect size",
            "Statistic",
            "$p$",
            "$p$ (Holm)",
        ],
    )
    return Table(
        name,
        f"Statistical comparison of the Dice scores, the HD95 and the ROC AUC of the shape-feature classifier ({dataset_label}). "
        "$\\Delta$ in percentage points of Dice or ROC AUC, first minus second condition, mean "
        "[95\\% bootstrap CI; for the ROC AUC, Nadeau and Bengio corrected CI]. Effect size: Cliff's $\\delta$ "
        "for the unpaired comparison, matched-pairs rank-biserial correlation $r_{rb}$ for the "
        "paired ones (both in $[-1, 1]$, positive when the first condition is higher).",
        f"tab:stats_{name.removeprefix('table_stats_')}",
        df,
        "llccccrr",
        note=(
            "Wilcoxon tests are paired by case and drop cases with identical values in both "
            "conditions. Effect size: $|\\delta|$ or $|r_{rb}|$ of about 0.1, 0.3, 0.5 is "
            "conventionally small, medium, large (Cliff's $\\delta$: 0.147, 0.33, 0.474). "
            f"Holm adjustment over the {len(rows)} comparisons of this table. ROC AUC rows: paired by "
            "Monte Carlo split, no effect size." + (" " + note if note else "")
        ),
    )
