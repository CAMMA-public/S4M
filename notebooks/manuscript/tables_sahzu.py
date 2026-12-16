import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from pathlib import Path

    from src.dynamic_refinement import THR, TAU, rule4
    from src.manuscript_tables import (
        auc_tests,
        classification,
        classification_table,
        convexity_defects,
        evaluate,
        pathology_test,
        paired_test,
        performance_table,
        sahzu_helpers,
        stats_table,
    )

    ROOT_DIR = Path(__file__).parents[2]
    OUT = ROOT_DIR / "outputs"
    WORK_DIR = ROOT_DIR / "work_dir"
    DATASETS = ROOT_DIR / "datasets"
    N_BOOT, SEED = 10000, 0
    CLASSIFIER, N_SPLITS, TEST_FRACTION, CLF_SEED = "logistic", 100, 0.1, 0
    return (
        CLASSIFIER,
        CLF_SEED,
        DATASETS,
        N_BOOT,
        N_SPLITS,
        SEED,
        TAU,
        TEST_FRACTION,
        THR,
        WORK_DIR,
        auc_tests,
        classification,
        classification_table,
        convexity_defects,
        evaluate,
        paired_test,
        pathology_test,
        performance_table,
        rule4,
        sahzu_helpers,
        stats_table,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Manuscript tables: SAHZU

    Performance, shape-feature classification and within-dataset tests for SAHZU (B-mode frames).
    Each table is written to `outputs/tables/table_*_sahzu.tex` (only the `tabular`; caption, label
    and note are `%` comments) and shown below as plain text for review. The tests that compare
    SAHZU with BUSBRA are in `tables_dataset_comparison.py`, the BUSBRA tables in `tables_busbra.py`.

    The Holm adjustment of the statistics table is over the comparisons of this table only.
    """)
    return


@app.cell
def _(DATASETS, TAU, THR, WORK_DIR, evaluate, rule4, sahzu_helpers):
    s_case, s_gt, s_pixel_size = sahzu_helpers(DATASETS)


    def _run(path):
        return evaluate(WORK_DIR / path / "predictions.pkl", s_case, s_gt, s_pixel_size)


    majmin = _run("sahzu/majmin/UltraS4M_4pts")
    extreme = _run("sahzu/extreme/UltraS4M_4pts")
    majmin_corr = {n: _run(f"sahzu/majmin/UltraS4M_{n}pts") for n in (5, 8)}
    ellipse = {
        4: _run("sahzu/ellipse_axis_crossing/UltraS4M_4pts"),
        **{
            n: _run(f"sahzu/ellipse_axis_crossing/UltraS4M_furthest_corr_{n}pts")
            for n in (5, 6, 7, 8)
        },
    }
    ellipse_s4mcorr_8 = _run("sahzu/ellipse_axis_crossing/UltraS4M_s4m_corr_8pts")
    corrected, r4_points = rule4(ellipse, TAU, THR)
    return (
        corrected,
        ellipse,
        ellipse_s4mcorr_8,
        extreme,
        majmin,
        majmin_corr,
        r4_points,
        s_case,
        s_gt,
    )


@app.cell
def _(mo):
    def show(table):
        """Write the table to its .tex file and display it with its caption and note."""
        path = table.write()
        return mo.vstack(
            [
                mo.md(f"**{table.caption.replace('\\%', '%').replace('$', '')}**"),
                mo.ui.table(table.display(), selection=None, page_size=50),
                mo.md(
                    f"*{table.note.replace('\\%', '%').replace('$', '')}*"
                    if table.note
                    else ""
                ),
                mo.md(f"Written to `{path}`"),
            ]
        )

    return (show,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Performance
    """)
    return


@app.cell
def _(
    N_BOOT,
    SEED,
    TAU,
    THR,
    corrected,
    ellipse,
    ellipse_s4mcorr_8,
    extreme,
    majmin,
    majmin_corr,
    performance_table,
    r4_points,
    show,
):
    performance = performance_table(
        "table_performance_sahzu",
        "SAHZU",
        [
            ("S4M major/minor", majmin, 4.0),
            ("S4M extreme", extreme, 4.0),
            ("S4M major/minor + 4 refinement points", majmin_corr[8], 8.0),
            ("ellipse", ellipse[4], 4.0),
            ("ellipse + 1 refinement point (furthest)", ellipse[5], 5.0),
            ("ellipse + 4 refinement points (random)", ellipse_s4mcorr_8, 8.0),
            ("ellipse + 4 refinement points (furthest)", ellipse[8], 8.0),
            (
                "ellipse + dynamic refinement (user-simulated)",
                corrected,
                r4_points.mean(),
            ),
        ],
        N_BOOT,
        SEED,
        note=(
            "Rows are B-mode frames. Refinement points are sampled by S4M's click simulator from the "
            "error between the prediction and the ground truth (random, one run) or are the furthest "
            "points on the ground-truth boundary. "
            f"Dynamic refinement (user-simulated): a corrective point is added only if the current Dice is below {THR:g} "
            f"and the point increases it by more than {TAU:g}; the first rejected point stops the case; simulated from the "
            "segmentations with 4 to 8 points, with the ground-truth Dice as oracle; every metric is "
            "that of the segmentation with the accepted points."
        ),
    )
    performance.df = performance.df.drop(columns=["Cases", "HD95 (px)", "HD95 / $d_{eq}$"])
    performance.align = "lrccc"
    performance.caption = (
        "Segmentation performance of S4M (UltraS4M checkpoint) on SAHZU: Dice and IoU in \\%, "
        "95th percentile Hausdorff distance (HD95) in mm, mean [95\\% bootstrap CI over cases]. "
        "Points: mean number of prompt points per case."
    )
    show(performance)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Shape-feature classification
    """)
    return


@app.cell
def _(CLASSIFIER, CLF_SEED, DATASETS, N_SPLITS, TEST_FRACTION, classification):
    clf = classification(DATASETS, "SAHZU", CLASSIFIER, N_SPLITS, TEST_FRACTION, CLF_SEED)
    return (clf,)


@app.cell
def _(
    CLASSIFIER,
    N_BOOT,
    N_SPLITS,
    SEED,
    TEST_FRACTION,
    classification_table,
    clf,
    show,
):
    classification_sahzu = classification_table(
        "table_classification_sahzu",
        "SAHZU",
        clf,
        N_BOOT,
        SEED,
        CLASSIFIER,
        N_SPLITS,
        TEST_FRACTION,
    )
    classification_sahzu.df = classification_sahzu.df.drop(columns=["Cases"])
    classification_sahzu.align = "lccc"
    show(classification_sahzu)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Statistical tests (within SAHZU)
    """)
    return


@app.cell
def _(
    DATASETS,
    N_BOOT,
    N_SPLITS,
    SEED,
    WORK_DIR,
    auc_tests,
    clf,
    convexity_defects,
    corrected,
    ellipse,
    ellipse_s4mcorr_8,
    majmin,
    majmin_corr,
    paired_test,
    pathology_test,
    s_case,
    s_gt,
    show,
    stats_table,
):
    _kw = dict(seed=SEED, n_boot=N_BOOT)
    _gt_csv = "sahzu_gt_shape_features.csv"
    _convexity = convexity_defects(
        WORK_DIR / "sahzu/ellipse_axis_crossing/UltraS4M_4pts/predictions.pkl",
        s_case,
        s_gt,
    )
    _rows = [
        paired_test(
            "Ellipse vs S4M points (SAHZU)",
            ellipse[4].dice,
            majmin.dice,
            "two-sided",
            **_kw,
        ),
        paired_test(
            "Dynamic refinement vs 4 ellipse points (SAHZU)",
            corrected.dice,
            ellipse[4].dice,
            "greater",
            **_kw,
        ),
        paired_test(
            "Dynamic refinement vs S4M points + 1 refinement point (SAHZU)",
            corrected.dice,
            majmin_corr[5].dice,
            "greater",
            **_kw,
        ),
        paired_test(
            "Ellipse + 4 refinement points: S4M (random) vs furthest (SAHZU)",
            ellipse_s4mcorr_8.dice,
            ellipse[8].dice,
            "two-sided",
            **_kw,
        ),
        pathology_test(
            "Malignant vs benign, Dice, 4 ellipse points (SAHZU)",
            ellipse[4].dice,
            DATASETS,
            _gt_csv,
            **_kw,
        ),
        pathology_test(
            "Malignant vs benign, convexity defect of the ground truth (SAHZU)",
            _convexity,
            DATASETS,
            _gt_csv,
            **_kw,
        ),
        *auc_tests(
            "SAHZU",
            clf,
            {
                "ellipse (cond refined)": "",
                "ellipse (4 points)": ", 4 ellipse points",
            },
            N_SPLITS,
        ),
        paired_test(
            "HD95, furthest vs random (S4M) refinement points, ellipse + 4 points (SAHZU)",
            ellipse[8].hd95_mm,
            ellipse_s4mcorr_8.hd95_mm,
            "less",
            unit="mm",
            **_kw,
        ),
        paired_test(
            "HD95, S4M (random) vs furthest refinement points, ellipse + 4 points (SAHZU)",
            ellipse_s4mcorr_8.hd95_mm,
            ellipse[8].hd95_mm,
            "two-sided",
            unit="mm",
            **_kw,
        ),
    ]
    show(
        stats_table(
            "table_stats_sahzu",
            "SAHZU",
            _rows,
            note="The dynamic refinement is simulated with the ground truth deciding which points to keep, so its two comparisons are upper bounds.",
        )
    )
    return


if __name__ == "__main__":
    app.run()
