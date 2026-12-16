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

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from src.clf_evaluation import (
        CLASSIFICATION_FEATURES,
        CLASSIFIERS,
        POSITIVE_CLASS,
        birads_ordinal,
        case_group,
        cross_validate,
        feature_columns,
        holm_adjust,
        monte_carlo_cross_validate,
        paired_difference_test,
        paired_noninferiority_test,
        roc_curve_from_scores,
        summarize,
    )
    from src.figure_export import save_figure


    def drop_phyllodes(df, csv_name):
        """SAHZU only: remove the phyllodes tumor case (a single one, DCM-034) before training."""
        if "sahzu" not in csv_name:
            return df
        return df[df["Histology"] != "phyllodes tumor"].reset_index(drop=True)

    return (
        CLASSIFICATION_FEATURES,
        CLASSIFIERS,
        POSITIVE_CLASS,
        Path,
        birads_ordinal,
        case_group,
        drop_phyllodes,
        feature_columns,
        holm_adjust,
        monte_carlo_cross_validate,
        paired_difference_test,
        paired_noninferiority_test,
        pd,
        plt,
        roc_curve_from_scores,
        save_figure,
        summarize,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesion shape features: distributions and classification

    Pick a features CSV (written by `scripts/create_busbra_features_dataset.py` for BUSBRA or
    `scripts/create_sahzu_features_dataset.py` for SAHZU; `*_shape_features.csv` holds the features of
    the S4M segmentations, `*_shape_features_gt.csv` those of the ground truth), look at how each column is
    distributed per class, then cross-validate a classifier on them. The left/right images
    of a BUSBRA case (`-l`/`-r`) always share a fold.
    """)
    return


@app.cell
def _(Path, mo):
    _datasets = Path(__file__).parents[1] / "datasets"
    _csvs = sorted(_datasets.glob("*_shape_features*.csv"))
    dataset_choice = mo.ui.dropdown(
        options={p.name: p for p in _csvs},
        value=None,
        label="Dataset",
    )
    dataset_choice
    return (dataset_choice,)


@app.cell
def _(dataset_choice, drop_phyllodes, feature_columns, mo, pd):
    mo.stop(
        dataset_choice.value is None, mo.md("No `datasets/*_shape_features*.csv` found.")
    )
    df = drop_phyllodes(pd.read_csv(dataset_choice.value), dataset_choice.value.name)
    features = feature_columns(df)
    mo.md(
        f"**{dataset_choice.value.name}**: {len(df)} rows, {len(features)} features "
        f"({', '.join(features)}), "
        f"{df['Pathology'].isna().sum()} rows without a label, "
        f"{int(df[features].isna().sum().sum())} missing feature values."
    )
    return df, features


@app.cell
def _(POSITIVE_CLASS, case_group, df, mo):
    _counts = df["Pathology"].value_counts()
    mo.md(
        f"Classes: {', '.join(f'{k} {v}' for k, v in _counts.items())} "
        f"({_counts.get(POSITIVE_CLASS, 0) / len(df):.1%} {POSITIVE_CLASS}); "
        f"{case_group(df['ID']).nunique()} cases (CV groups)."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Distribution of the columns
    """)
    return


@app.cell
def _(df):
    df.round(3)
    return


@app.cell
def _(df, features, mo):
    mo.ui.table(
        df[features].describe().T.round(3).reset_index(names="feature"), selection=None
    )
    return


@app.cell
def _(POSITIVE_CLASS, df, features, plt, save_figure):
    import math

    _ncols = 3
    _nrows = math.ceil(len(features) / _ncols)
    _fig, _axes = plt.subplots(
        _nrows, _ncols, figsize=(4 * _ncols, 3 * _nrows), squeeze=False
    )
    for _ax, _feat in zip(_axes.ravel(), features):
        _lo, _hi = df[_feat].quantile([0.001, 0.999])
        for _label, _group in df.groupby("Pathology"):
            _ax.hist(
                _group[_feat].clip(_lo, _hi),
                bins=30,
                range=(_lo, _hi),
                alpha=0.55,
                density=True,
                label=f"{_label} (n={len(_group)})",
                color="C3" if _label == POSITIVE_CLASS else "C0",
            )
        _ax.set_title(_feat)
        _ax.set_yticks([])
    for _ax in _axes.ravel()[len(features) :]:
        _ax.axis("off")
    _axes[0, 0].legend(fontsize=8)
    _fig.tight_layout()
    save_figure(_fig, __file__, "feature_distributions")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Classification

    Cross-validation is stratified on the class and grouped by case. Add a classifier in
    `src/clf_evaluation.CLASSIFIERS` to make it appear here.
    """)
    return


@app.cell
def _(CLASSIFICATION_FEATURES, CLASSIFIERS, features, mo):
    classifier_choice = mo.ui.dropdown(
        options=list(CLASSIFIERS), value="logistic", label="Classifier"
    )
    n_folds = mo.ui.slider(2, 20, value=10, label="Folds")
    seed = mo.ui.number(0, 1000, value=0, label="Seed")

    features_mselect = mo.ui.multiselect(
        options={f: f for f in features},
        value=CLASSIFICATION_FEATURES,
        label="Feature",
    )
    mo.hstack([features_mselect, classifier_choice, n_folds, seed], justify="start")
    return classifier_choice, features_mselect, seed


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Monte Carlo cross-validation

    Same classifier, features and seed as above, but evaluated on many independent random
    train/test splits instead of one partition into folds. Each split keeps the classes
    balanced and the left/right images of a case together. The test fraction is a free
    choice, and the corrected CI uses the actual `n_test / n_train` of the splits
    (Nadeau & Bengio), so more splits only shrink the `1 / splits` part of the variance.
    """)
    return


@app.cell
def _(mo):
    mc_n_splits = mo.ui.slider(10, 500, value=100, step=10, label="Splits")
    mc_test_fraction = mo.ui.slider(0.05, 0.5, value=0.1, step=0.05, label="Test fraction")
    mo.hstack([mc_n_splits, mc_test_fraction], justify="start")
    return mc_n_splits, mc_test_fraction


@app.cell
def _(
    classifier_choice,
    df,
    features_mselect,
    mc_n_splits,
    mc_test_fraction,
    monte_carlo_cross_validate,
    seed,
    summarize,
):
    mc_results, mc_ratio = monte_carlo_cross_validate(
        df[features_mselect.value + ["ID", "Pathology"]],
        classifier_choice.value,
        mc_n_splits.value,
        mc_test_fraction.value,
        seed.value,
    )
    mc_summary = summarize(mc_results, mc_ratio)
    return mc_ratio, mc_results, mc_summary


@app.cell
def _(classifier_choice, mc_n_splits, mc_ratio, mc_results, mc_summary, mo):
    mo.vstack(
        [
            mo.md(
                f"**{classifier_choice.value}**, Monte Carlo CV with {mc_n_splits.value} "
                f"splits, n_test / n_train = {mc_ratio:.3f} (mean ± std over splits; "
                "`ci_95` and `ci_95_corr` as above)"
            ),
            mo.ui.table(mc_summary.round(3).reset_index(names="metric"), selection=None),
            mo.md("Per split"),
            mo.ui.table(mc_results.round(3).reset_index(), selection=None),
        ]
    )
    return


@app.cell
def _(classifier_choice, mc_results, plt, save_figure):
    _fig, _ax = plt.subplots(figsize=(5, 3.5))
    _ax.boxplot(
        [mc_results[c] for c in mc_results.columns],
        tick_labels=mc_results.columns,
        showmeans=True,
    )
    _ax.set_ylim(0, 1)
    _ax.set_title(f"{classifier_choice.value}: metrics over Monte Carlo splits")
    _fig.tight_layout()
    save_figure(_fig, __file__, f"metrics_monte_carlo_{classifier_choice.value}")
    _fig
    return


if __name__ == "__main__":
    app.run()
