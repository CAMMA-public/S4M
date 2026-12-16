"""Cross-validated classification of lesion shape features (benign vs malignant)."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# To try another classifier, add an entry here: a callable returning an unfitted sklearn estimator
# with a `decision_function` (or `predict_proba`, see `scores`) method.
CLASSIFIERS = {
    "linear_svm": lambda seed: LinearSVC(
        class_weight="balanced", max_iter=100_000, random_state=seed
    ),
    "logistic": lambda seed: LogisticRegression(
        class_weight="balanced", max_iter=10_000, random_state=seed
    ),
    "ridge": lambda seed: RidgeClassifier(class_weight="balanced", random_state=seed),
    "knn": lambda seed: KNeighborsClassifier(n_neighbors=15),
}

NON_FEATURE_COLUMNS = ["ID", "BIRADS", "Pathology", "n_points"]
# the shape features every classification uses: height, width, lesion area, ellipse area and
# convexity defect (not d_mm, angle_deg or entropy)
CLASSIFICATION_FEATURES = [
    "h_mm",
    "w_mm",
    "lesion_area_mm2",
    "ellipsis_area_mm2",
    "convexity_defect",
]
POSITIVE_CLASS = "malignant"


def birads_ordinal(values):
    """BI-RADS category as an ordinal number: '3' -> 3, '4A' -> 4, '4B' -> 4 + 1/3, '4C' -> 4 + 2/3,
    '5' -> 5.

    The A/B/C subclasses of category 4 are spread over the 4 to 5 interval. A bare '4' (BUSBRA has
    no subclasses) gets the middle one, 4B. Category 0 (incomplete assessment) and missing values
    are NaN, which the classification pipeline imputes.
    """
    subclass = {"A": 0.0, "B": 1 / 3, "C": 2 / 3}

    def convert(value):
        text = str(value).strip().upper().removesuffix(".0")
        if not text or text == "NAN" or text[0] == "0":
            return np.nan
        category = int(text[0])
        if len(text) > 1:
            return category + subclass[text[1]]
        return category + (1 / 3 if category == 4 else 0.0)

    return pd.Series([convert(v) for v in values], index=values.index, name="birads_ordinal")


def feature_columns(df):
    """Numeric columns of a features CSV, without the id/label and the saved index column."""
    return [
        c
        for c in df.select_dtypes("number").columns
        if c not in NON_FEATURE_COLUMNS and not c.startswith("Unnamed")
    ]


def case_group(ids):
    """Group id: 'bus_0001-l' and 'bus_0001-r' (same patient) share the group 'bus_0001'."""
    return ids.str.replace(r"-[lr]$", "", regex=True)


def scores(model, X):
    """Continuous score of the positive class, used for the ROC AUC."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def fold_metrics(y_true, y_score, threshold):
    return {
        "roc_auc": roc_auc_score(y_true, y_score),
        **decision_metrics(y_true, y_score > threshold),
    }


def decision_metrics(y_true, y_pred):
    """Sensitivity, specificity and accuracy of binary decisions (True = positive class)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    return {
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def roc_curve_from_scores(y_true, score):
    """ROC curve of a single score, taking each distinct score as the threshold.

    A case is called positive when `score >= threshold`. Returns the false and true positive
    rates (starting at (0, 0), from the highest threshold down), the thresholds (inf for the
    starting point) and the area under the curve by the trapezoidal rule. Ties are handled by
    moving all the cases with the same score at once, so it equals `sklearn.metrics.roc_auc_score`.
    """
    y_true = np.asarray(y_true, dtype=bool)
    score = np.asarray(score, dtype=float)
    thresholds = np.unique(score)[::-1]
    tpr = [0.0]
    fpr = [0.0]
    for threshold in thresholds:
        called_positive = score >= threshold
        tpr.append(np.count_nonzero(called_positive & y_true) / np.count_nonzero(y_true))
        fpr.append(np.count_nonzero(called_positive & ~y_true) / np.count_nonzero(~y_true))
    fpr, tpr = np.array(fpr), np.array(tpr)
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
    return fpr, tpr, np.concatenate([[np.inf], thresholds]), auc


def _paired_difference(results, column, reference, test_train_ratio):
    """Mean of the per-split differences, the corrected standard error of the mean, and J."""
    diff = results[column] - results[reference]
    n = len(diff)
    if test_train_ratio is None:
        test_train_ratio = 1 / (n - 1)
    se = np.sqrt(diff.var(ddof=1) * (1 / n + test_train_ratio))
    return diff.mean(), se, n


def paired_difference_test(
    results, column="roc_auc", reference="reference_roc_auc", test_train_ratio=None
):
    """One-sided test that `column` is inferior to `reference`, on the same CV splits.

    H0: mean(column - reference) >= 0, H1: mean(column - reference) < 0. The per-split
    differences are tested with the corrected resampled t-test of Nadeau & Bengio (2003): the
    variance of their mean is var * (1 / J + n_test / n_train) (see `summarize`), the statistic is
    Student t with J - 1 degrees of freedom. Pairing on the splits removes the split-to-split
    noise the two scores share. Returns the mean difference, the half-width of its two-sided 95%
    CI, t, and the one-sided p-value of inferiority.
    """
    mean_diff, se, n = _paired_difference(results, column, reference, test_train_ratio)
    t = mean_diff / se
    return {
        "mean_diff": mean_diff,
        "ci_95_corr": stats.t.ppf(0.975, n - 1) * se,
        "t": t,
        "p_inferior": stats.t.cdf(t, n - 1),
    }


def paired_noninferiority_test(
    results,
    margin,
    column="roc_auc",
    reference="reference_roc_auc",
    test_train_ratio=None,
):
    """One-sided non-inferiority test of `column` against `reference`, on the same CV splits.

    H0: mean(column - reference) <= -margin (`column` is worse by at least the margin),
    H1: mean(column - reference) > -margin (`column` is worse by less than the margin, or better).
    Same corrected variance and t distribution as `paired_difference_test`, with the statistic
    t = (mean_diff + margin) / se. Rejecting H0 at the one-sided level 0.025 is the same as the
    lower end of the two-sided 95% CI of the difference being above -margin. Returns the mean
    difference, `lower_95` (that lower end), `min_margin` (the smallest margin for which
    non-inferiority would be concluded at 0.025, = -lower_95), t, and the one-sided p-value.
    The margin must be chosen before looking at the results.
    """
    mean_diff, se, n = _paired_difference(results, column, reference, test_train_ratio)
    lower = mean_diff - stats.t.ppf(0.975, n - 1) * se
    t = (mean_diff + margin) / se
    return {
        "mean_diff": mean_diff,
        "lower_95": lower,
        "min_margin": -lower,
        "t": t,
        "p_noninferior": stats.t.sf(t, n - 1),
    }


def holm_adjust(p_values):
    """Holm step-down adjustment of a list of p-values (same order)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def summarize(results, test_train_ratio=None):
    """Mean, std over the J scores and two 95% CI half-widths of the mean, naive and corrected.

    - `ci_95`: the naive interval, 1.96 * std / sqrt(J). It uses the normal quantile, so for small
      J it is a little too narrow even if the scores were independent (about 92% coverage at
      J = 10, 95% at J = 100).
    - `ci_95_corr`: t(0.975, J - 1) * std * sqrt(1 / J + n_test / n_train). The scores are not
      independent: any two training sets share (k-2)/k of their data, so the naive standard error
      std / sqrt(J) is too small. The Nadeau & Bengio (2003) correction inflates the variance of
      the mean from var / J to var * (1 / J + n_test / n_train), and the t quantile accounts for
      std being estimated from J scores. The second term does not shrink with more scores. It is a
      heuristic (no unbiased variance estimator of CV exists, Bengio & Grandvalet 2004), but far
      less optimistic than the naive one.

    Both are half-widths, report them as mean +- ci. Do not multiply by 1.96 or divide by sqrt(J)
    again. Because of the different multipliers, ci_95_corr / ci_95 mixes the variance correction
    with the t vs normal quantile; the two coincide for large J.

    `test_train_ratio` is n_test / n_train; the default 1 / (J - 1) is the one of a J-fold CV. For
    Monte Carlo CV, or R repeats of k-fold, pass the ratio of the splits.
    """
    n = len(results)
    if test_train_ratio is None:
        test_train_ratio = 1 / (n - 1)
    se = results.std() * np.sqrt(1 / n + test_train_ratio)
    return pd.DataFrame(
        {
            "mean": results.mean(),
            "std": results.std(),
            "ci_95": results.std() * 1.96 / np.sqrt(n),
            "ci_95_corr": stats.t.ppf(0.975, n - 1) * se,
        }
    )


def _prepare(df, classifier, seed, feature_names):
    if feature_names is None:
        feature_names = feature_columns(df)
    X = df[feature_names].to_numpy()
    y = (df["Pathology"] == POSITIVE_CLASS).to_numpy()
    groups = case_group(df["ID"])

    # score threshold: 0 for decision functions, 0.5 for probabilities
    probe = CLASSIFIERS[classifier](seed)
    threshold = 0.0 if hasattr(probe, "decision_function") else 0.5
    return X, y, groups, threshold


def _fit_and_score(
    X,
    y,
    train_idx,
    test_idx,
    classifier,
    seed,
    threshold,
    reference_score=None,
    reference_threshold=None,
):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        CLASSIFIERS[classifier](seed),
    )
    model.fit(X[train_idx], y[train_idx])
    metrics = fold_metrics(y[test_idx], scores(model, X[test_idx]), threshold)
    if reference_score is not None:
        # ROC AUC of a score that needs no fitting, on the same test cases
        metrics["reference_roc_auc"] = roc_curve_from_scores(
            y[test_idx], reference_score[test_idx]
        )[-1]
        if reference_threshold is not None:
            # positive when reference_score >= reference_threshold (e.g. BI-RADS >= 4B)
            called = reference_score[test_idx] >= reference_threshold
            metrics.update(
                {
                    f"reference_{k}": v
                    for k, v in decision_metrics(y[test_idx], called).items()
                }
            )
    return metrics


def cross_validate(
    df,
    classifier="linear_svm",
    n_folds=10,
    seed=0,
    feature_names=None,
    reference_score=None,
):
    """Grouped, stratified k-fold CV; returns a DataFrame of metrics, one row per fold.

    The left/right images of a case stay in the same fold. With `reference_score` (one score per
    row of `df`, e.g. BI-RADS), a `reference_roc_auc` column gives the ROC AUC of that score on
    the same test folds.
    """
    X, y, groups, threshold = _prepare(df, classifier, seed, feature_names)

    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
        metrics = _fit_and_score(
            X, y, train_idx, test_idx, classifier, seed, threshold, reference_score
        )
        rows.append({"fold": fold, **metrics})
    return pd.DataFrame(rows).set_index("fold")


def monte_carlo_cross_validate(
    df,
    classifier="linear_svm",
    n_splits=100,
    test_fraction=0.1,
    seed=0,
    feature_names=None,
    reference_score=None,
    reference_threshold=None,
):
    """Monte Carlo (repeated random subsampling) CV; one row of metrics per random split.

    sklearn has no stratified group shuffle split, so each split is the first split of a
    shuffled `StratifiedGroupKFold` with a new seed, with 1 / round(1 / test_fraction) of the
    cases as test set. Left/right images of a case stay together and the classes are balanced.
    Returns the metrics and the actual n_test / n_train ratio (mean over splits), to give to
    `summarize`. The splits depend on the labels, groups and seed only, so they are the same for
    every classifier and `reference_score` (as in `cross_validate`) can be compared to them.
    With `reference_threshold` too, `reference_sensitivity`, `reference_specificity` and
    `reference_accuracy` are those of calling positive `reference_score >= reference_threshold`
    on the test cases.
    """
    X, y, groups, threshold = _prepare(df, classifier, seed, feature_names)

    k = round(1 / test_fraction)
    rows, ratios = [], []
    for i in range(n_splits):
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + i)
        train_idx, test_idx = next(cv.split(X, y, groups))
        metrics = _fit_and_score(
            X,
            y,
            train_idx,
            test_idx,
            classifier,
            seed + i,
            threshold,
            reference_score,
            reference_threshold,
        )
        rows.append({"split": i, **metrics})
        ratios.append(len(test_idx) / len(train_idx))
    return pd.DataFrame(rows).set_index("split"), float(np.mean(ratios))
