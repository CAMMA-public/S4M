"""Simulated dynamic refinement ("rule 4"): the one implementation used by the manuscript tables
and figures, the shape-feature CSV and the delineation export.

Corrective points are tried in order (the prefix runs with 4, 5, ... points). The next point is
added if the case's current Dice is below `thr` and the point raises it by more than `tau`; the
first rejected point stops the case, no later point is tried. The accepted points are therefore
always a prefix, and the case's segmentation (and every metric) is exactly that of the run with
that many points. The decisions use the ground-truth Dice as oracle, so this is an upper bound,
not a deployable procedure. See notebooks/sahzu_point_selection.py for the exploration.
"""

import pandas as pd

TAU, THR = 0.015, 0.9  # minimum Dice gain of a point, add points only below this Dice


def points_used(dice, tau=TAU, thr=THR):
    """dice: DataFrame (cases x number of points, columns in increasing order) of per-case Dice.
    Returns the number of points used per case (Series)."""
    ns = list(dice.columns)
    current = dice[ns[0]]
    used = pd.Series(ns[0], index=dice.index)
    active = pd.Series(True, index=dice.index)
    for prev, n in zip(ns[:-1], ns[1:]):
        gain = dice[n] - dice[prev]
        active = active & (current < thr) & (gain > tau)
        current = dice[n].where(active, current)
        used = used + active.astype(int)
    return used


def rule4(runs, tau=TAU, thr=THR):
    """runs: {n_points: DataFrame(dice, iou, hd95, ...)} indexed by case, for 4..max points.
    Returns (DataFrame of the same columns with each case taken from the run with its number of
    points, points used per case as floats)."""
    ns = sorted(runs)
    used = points_used(pd.DataFrame({n: runs[n]["dice"] for n in ns}), tau, thr)
    refined = {m: runs[ns[0]][m].copy() for m in runs[ns[0]].columns}
    for n in ns[1:]:
        for m in refined:
            refined[m] = runs[n][m].where(used == n, refined[m])
    return pd.DataFrame(refined), used.astype(float)
