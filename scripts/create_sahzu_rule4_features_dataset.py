"""Shape-feature CSV of SAHZU segmentations under the simulated "rule 4" refinement.

Rule 4 (src/dynamic_refinement.py, explored in notebooks/sahzu_point_selection.py): a corrective
point is added only if the case's current Dice is below --dice-threshold and the point raises it
by more than --min-gain; the first rejected point stops the case. The decisions come from the
prefix runs (4..N points, the first k corrective points) with the ground-truth Dice as oracle, so
this is an upper bound, not a deployable procedure.

Each case takes the mask of the prefix run with as many points as the rule used for it, which is
exactly the segmentation of its accepted points. The output has the same columns as
create_sahzu_features_dataset.py, plus 'n_points' (points used by the rule).
"""

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from create_sahzu_features_dataset import load_labels

from src.dynamic_refinement import THR, TAU, points_used
from src.lesion_complexity import mask_convexity_defect
from src.masks import mask_from_rle
from src.metrics import dice_iou
from src.polygons import polygon_from_delin, rasterize_polygon
from src.shape_features import compute_lesion_shape_features

CASE_REGEX = re.compile(r"(AVI|DCM)-\d{3}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("outputs/sahzu/ellipse_axis_crossing"),
        help="Holds UltraS4M_4pts and UltraS4M_<corrections>_corr_<N>pts.",
    )
    parser.add_argument(
        "--corrections",
        choices=["furthest", "s4m"],
        default="furthest",
        help="Which corrective points the prefix runs use.",
    )
    parser.add_argument("--dice-threshold", type=float, default=THR)
    parser.add_argument("--min-gain", type=float, default=TAU)
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("datasets/sahzu_dataset")
    )
    parser.add_argument(
        "--save-to",
        type=Path,
        default=Path("datasets/sahzu_ellipse_cond_refin_shape_features.csv"),
    )
    return parser.parse_args()


def run_dirs(runs_dir, corrections):
    """{n_points: run dir} of the finished runs, 4 points first."""
    dirs = {4: runs_dir / "UltraS4M_4pts"}
    for d in runs_dir.glob(f"UltraS4M_{corrections}_corr_*pts"):
        dirs[int(re.search(r"_(\d+)pts$", d.name).group(1))] = d
    return {n: d for n, d in sorted(dirs.items()) if (d / "predictions.pkl").exists()}


def load_run(run_dir, dataset_dir):
    """{case: (pred mask, gt mask, pixel_size_mm)} of one run."""
    with open(run_dir / "predictions.pkl", "rb") as f:
        predictions = pickle.load(f)
    out = {}
    for p in predictions:
        case = CASE_REGEX.search(Path(p["img_path"]).name).group(0)
        with open(dataset_dir / f"{case}_lesion_delin.json") as f:
            delin = json.load(f)
        gt = rasterize_polygon(polygon_from_delin(delin), *p["ori_shape"])
        pred = mask_from_rle(p["masks"][0]) if len(p["masks"]) else np.zeros_like(gt)
        out[case] = (pred.astype(bool), gt, delin["pixel_size_mm"])
    return out


def main():
    args = parse_args()
    dirs = run_dirs(args.runs_dir, args.corrections)
    print("runs (points):", list(dirs))
    runs = {n: load_run(d, args.dataset_dir) for n, d in dirs.items()}
    dice = pd.DataFrame(
        {
            n: {case: dice_iou(gt, pred)[0] for case, (pred, gt, _) in run.items()}
            for n, run in runs.items()
        }
    ).sort_index()
    used = points_used(dice, args.min_gain, args.dice_threshold)
    print("points used per case:\n", used.value_counts().sort_index().to_string())

    labels = load_labels(args.dataset_dir)
    rows = []
    for case, n in used.items():
        pred, _, pixel_size_mm = runs[n][case]
        rows.append(
            {
                "ID": case,
                **compute_lesion_shape_features(pred, pixel_size_mm),
                "convexity_defect": mask_convexity_defect(pred),
                "n_points": n,
            }
        )
    df = pd.DataFrame(rows)
    for column in ("BIRADS", "Pathology", "Histology"):
        df[column] = df["ID"].map(labels[column])
    unlabelled = df["Pathology"].isna()
    if unlabelled.any():
        print(f"Dropping {unlabelled.sum()} cases without a label")
        df = df[~unlabelled]
    df.to_csv(args.save_to)
    print(f"Wrote {args.save_to} ({len(df)} cases)")


if __name__ == "__main__":
    main()
