#!/usr/bin/env python
"""Per-case Dice / IoU of the sahzu robustness runs, in one csv.

Reads <runs-dir>/tangent<T>_normal<N>/run<R>/predictions.pkl (written by
scripts/segment_sahzu_ellipsis.py with --perturbed-points) and, optionally, the
unperturbed run of the same points as baseline (std 0, run 0). Writes a csv with the
columns std_tangent, std_normal, run, case, dice, iou, for notebooks/sahzu_robustness.py.

Usage (from the repo root):

    python scripts/eval_robustness.py \\
      --runs-dir outputs/sahzu_robustness \\
      --baseline outputs/sahzu/UltraS4M_ellipsis_4pts \\
      --output outputs/sahzu_robustness/dice.csv
"""

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as mask_utils
from src.metrics import dice_iou
from src.polygons import polygon_from_delin, rasterize_polygon

CASE_REGEX = re.compile(r"(AVI|DCM)-\d{3}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["busbra", "sahzu"], default="busbra")
    parser.add_argument("--runs-dir", default="work_dir/busbra_robustness")
    parser.add_argument("--baseline", default=None, help="unperturbed run dir (std 0)")
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="default: datasets/BUSBRA or datasets/sahzu_dataset",
    )
    parser.add_argument("--output", default=None, help="default: <runs-dir>/dice.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_dir = Path(
        args.dataset_dir
        or ("datasets/BUSBRA" if args.dataset == "busbra" else "datasets/sahzu_dataset")
    )
    gt_cache = {}

    def scores(pkl_path):
        with open(pkl_path, "rb") as f:
            preds = pickle.load(f)
        rows = []
        for p in preds:
            if args.dataset == "busbra":
                case = Path(p["img_path"]).stem
                if case not in gt_cache:
                    gt_cache[case] = (
                        np.asarray(
                            Image.open(
                                dataset_dir
                                / "Masks"
                                / f"mask_{case.removeprefix('bus_')}.png"
                            )
                        )
                        > 0
                    )
            else:
                case = CASE_REGEX.search(Path(p["img_path"]).name).group(0)
                if case not in gt_cache:
                    with open(dataset_dir / f"{case}_lesion_delin.json") as f:
                        delin = json.load(f)
                    gt_cache[case] = rasterize_polygon(
                        polygon_from_delin(delin), *p["ori_shape"]
                    )
            gt = gt_cache[case]
            pred = (
                mask_utils.decode(p["masks"][0]).astype(bool)
                if len(p["masks"])
                else gt & False
            )
            dice, iou = dice_iou(gt, pred)
            rows.append({"case": case, "dice": dice, "iou": iou})
        return rows

    records = []
    if args.baseline:
        for r in scores(Path(args.baseline) / "predictions.pkl"):
            records.append({"std_tangent": 0.0, "std_normal": 0.0, "run": 0, **r})
    for pkl in sorted(
        Path(args.runs_dir).glob("tangent*_normal*/run*/predictions.pkl")
    ):
        t, n, run = re.search(
            r"tangent([\d.]+)_normal([\d.]+)/run(\d+)/", str(pkl)
        ).groups()
        for r in scores(pkl):
            records.append(
                {"std_tangent": float(t), "std_normal": float(n), "run": int(run), **r}
            )

    output = Path(args.output or Path(args.runs_dir) / "dice.csv")
    df = pd.DataFrame(records)
    df.to_csv(output, index=False)
    print(
        f"Wrote {len(df)} rows ({df.groupby(['std_tangent', 'std_normal', 'run']).ngroups} runs) to {output}"
    )


if __name__ == "__main__":
    main()
