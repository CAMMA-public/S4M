import argparse
import operator
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from src.lesion_complexity import mask_convexity_defect
from src.masks import mask_from_rle
from src.shape_features import compute_lesion_shape_features


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to the directory containing the dataset.",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        required=True,
        help="Path to bus_data.csv; the masks are read from the Masks/ directory next to it.",
    )
    parser.add_argument(
        "--save-to",
        type=Path,
        required=True,
        help="Path of the output CSV of the features of the S4M segmentations.",
    )
    parser.add_argument(
        "--save-gt-to",
        type=Path,
        default=None,
        help="Path of the output CSV of the features of the ground-truth masks "
        "(same images; default: <save-to stem>_gt.csv).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    save_gt_to = args.save_gt_to or args.save_to.with_name(
        args.save_to.stem + "_gt.csv"
    )

    gt_df = pd.read_csv(args.ground_truth)
    masks_dir = args.ground_truth.parent / "Masks"
    with open(args.predictions, "rb") as f:
        predictions = pickle.load(f)

    pred_rows, gt_rows = [], []
    for pred_dict in predictions:
        img_id = Path(pred_dict["img_path"]).stem
        pred_mask = mask_from_rle(pred_dict["masks"][0])
        gt_mask = (
            np.asarray(
                Image.open(masks_dir / f"mask_{img_id.removeprefix('bus_')}.png")
            )
            > 0
        )
        for mask, rows in ((pred_mask, pred_rows), (gt_mask, gt_rows)):
            rows.append(
                pd.Series(
                    {
                        "ID": img_id,
                        **compute_lesion_shape_features(mask),
                        "convexity_defect": mask_convexity_defect(mask),
                    }
                )
            )

    labels = gt_df[["ID", "BIRADS", "Pathology", "Histology"]]
    for rows, path in ((pred_rows, args.save_to), (gt_rows, save_gt_to)):
        pd.merge(pd.DataFrame(rows), labels, on="ID").to_csv(path)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
