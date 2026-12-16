import argparse
import json
import pickle
from pathlib import Path

import pandas as pd

from src.lesion_complexity import mask_convexity_defect
from src.masks import mask_from_rle
from src.polygons import polygon_from_delin, rasterize_polygon
from src.shape_features import compute_lesion_shape_features


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to the predictions.pkl of a SAHZU segmentation run.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("datasets/sahzu_dataset"),
        help="SAHZU dataset directory (<case>_lesion_delin.json and the *_patients_digest.csv).",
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
        help="Path of the output CSV of the features of the ground-truth delineations "
        "(same cases; default: <save-to stem>_gt.csv).",
    )
    return parser.parse_args()


# The digest's 'diagnostic' is free text: spelling, case and trailing-space variants of the same
# histology. Keys are the stripped, lower-cased raw value; anything not listed is kept
# lower-cased. Only unambiguous synonyms are merged ("Without P" is left as it is).
HISTOLOGY_NAMES = {
    "fibro adenoma": "fibroadenoma",
    "dilation of duct": "duct dilation",
    "dilation duct": "duct dilation",
    "icnst": "ICNST",
    "invasive carcinoma of no special type, icnst": "ICNST",
    "tubularcarcinoma": "tubular carcinoma",
    "benign": "benign, unspecified",
    "dcis": "DCIS",
    "bidp": "BIDP",
    "without p": "Without P",
}


def standardize_histology(name):
    """Canonical histology name (NaN stays NaN)."""
    if pd.isna(name):
        return name
    key = " ".join(str(name).split()).lower()
    return HISTOLOGY_NAMES.get(key, key)


def load_labels(dataset_dir):
    """Per session id, 'BIRADS' (e.g. '4A') and 'Pathology' ('malignant'/'benign', NaN if the
    digest has no label)."""
    digest = pd.concat(
        [pd.read_csv(p) for p in sorted(dataset_dir.glob("*_patients_digest.csv"))]
    )
    # a session can have several scans, with the same label
    first = digest.groupby("session_id")[["birads", "is_malignant", "diagnostic"]].first()
    return pd.DataFrame(
        {
            "BIRADS": first["birads"],
            "Pathology": first["is_malignant"].map(
                {True: "malignant", False: "benign"}
            ),
            "Histology": first["diagnostic"].map(standardize_histology),
        }
    )


def main():
    args = parse_args()
    save_gt_to = args.save_gt_to or args.save_to.with_name(args.save_to.stem + "_gt.csv")

    with open(args.predictions, "rb") as f:
        predictions = pickle.load(f)
    labels = load_labels(args.dataset_dir)

    pred_rows, gt_rows = [], []
    for pred_dict in predictions:
        # img_path is <dataset>/<case>_bmode_seg_frame.png
        case_id = Path(pred_dict["img_path"]).stem.split("_")[0]
        with open(args.dataset_dir / f"{case_id}_lesion_delin.json") as f:
            delin = json.load(f)
        pixel_size_mm = delin["pixel_size_mm"]

        pred_mask = mask_from_rle(pred_dict["masks"][0])
        gt_mask = rasterize_polygon(polygon_from_delin(delin), *pred_mask.shape)
        for mask, rows in ((pred_mask, pred_rows), (gt_mask, gt_rows)):
            rows.append(
                pd.Series(
                    {
                        "ID": case_id,
                        **compute_lesion_shape_features(mask, pixel_size_mm),
                        "convexity_defect": mask_convexity_defect(mask),
                    }
                )
            )

    for rows, path in ((pred_rows, args.save_to), (gt_rows, save_gt_to)):
        df = pd.DataFrame(rows)
        for column in ("BIRADS", "Pathology", "Histology"):
            df[column] = df["ID"].map(labels[column])
        unlabelled = df["Pathology"].isna()
        if unlabelled.any():
            print(
                f"Dropping {unlabelled.sum()} cases without a label: "
                f"{df.loc[unlabelled, 'ID'].tolist()}"
            )
            df = df[~unlabelled]
        df.to_csv(path)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
