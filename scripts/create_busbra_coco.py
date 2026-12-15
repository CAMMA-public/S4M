#!/usr/bin/env python
"""Convert the BUSBRA dataset (Images/ + Masks/ + bus_data.csv) to a COCO json.

One annotation per image (the whole binary lesion mask, RLE encoded), with the
pathology (benign/malignant) as category, so that S4M can be evaluated with the
standard ``mim test mmdet`` protocol, where the major/minor prompt points are
derived from the ground-truth mask by the test pipeline.

With ``--fold K`` only the images of fold K of 5-fold-cv.csv (its ``kFold`` column, i.e.
the images held out of the training of fold K) are written, to be used as a test set.

Usage:
    python scripts/create_busbra_coco.py \
      --dataset-dir datasets/BUSBRA \
      --output datasets/BUSBRA/annotation_coco.json

    python scripts/create_busbra_coco.py --fold 1 \
      --output datasets/BUSBRA/annotation_coco_fold1.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

CLASSES = ("benign", "malignant")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="datasets/BUSBRA")
    parser.add_argument("--output", default="datasets/BUSBRA/annotation_coco.json")
    parser.add_argument("--fold", type=int, choices=range(1, 6), help="keep only this held-out fold")
    parser.add_argument("--folds-csv", default=None, help="default: <dataset-dir>/5-fold-cv.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.dataset_dir)
    meta = pd.read_csv(root / "bus_data.csv")
    if args.fold is not None:
        folds = pd.read_csv(args.folds_csv or root / "5-fold-cv.csv")
        meta = meta[meta.ID.isin(folds.ID[folds.kFold == args.fold])]

    images, annotations, skipped = [], [], []
    for row in tqdm(meta.itertuples(), total=len(meta)):
        case_id = row.ID  # e.g. bus_0001-l
        image_path = root / "Images" / f"{case_id}.png"
        mask_path = root / "Masks" / f"mask_{case_id.removeprefix('bus_')}.png"
        if not image_path.exists() or not mask_path.exists():
            skipped.append((case_id, "missing file"))
            continue

        mask = np.asarray(Image.open(mask_path)) > 0
        height, width = mask.shape
        with Image.open(image_path) as im:
            assert im.size == (width, height), f"{case_id}: image/mask size mismatch"
        if not mask.any():
            skipped.append((case_id, "empty mask"))
            continue

        image_id = len(images)
        images.append(
            {"file_name": image_path.name, "height": height, "width": width, "id": image_id}
        )
        rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode()
        x, y, w, h = (float(v) for v in mask_utils.toBbox(rle))
        annotations.append(
            {
                "id": len(annotations),
                "image_id": image_id,
                "iscrowd": 0,
                "category_id": CLASSES.index(row.Pathology) + 1,
                "bbox": [x, y, w, h],
                "area": int(mask.sum()),
                "segmentation": rle,
            }
        )

    out = {
        "info": {"description": "BUSBRA", "url": "https://zenodo.org/records/8231412"},
        "images": images,
        "annotations": annotations,
        "categories": [
            {"supercategory": "lesion", "id": i + 1, "name": name}
            for i, name in enumerate(CLASSES)
        ],
    }
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"Wrote {len(images)} images / {len(annotations)} annotations to {args.output}")
    for case_id, why in skipped:
        print(f"skipped {case_id}: {why}")


if __name__ == "__main__":
    main()
