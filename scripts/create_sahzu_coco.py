#!/usr/bin/env python
"""Convert the sahzu dataset (<case>_<frame>_seg_frame.png + <case>_lesion_delin.json)
to COCO json files, one per frame type (bmode / ceus), so that S4M can be evaluated
with its standard test pipeline, which derives the major/minor prompt points from
the ground-truth lesion mask (GetAnatomicalPoles). lesion_points.json is NOT used.

Usage:
    python scripts/create_sahzu_coco.py
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from polygons import polygon_from_delin, rasterize_polygon  # noqa: E402

FRAMES = ("bmode", "ceus")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="datasets/sahzu_dataset")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.dataset_dir)
    cases = sorted(p.name.removesuffix("_lesion_delin.json") for p in root.glob("*_lesion_delin.json"))

    for frame in FRAMES:
        images, annotations = [], []
        for case in cases:
            image_path = root / f"{case}_{frame}_seg_frame.png"
            with Image.open(image_path) as im:
                width, height = im.size
            with open(root / f"{case}_lesion_delin.json") as f:
                delin = json.load(f)
            mask = rasterize_polygon(polygon_from_delin(delin), height, width)
            assert mask.any(), f"{case}: empty mask"

            rle = mask_utils.encode(mask.astype("uint8", order="F"))
            rle["counts"] = rle["counts"].decode()
            x, y, w, h = (float(v) for v in mask_utils.toBbox(rle))
            image_id = len(images)
            images.append(
                {"file_name": image_path.name, "height": height, "width": width, "id": image_id}
            )
            annotations.append(
                {
                    "id": image_id,
                    "image_id": image_id,
                    "iscrowd": 0,
                    "category_id": 1,
                    "bbox": [x, y, w, h],
                    "area": int(mask.sum()),
                    "segmentation": rle,
                }
            )
        out = {
            "info": {"description": f"sahzu {frame}"},
            "images": images,
            "annotations": annotations,
            "categories": [{"supercategory": "lesion", "id": 1, "name": "lesion"}],
        }
        out_path = root / f"annotation_coco_{frame}.json"
        with open(out_path, "w") as f:
            json.dump(out, f)
        print(f"Wrote {len(images)} cases to {out_path}")


if __name__ == "__main__":
    main()
