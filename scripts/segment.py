#!/usr/bin/env python
"""Segment BUSBRA (fold 1) or SAHZU with S4M, whatever the prompt point strategy.

Replaces scripts/segment_busbra.py and scripts/segment_sahzu.py (``--poles majmin``, the default, is
their protocol: the dataset's own test pipeline, as ``mim test mmdet S4M/configs/S4M/busbra_majmin.py``).

``--poles`` selects how the four prompt points are drawn from the ground-truth mask (all three
are S4M's projection-ranking-sampling pipeline: boundary pixels, ROI dilation, random pixel in the
pool at each end of two axes, see ``GetAnatomicalPoles``):

  majmin   (default) the PCA axes of the lesion boundary, w_main=0.6, w_ortho=0.4 (``--w-main`` and
           ``--w-ortho`` change the weights of majmin and ellipse).
  extreme  the fixed horizontal/vertical image axes, no orthogonality term (S4M paper's extreme
           points, ``GetAnatomicalPolesFixedAxis``, w_main=1, w_ortho=0, prompt type EXTREME).
  ellipse  the axes of an ellipse fitted to the mask boundary pixels (``GetEllipsePoles`` in
           src/ellipse_poles.py, w_main=0.6, w_ortho=0.4, prompt type MAJMIN).
  ellipse-axis-crossing, pca-axis-crossing  the pool at each axis end is where the axis crosses the lesion
           (``GetEllipseAxisCrossingPoles`` / ``GetPCAAxisCrossingPoles``), the rule of the precomputed
           ellipsis points: among the boundary pixels on that side of the center, the 5% closest to the axis
           line, then the 10% of those farthest from the center. The point is the mean of the pool after
           S4M's dilation (``--pool-random``: a random pixel of it), searched on the outer edge by default.
           The pool is only 2-3 boundary pixels; ``--pole-lateral PX`` widens it along the boundary (PX
           pixels each side) and ``--pole-erosion`` sets its extent across the boundary.

``--smooth-masks [s4m|keep-area]`` smooths the masks (off by default, so the stored runs have the raw masks:
the 256x256 logits thresholded then upsampled, hence blocky contours); see src/mask_smoothing.py.

The points are random (``--seed``). ``--num-refinements N`` adds N corrective points, total points
= 4 + N, chosen by ``--corrections``:

  s4m       (default) S4M's own simulator: a random pixel of the prediction/ground-truth error,
            positive if missed, negative if overflowing.
  furthest  furthest-point sampling on the fly (src/furthest_corrections.py): each point is a positive
            point on the ground-truth boundary, the farthest from the four prompt points and the
            corrective points already added. Deterministic given the prompt points, independent of
            the prediction.

Predicted masks (RLE), scores, the four prompt points and the corrective points are dumped to ``<work-dir>/predictions.pkl``
for offline analysis (see notebooks/reproduce_busbra.py), in addition to the usual mmdet metrics.
Never point --work-dir at an existing run.

Usage (from the repo root):

    python scripts/create_busbra_coco.py        # or scripts/create_sahzu_coco.py
    python scripts/segment.py \\
      --dataset busbra --poles extreme \\
      --checkpoint weights/UltraS4M_majmin.pth \\
      --num-refinements 2 --seed 0 \\
      --work-dir outputs/extreme_points/busbra_fold1/UltraS4M_extreme_6pts
"""

import argparse
import os
import pickle

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
from mmdet.registry import METRICS
from mmdet.structures.mask import encode_mask_results
from mmengine.config import Config
from mmengine.evaluator import BaseMetric
from mmengine.runner import Runner
from src.ellipse_poles import (  # noqa: F401
    GetEllipseAxisCrossingPoles,
    GetEllipsePoles,
    GetPCAAxisCrossingPoles,
)  # register the transforms
from src.furthest_corrections import use_furthest_corrections
from src.mask_smoothing import use_smoothed_masks


@METRICS.register_module()
class DumpPredMasks(BaseMetric):
    """Keep only what is needed offline: id, path, shape, RLE mask and score."""

    def __init__(self, out_file_path, **kwargs):
        super().__init__(**kwargs)
        self.out_file_path = out_file_path

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            pred = sample["pred_instances"]
            # correction points added by S4M's refinement rounds, if any, in original
            # image pixels (x, y), shape (n_instances, n_corrections, 2), and their labels
            gt = sample.get("gt_instances", {})
            points = gt.get("interactive_points") if hasattr(gt, "get") else None
            types = gt.get("interactive_points_types") if hasattr(gt, "get") else None
            scale = np.asarray(sample["scale_factor"], dtype=np.float32)
            if points is not None:
                points = (points.detach().cpu().numpy() - 0.5) / scale
                types = types.detach().cpu().numpy()
            # the four prompt points of each instance (random draws, so worth recording), in
            # original image pixels (x, y), shape (n_instances, 4, 2)
            pools = gt.get("anatomical_pole_pools") if hasattr(gt, "get") else None
            if pools is not None:
                pools = (pools.detach().cpu().numpy() - 0.5) / scale
            self.results.append(
                dict(
                    img_id=sample["img_id"],
                    img_path=sample["img_path"],
                    ori_shape=tuple(sample["ori_shape"]),
                    masks=encode_mask_results(pred["masks"].detach().cpu().numpy()),
                    scores=pred["scores"].detach().cpu().numpy(),
                    interactive_points=points,
                    interactive_types=types,
                    prompt_points=pools,
                )
            )

    def compute_metrics(self, results):
        with open(self.out_file_path, "wb") as f:
            pickle.dump(results, f)
        return {}


DATASETS = {
    "busbra": dict(
        config="S4M/configs/S4M/busbra_majmin.py",
        ann_file="datasets/BUSBRA/annotation_coco_fold1.json",
    ),
    "sahzu": dict(
        config="S4M/configs/S4M/sahzu_majmin.py",
        ann_file="datasets/sahzu_dataset/annotation_coco_{modality}.json",
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument(
        "--poles",
        choices=[
            "majmin",
            "extreme",
            "ellipse",
            "ellipse-axis-crossing",
            "pca-axis-crossing",
        ],
        default="majmin",
    )
    parser.add_argument(
        "--pole-erosion",
        type=int,
        default=None,
        help="size of the square kernel dilating each pool (default 10; 1 = no dilation)",
    )
    parser.add_argument(
        "--edge",
        choices=["inner", "outer"],
        default="outer",
        help="boundary the poles are searched on: mask minus its erosion (inner, S4M) or its dilation minus the mask (outer, one pixel outside). Default: outer for the axis-crossing poles, inner otherwise",
    )
    parser.add_argument(
        "--pool-random",
        action="store_true",
        help="axis-crossing poles only: the point is a random pixel of the (dilated) pool instead of its mean",
    )
    parser.add_argument(
        "--pole-lateral",
        type=float,
        default=None,
        help="axis-crossing poles only: widen the pool along the boundary to every pixel within this many pixels (measured along the boundary) of the axis crossing; --pole-erosion then sets the extent across it. Default: the 2-3 pixels of the crossing",
    )
    parser.add_argument(
        "--w-main",
        type=float,
        default=None,
        help="majmin/ellipse: weight of the projection on the axis (default 0.6)",
    )
    parser.add_argument(
        "--w-ortho",
        type=float,
        default=None,
        help="majmin/ellipse: weight of the distance to the axis (default 0.4)",
    )
    parser.add_argument(
        "--modality", choices=["bmode", "ceus"], default="bmode", help="SAHZU only"
    )
    parser.add_argument(
        "--ann-file",
        default=None,
        help="COCO json (default: fold 1 for BUSBRA, per modality for SAHZU)",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-refinements", type=int, default=0)
    parser.add_argument("--corrections", choices=["s4m", "furthest"], default="s4m")
    parser.add_argument(
        "--smooth-masks",
        nargs="?",
        const="s4m",
        choices=["s4m", "keep-area"],
        help="smooth the predicted masks (src/mask_smoothing.py): s4m, S4M's own post-processing (threshold 0.5, cleaning, smoothing; the masks shrink ~6%%), keep-area, the same smoothing cut so each mask keeps the number of pixels of the raw one",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="seed of S4M's random sampling"
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--indices", type=int, default=None, help="only first N cases")
    return parser.parse_args()


def main():
    args = parse_args()
    ds = DATASETS[args.dataset]
    if args.corrections == "furthest":
        use_furthest_corrections()
    if args.smooth_masks:
        use_smoothed_masks(args.smooth_masks)
    ann_file = args.ann_file or ds["ann_file"].format(modality=args.modality)
    cfg = Config.fromfile(ds["config"])
    cfg.work_dir = args.work_dir
    cfg.load_from = args.checkpoint
    cfg.model.num_mask_refinements = args.num_refinements
    if args.seed is not None:
        cfg.randomness = dict(seed=args.seed)
    cfg.test_dataloader.dataset.ann_file = os.path.basename(ann_file)

    # the dataset's own majmin test pipeline, with the PCA axes swapped for the other strategies'
    for step in cfg.test_dataloader.dataset.pipeline:
        if step["type"] == "GetEdgeMask":
            step.update(edge_type=args.edge)
        if step["type"] != "GetAnatomicalPoles":
            continue
        if args.poles == "extreme":
            step.update(type="GetAnatomicalPolesFixedAxis", w_main=1.0, w_ortho=0.0)
        elif args.poles == "ellipse":
            step.update(
                type="GetEllipsePoles"
            )  # keeps the config's w_main=0.6, w_ortho=0.4
        elif args.poles.endswith("axis-crossing"):
            assert args.w_main is None, "axis-crossing poles do not use the weights"
            cls = (
                "GetEllipseAxisCrossingPoles"
                if args.poles.startswith("ellipse")
                else "GetPCAAxisCrossingPoles"
            )
            step.update(type=cls, average_pool=not args.pool_random)
            if args.pole_lateral is not None:
                step.update(lateral_px=args.pole_lateral)
        assert args.poles.endswith("axis-crossing") or not (
            args.pool_random or args.pole_lateral
        ), "--pool-random and --pole-lateral need an axis-crossing --poles"
        step.update(edge_key=f"edge_masks_{args.edge}")
        if args.pole_erosion is not None:
            step.update(pole_erosion=args.pole_erosion)
        if args.poles in ("majmin", "ellipse") and args.w_main is not None:
            assert args.w_ortho is not None, "give --w-main and --w-ortho together"
            step.update(w_main=args.w_main, w_ortho=args.w_ortho)

    if args.indices is not None:
        cfg.test_dataloader.dataset.indices = args.indices
    for metric in cfg.test_evaluator:
        if "ann_file" in metric:
            metric["ann_file"] = ann_file
    cfg.test_evaluator = list(cfg.test_evaluator) + [
        dict(type="DumpPredMasks", out_file_path=f"{args.work_dir}/predictions.pkl")
    ]
    Runner.from_cfg(cfg).test()


if __name__ == "__main__":
    main()
