_base_ = [
    "./S4M_majmin.py",
]

metainfo = {
    "classes": ("lesion",),
    "palette": [(220, 20, 60)],
}

# bmode by default; scripts/segment_sahzu.py overrides the annotation file for ceus.
test_dataloader = dict(
    dataset=dict(
        data_root="datasets/sahzu_dataset",
        metainfo=metainfo,
        data_prefix=dict(img=""),
        ann_file="annotation_coco_bmode.json",
    ),
)

orig_test_evaluator = _base_.test_evaluator

orig_test_evaluator[0]["ann_file"] = "datasets/sahzu_dataset/annotation_coco_bmode.json"
orig_test_evaluator[1]["ann_file"] = "datasets/sahzu_dataset/annotation_coco_bmode.json"

test_evaluator = orig_test_evaluator
