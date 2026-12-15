_base_ = [
    "./S4M_majmin.py",
]

metainfo = {
    "classes": ("background", "benign", "malignant"),
    "palette": [(0, 0, 0), (0, 128, 0), (220, 20, 60)],
}

test_dataloader = dict(
    dataset=dict(
        data_root="datasets/BUSBRA",
        metainfo=metainfo,
        data_prefix=dict(img="Images"),
        ann_file="annotation_coco_fold1.json",
    ),
)

orig_test_evaluator = _base_.test_evaluator

orig_test_evaluator[0]["ann_file"] = "datasets/BUSBRA/annotation_coco_fold1.json"
orig_test_evaluator[1]["ann_file"] = "datasets/BUSBRA/annotation_coco_fold1.json"

test_evaluator = orig_test_evaluator
