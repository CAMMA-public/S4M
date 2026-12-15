S4M_CHECKPOINT="weights/UltraS4M_majmin.pth"
DATASETS_ROOT="datasets"

# # BUSBRA reproduce results
DATASET_NAME="BUSBRA"                       # holds <case_id>_lesion_delin.json ground truth, see docs/sahzu-dataset.md

uv run --no-sync scripts/create_busbra_coco.py --output ${DATASETS_ROOT}/${DATASET_NAME}/annotation_coco.json
uv run --no-sync scripts/create_busbra_coco.py --fold 1 --output ${DATASETS_ROOT}/${DATASET_NAME}/annotation_coco_fold1.json

export PYTHONPATH=$PYTHONPATH:. 
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

for N_POINTS in 4 8; do
  N_REFINEMENTS=$((N_POINTS - 4))

	# uv run mim test mmdet S4M/configs/S4M/busbra_majmin.py \
	#        --checkpoint weights/UltraS4M_majmin.pth \
	#        --cfg-options model.num_mask_refinements=$N_REFINEMENTS \
	#        --work-dir ./work_dir/busbra_fold1_mim/UltraS4M_majmin_${N_POINTS}pts

    uv run --no-sync scripts/segment.py \
        --dataset busbra \
        --checkpoint "$S4M_CHECKPOINT" \
        --ann-file "${DATASETS_ROOT}/${DATASET_NAME}/annotation_coco_fold1.json" \
        --num-refinements "$N_REFINEMENTS" \
        --seed 0 \
        --work-dir "work_dir/busbra_fold1/UltraS4M_majmin_${N_POINTS}pts"

done
