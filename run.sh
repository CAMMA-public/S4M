S4M_CHECKPOINT="weights/UltraS4M_majmin.pth"
DATASETS_ROOT="datasets"

# # BUSBRA reproduce results
DATASET_NAME="BUSBRA"                       # holds <case_id>_lesion_delin.json ground truth, see docs/sahzu-dataset.md

uv run --no-sync scripts/create_busbra_coco.py --output ${DATASETS_ROOT}/${DATASET_NAME}/annotation_coco.json
uv run --no-sync scripts/create_busbra_coco.py --fold 1 --output ${DATASETS_ROOT}/${DATASET_NAME}/annotation_coco_fold1.json

export PYTHONPATH=$PYTHONPATH:. 
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# uv run mim test mmdet S4M/configs/S4M/busbra_majmin.py \
#        --checkpoint weights/UltraS4M_majmin.pth \
#        --cfg-options model.num_mask_refinements=$N_REFINEMENTS \
#        --work-dir ./work_dir/busbra_fold1_mim/UltraS4M_majmin_${N_POINTS}pts

# Prompt point strategy sweeps on BUSBRA fold 1, 4 to 8 total points (4 prompt points + N-4 corrective points),
# as read by notebooks/manuscript/points_vs_performance.py. Flags as in dev's run.sh: outer edge, pool dilation 10,
# weights 0.6/0.4 for majmin (extreme fixes 1.0/0.0 itself, the axis-crossing rule has no weights).
# Corrective points: S4M's simulator (s4m) or furthest-point sampling (furthest), 4 points = no correction.

WORK_DIR=work_dir/busbra_fold1
for POLES in majmin extreme; do
    WEIGHTS=$([ "$POLES" = extreme ] && echo "" || echo "--w-main 0.6 --w-ortho 0.4")
    for N_POINTS in 4 5 6 7 8; do
        uv run --no-sync scripts/segment.py \
            --dataset busbra \
            --poles $POLES $WEIGHTS \
            --edge outer \
            --pole-erosion 10 \
            --checkpoint "$S4M_CHECKPOINT" \
            --corrections s4m \
            --num-refinements $((N_POINTS - 4)) \
            --seed 0 \
            --work-dir "${WORK_DIR}/${POLES}/UltraS4M_${N_POINTS}pts"
    done
done

# ellipse axis-crossing poles: the 4-point run is shared by both kinds of corrections
uv run --no-sync scripts/segment.py \
    --dataset busbra \
    --poles ellipse-axis-crossing \
    --edge outer \
    --pole-erosion 10 \
    --checkpoint "$S4M_CHECKPOINT" \
    --num-refinements 0 \
    --seed 0 \
    --work-dir "${WORK_DIR}/ellipse_axis_crossing/UltraS4M_4pts"

for N_POINTS in 5 6 7 8; do
    for CORRECTION in s4m furthest; do
        uv run --no-sync scripts/segment.py \
            --dataset busbra \
            --poles ellipse-axis-crossing \
            --edge outer \
            --pole-erosion 10 \
            --checkpoint "$S4M_CHECKPOINT" \
            --corrections $CORRECTION \
            --num-refinements $((N_POINTS - 4)) \
            --seed 0 \
            --work-dir "${WORK_DIR}/ellipse_axis_crossing/UltraS4M_${CORRECTION}_corr_${N_POINTS}pts"
    done
done
