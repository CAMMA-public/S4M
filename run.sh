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

# WORK_DIR=work_dir/busbra_fold1
# for POLES in majmin extreme; do
#     WEIGHTS=$([ "$POLES" = extreme ] && echo "" || echo "--w-main 0.6 --w-ortho 0.4")
#     for N_POINTS in 4 5 6 7 8; do
#         uv run --no-sync scripts/segment.py \
#             --dataset busbra \
#             --poles $POLES $WEIGHTS \
#             --edge outer \
#             --pole-erosion 10 \
#             --checkpoint "$S4M_CHECKPOINT" \
#             --corrections s4m \
#             --num-refinements $((N_POINTS - 4)) \
#             --seed 0 \
#             --work-dir "${WORK_DIR}/${POLES}/UltraS4M_${N_POINTS}pts"
#     done
# done
#
# # ellipse axis-crossing poles: the 4-point run is shared by both kinds of corrections
# uv run --no-sync scripts/segment.py \
#     --dataset busbra \
#     --poles ellipse-axis-crossing \
#     --edge outer \
#     --pole-erosion 10 \
#     --checkpoint "$S4M_CHECKPOINT" \
#     --num-refinements 0 \
#     --seed 0 \
#     --work-dir "${WORK_DIR}/ellipse_axis_crossing/UltraS4M_4pts"
#
# for N_POINTS in 5 6 7 8; do
#     for CORRECTION in s4m furthest; do
#         uv run --no-sync scripts/segment.py \
#             --dataset busbra \
#             --poles ellipse-axis-crossing \
#             --edge outer \
#             --pole-erosion 10 \
#             --checkpoint "$S4M_CHECKPOINT" \
#             --corrections $CORRECTION \
#             --num-refinements $((N_POINTS - 4)) \
#             --seed 0 \
#             --work-dir "${WORK_DIR}/ellipse_axis_crossing/UltraS4M_${CORRECTION}_corr_${N_POINTS}pts"
#     done
# done

# --- robustness of the 4 ellipse axis-crossing points to the size of the sampling region (BUSBRA fold 1) ---
# S4M's random pool sampling (--pool-random) around the ellipse axis crossings, on a larger region:
# TANGENT is the half-width (px) of the pool along the boundary (--pole-lateral, measured along the
# contour), NORMAL the side (px) of the square kernel dilating it, i.e. its extent across the boundary
# (--pole-erosion, 1 = none). Here TANGENT=70, NORMAL=20. Run R draws different random points (--seed R);
# 4 points, no corrections. Runs already done are skipped.
SAMPLING_DIR="work_dir/busbra_robustness/sampling"
# Reference (ΔDice baseline and distance anchor of notebooks/busbra_robustness.py): the fixed crossing points
# with no widening and no dilation (no --pole-lateral, --pole-erosion 1, no --pool-random), the same point
# for every (TANGENT, NORMAL) pair. Outside SAMPLING_DIR so the evaluation below does not take it for a sampled run.
SAMPLING_REFERENCE_DIR="work_dir/busbra_robustness/reference"
uv run --no-sync scripts/segment.py \
  --dataset busbra \
  --poles ellipse-axis-crossing \
  --edge outer \
  --pole-erosion 1 \
  --checkpoint "$S4M_CHECKPOINT" \
  --num-refinements 0 \
  --seed 0 \
  --work-dir "$SAMPLING_REFERENCE_DIR"

N_SAMPLING_RUNS=100   # runs per pair (= random draws of each prompt point), --runs of the script
scripts/run_sampling_robustness.sh \
  --runs "$N_SAMPLING_RUNS" \
  --tangents "70" --normals "20" \
  --dataset busbra \
  --sampling-dir "$SAMPLING_DIR"

uv run --no-sync scripts/eval_robustness.py \
  --dataset busbra \
  --runs-dir "$SAMPLING_DIR" \
  --baseline "$SAMPLING_REFERENCE_DIR" \
  --output "$SAMPLING_DIR/dice.csv"

# --- shape-feature datasets of the ellipse axis-crossing segmentations (BUSBRA fold 1), for the classification notebook ---
# 4 points, and 8 points with furthest or S4M-sampled corrective points. Each call also writes the features of the
# ground-truth masks (--save-gt-to, the same file every time). Read by notebooks/shape_features_classification.py.
ELLIPSE_RUNS=work_dir/busbra_fold1/ellipse_axis_crossing
for RUN in "UltraS4M_4pts:axiscross4" "UltraS4M_furthest_corr_8pts:axiscross_furthest8" "UltraS4M_s4m_corr_8pts:axiscross_s4m8"; do
    uv run --no-sync scripts/create_busbra_features_dataset.py \
        --predictions "${ELLIPSE_RUNS}/${RUN%%:*}/predictions.pkl" \
        --ground-truth ${DATASETS_ROOT}/${DATASET_NAME}/bus_data.csv \
        --save-to ${DATASETS_ROOT}/busbra_${RUN##*:}_shape_features.csv \
        --save-gt-to ${DATASETS_ROOT}/busbra_gt_shape_features.csv
done
