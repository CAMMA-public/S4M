S4M_CHECKPOINT="weights/UltraS4M_majmin.pth"
DATASETS_ROOT="datasets"

# SAHZU (B-mode): the same runs as run.sh (BUSBRA fold 1)
DATASET_NAME="sahzu_dataset"                # holds <case_id>_lesion_delin.json ground truth
IMAGE_TYPE="bmode"

uv run --no-sync scripts/create_sahzu_coco.py --dataset-dir ${DATASETS_ROOT}/${DATASET_NAME}

export PYTHONPATH=$PYTHONPATH:.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Prompt point strategy sweeps on SAHZU, 4 to 8 total points (4 prompt points + N-4 corrective points),
# as read by notebooks/manuscript/points_vs_performance.py. Flags as in dev's run.sh: outer edge, pool dilation 10,
# weights 0.6/0.4 for majmin (extreme fixes 1.0/0.0 itself, the axis-crossing rule has no weights).
# Corrective points: S4M's simulator (s4m) or furthest-point sampling (furthest), 4 points = no correction.

WORK_DIR=work_dir/sahzu_test
for POLES in majmin extreme; do
    WEIGHTS=$([ "$POLES" = extreme ] && echo "" || echo "--w-main 0.6 --w-ortho 0.4")
    for N_POINTS in 4 5 6 7 8; do
        uv run --no-sync scripts/segment.py \
            --dataset sahzu --modality $IMAGE_TYPE \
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
    --dataset sahzu --modality $IMAGE_TYPE \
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
            --dataset sahzu --modality $IMAGE_TYPE \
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

# --- robustness of the 4 ellipse axis-crossing points to the size of the sampling region (SAHZU) ---
# S4M's random pool sampling (--pool-random) around the ellipse axis crossings, on a larger region:
# TANGENT is the half-width (px) of the pool along the boundary (--pole-lateral, measured along the
# contour), NORMAL the side (px) of the square kernel dilating it, i.e. its extent across the boundary
# (--pole-erosion, 1 = none). Here TANGENT=70, NORMAL=20. Run R draws different random points (--seed R);
# 4 points, no corrections. Runs already done are skipped.
SAMPLING_DIR="work_dir/sahzu_robustness/sampling"
# Reference (ΔDice baseline and distance anchor of notebooks/sahzu_robustness_sampling.py): the fixed crossing
# points with no widening and no dilation (no --pole-lateral, --pole-erosion 1, no --pool-random), the same point
# for every (TANGENT, NORMAL) pair. Outside SAMPLING_DIR so the evaluation below does not take it for a sampled run.
SAMPLING_REFERENCE_DIR="work_dir/sahzu_robustness/sampling_reference"
uv run --no-sync scripts/segment.py \
  --dataset sahzu --modality "$IMAGE_TYPE" \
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
  --dataset sahzu --modality "$IMAGE_TYPE" \
  --sampling-dir "$SAMPLING_DIR"

uv run --no-sync scripts/eval_sahzu_robustness.py \
  --dataset sahzu \
  --runs-dir "$SAMPLING_DIR" \
  --baseline "$SAMPLING_REFERENCE_DIR" \
  --output "$SAMPLING_DIR/dice.csv"

# --- same for SAHZU (B-mode); also writes the labels (BIRADS, Pathology, Histology) from the patient digests ---
# Cases without a label are dropped (the script prints them). Features are in mm (the case's pixel_size_mm).
SAHZU_ELLIPSE_RUNS=work_dir/sahzu/ellipse_axis_crossing
for RUN in "UltraS4M_4pts:ellipse_4pts" "UltraS4M_furthest_corr_8pts:ellipse_furthest_8pts" "UltraS4M_s4m_corr_8pts:ellipse_s4m_8pts"; do
    uv run --no-sync scripts/create_sahzu_features_dataset.py \
        --predictions "${SAHZU_ELLIPSE_RUNS}/${RUN%%:*}/predictions.pkl" \
        --dataset-dir ${DATASETS_ROOT}/sahzu_dataset \
        --save-to ${DATASETS_ROOT}/sahzu_${RUN##*:}_shape_features.csv \
        --save-gt-to ${DATASETS_ROOT}/sahzu_gt_shape_features.csv
done

# Simulated "rule 4" refinement (src/dynamic_refinement.py): each case takes the prefix run (4 to 8 points, furthest
# corrective points) its accepted points give, decided with the ground-truth Dice as oracle (an upper bound).
# Adds an 'n_points' column. Writes datasets/sahzu_ellipse_cond_refin_shape_features.csv.
uv run --no-sync scripts/create_sahzu_rule4_features_dataset.py \
    --runs-dir "${SAHZU_ELLIPSE_RUNS}" \
    --dataset-dir ${DATASETS_ROOT}/sahzu_dataset
