#!/usr/bin/env bash
# Robustness of the 4 ellipsis axis-crossing points to the size of the sampling region (see run.sh).
# For every (TANGENT, NORMAL) pair, S4M is run --runs times with 4 points and no corrections; run R
# uses seed R, hence other random points in the pool. Runs already done are skipped.
#
# Usage (repo root):
#   scripts/run_sampling_robustness.sh [--runs 30] [--tangents "70"] [--normals "20"] \
#       [--dataset busbra] [--modality bmode] [--sampling-dir work_dir/busbra_robustness/sampling]
set -euo pipefail

RUNS=30
TANGENTS="70"
NORMALS="20"
DATASET="busbra"
MODALITY="bmode"   # SAHZU only
SAMPLING_DIR="work_dir/busbra_robustness/sampling"
S4M_CHECKPOINT="weights/UltraS4M_majmin.pth"

while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS="$2" ;;
    --tangents) TANGENTS="$2" ;;
    --normals) NORMALS="$2" ;;
    --dataset) DATASET="$2" ;;
    --modality) MODALITY="$2" ;;
    --sampling-dir) SAMPLING_DIR="$2" ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
  shift 2
done

for TANGENT in $TANGENTS; do
  for NORMAL in $NORMALS; do
    for RUN in $(seq 0 $((RUNS - 1))); do
      WORK_DIR="$SAMPLING_DIR/tangent${TANGENT}_normal${NORMAL}/run${RUN}"
      [ -f "$WORK_DIR/predictions.pkl" ] && continue
      uv run --no-sync scripts/segment.py \
        --dataset "$DATASET" --modality "$MODALITY" \
        --poles ellipse-axis-crossing \
        --edge outer \
        --pool-random \
        --pole-lateral "$TANGENT" \
        --pole-erosion "$NORMAL" \
        --checkpoint "$S4M_CHECKPOINT" \
        --num-refinements 0 \
        --seed "$RUN" \
        --work-dir "$WORK_DIR"
    done
  done
done
