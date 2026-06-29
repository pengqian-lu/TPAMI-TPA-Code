#!/bin/bash
# Full TPA pipeline for one model + dataset combination.
# Usage: ./scripts/run_full_pipeline.sh <dataset> <model> [quant]
#
# Examples:
#   ./scripts/run_full_pipeline.sh ragtruth llama2_7b
#   ./scripts/run_full_pipeline.sh hallurag llama2_13b int8
#
# Steps:
#   1. Attribution extraction (GPU)
#   2. POS feature aggregation (CPU)
#   3. TPA-POS detection (CPU)
#   4. TPA-Head detection (CPU)
#   5. TPA-Stack fusion (CPU)

set -euo pipefail

DATASET="${1:?Usage: $0 <dataset> <model> [quant]}"
MODEL="${2:?Usage: $0 <dataset> <model> [quant]}"
QUANT="${3:-}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON="${PYTHON:-python}"

QUANT_FLAG=""
if [ -n "$QUANT" ]; then
    QUANT_FLAG="--quant $QUANT"
fi

echo "========================================"
echo "TPA Pipeline: dataset=$DATASET model=$MODEL quant=${QUANT:-none}"
echo "========================================"

echo ""
echo "[Step 1/5] Attribution extraction (GPU)..."
$PYTHON "$SCRIPT_DIR/run_attribution.py" \
    --dataset "$DATASET" --model "$MODEL" --split train $QUANT_FLAG
$PYTHON "$SCRIPT_DIR/run_attribution.py" \
    --dataset "$DATASET" --model "$MODEL" --split test $QUANT_FLAG

echo ""
echo "[Step 2/5] POS feature aggregation (CPU)..."
$PYTHON "$SCRIPT_DIR/run_pos_features.py" \
    --dataset "$DATASET" --model "$MODEL" --split train $QUANT_FLAG
$PYTHON "$SCRIPT_DIR/run_pos_features.py" \
    --dataset "$DATASET" --model "$MODEL" --split test $QUANT_FLAG

echo ""
echo "[Step 3/5] TPA-POS detection (CPU)..."
$PYTHON "$SCRIPT_DIR/run_tpa_pos.py" \
    --dataset "$DATASET" --model "$MODEL" $QUANT_FLAG

echo ""
echo "[Step 4/5] TPA-Head detection (CPU)..."
$PYTHON "$SCRIPT_DIR/run_tpa_head.py" \
    --dataset "$DATASET" --model "$MODEL" $QUANT_FLAG

echo ""
echo "[Step 5/5] TPA-Stack fusion (CPU)..."
$PYTHON "$SCRIPT_DIR/run_tpa_stack.py" \
    --dataset "$DATASET" --model "$MODEL" $QUANT_FLAG

echo ""
echo "========================================"
echo "Pipeline complete: dataset=$DATASET model=$MODEL"
echo "========================================"
