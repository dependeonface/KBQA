#!/bin/bash
# Run full evaluation pipeline: execute LF -> process results -> evaluate
#
# Usage:
#   ./evaluate/run_eval.sh cwq outputs/generated_logical_form/CWQ_meta_beam83_qwen_top40_reflect_prob.json
#   ./evaluate/run_eval.sh wqsp outputs/generated_logical_form/WQSP_meta_beam83_qwen_top40_reflect_prob.json

set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

DATASET="${1:?Usage: run_eval.sh <cwq|wqsp> <input_lf_file>}"
INPUT_LF="${2:?Usage: run_eval.sh <cwq|wqsp> <input_lf_file>}"

BASENAME=$(basename "$INPUT_LF" .json)
SEARCHED="outputs/searched_results/${BASENAME}.json"
EVALUATED="outputs/evaluated_results/${BASENAME}.json"

echo "=== Step 1: Execute logical forms ==="
python evaluate/execute_lf.py --dataset "$DATASET" --input "$INPUT_LF" --output "$SEARCHED"

echo "=== Step 2: Append golden answers and refine ==="
python evaluate/process_results.py --dataset "$DATASET" --input "$SEARCHED" --output "$EVALUATED"

echo "=== Step 3: Evaluate ==="
python evaluate/evaluate.py --input "$EVALUATED"

echo "Done. Results at: $EVALUATED"
