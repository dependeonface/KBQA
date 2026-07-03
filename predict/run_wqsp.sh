#!/bin/bash
# Run WQSP prediction with default config
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python predict/predict.py --config configs/predict_wqsp.yaml "$@"
