#!/bin/bash
# Run CWQ prediction with default config
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python predict/predict.py --config configs/predict_cwq.yaml "$@"
