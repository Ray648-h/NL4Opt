#!/bin/bash
# NL4Opt UIUC (1st place) training — local RTX 4060 8GB config
# batch 4 / accumulate 8 (effective batch 32, same as original 16x2) / fp32
cd /home/ray/projects/nl4opt/nl4opt-uiuc || exit 1

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_ENDPOINT=https://hf-mirror.com
export CUBLAS_WORKSPACE_CONFIG=:4096:8

exec /home/ray/projects/nl4opt/venv/bin/python -u train.py --config configs/local_8gb.json --seed 42
