#!/usr/bin/env bash
# Run V2 few-shot eval (span + attack mix) and copy results to Windows.
set -euo pipefail
cd /home/ray/projects/nl4opt/nl4opt-teamlong/subtask2

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

/home/ray/projects/nl4opt/venv/bin/python evaluate_decode_mix.py \
  --gpu 0 \
  --checkpoint output/v2_span_fewshot/20221018/best-checkpoint.mdl \
  --checkpoint-c output/v2_attack_fewshot/20221018/best-checkpoint.mdl \
  --test-file data/fewshot/test.jsonl \
  --output-dir results_v2_fewshot \
  --beam 2

# Copy the three strategy JSONs to the Windows industrial module.
mkdir -p /mnt/c/Users/Ray/nl4opt_push_staging/industrial/results/v2_fewshot
cp -f results_v2_fewshot/results_pred_greedy.json \
      results_v2_fewshot/results_pred_beam2.json \
      results_v2_fewshot/results_pred_constrained-beam2.json \
      /mnt/c/Users/Ray/nl4opt_push_staging/industrial/results/v2_fewshot/

echo "COPIED to Windows: results/v2_fewshot/"
ls -la /mnt/c/Users/Ray/nl4opt_push_staging/industrial/results/v2_fewshot/
