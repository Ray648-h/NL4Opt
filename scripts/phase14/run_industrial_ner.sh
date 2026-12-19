#!/bin/bash
set -euo pipefail
cd ~/phase14
source ~/nl4opt/nl4opt-ner/bin/activate
r=$HOME/nl4opt/NL4Opt
export PYTHONPATH="$HOME/phase13:$r/task1/baseline:$r/scripts:$r" HF_HUB_OFFLINE=1
until [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -ge 15000 ]]; do
  echo "$(date -Iseconds) waiting for >=15GB free GPU memory..."
  sleep 10
done
date -Iseconds
python -u run_industrial_ner.py 2>&1 | tee mixed5.log
date -Iseconds
