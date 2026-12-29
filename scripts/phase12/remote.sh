#!/bin/bash
set -euxo pipefail
d=$HOME/phase12
exec 9>"$d/.lock"
flock -n 9
mkdir -p "$d/results"
cd ~/nl4opt/NL4Opt
source ../nl4opt-ner/bin/activate
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/task1/baseline:$PWD/scripts:$PWD:$d/task1_retrieval"
trap 'echo "$1 $? $(date -Iseconds)" >> "$d/status.txt"' EXIT
date -Iseconds
nvidia-smi
python -m pip list --format=freeze > "$d/ner.env"
python "$d/task1_retrieval/test_core.py"
for job in features retrieve downstream oracle; do
 if [[ "$job" == "$1" || ("$1" == all && "$job" != oracle) ]]; then
  python -u "$d/task1_retrieval/$job.py"
 fi
done
