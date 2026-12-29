#!/bin/bash
set -euxo pipefail
cd ~/phase13
exec 9>train.lock
flock -n 9
mkdir -p deberta
if test -f deberta/complete; then exit; fi
while ! test -f verified; do tmux has-session -t dl13 || exit 2; sleep 5; done
source ~/nl4opt/nl4opt-ner/bin/activate
r=$HOME/nl4opt/NL4Opt
export PYTHONPATH="$PWD:$r/task1/baseline:$r/scripts:$r" HF_HUB_OFFLINE=1
pip freeze >deberta/environment.txt
sha256sum model/* "$r"/task1/data/{dev/dev,train/train}.txt train13.py core.py >deberta/inputs.sha256
date -Iseconds
nvidia-smi
python -u train13.py
date -Iseconds
cd deberta
sha256sum best*pt *.jsonl training_log.csv > best.sha256
touch complete
