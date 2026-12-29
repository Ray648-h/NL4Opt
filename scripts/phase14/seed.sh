#!/bin/bash
set -euo pipefail
cd ~/phase14
[[ $1 = 123 || $1 = 2026 ]]
[[ $(date +%Y%m%d%H%M) < 202612191507 ]]
d="$PWD/seed$1"
mkdir -p "$d"
cd "$d"
test ! -f done || exit 0
source ~/nl4opt/nl4opt-ner/bin/activate
r=$HOME/nl4opt/NL4Opt
export PYTHONPATH="$HOME/phase13:$r/task1/baseline:$r/scripts:$r" HF_HUB_OFFLINE=1
for f in model source.json verified; do test -e "$f" || ln -s "$HOME/phase13/$f" .; done
tmp=/dev/shm/phase14-$USER-$1
mkdir -pm 700 "$tmp"
test -e deberta || ln -s "$tmp" deberta
sed -e "s/seed=42/seed=$1/" -e "s/seed(42)/seed($1)/g" -e "s/if not (D\/'last.pt').exists():/if False:/" "$HOME/phase13/train13.py" >train_seed.py
date -Iseconds
python -u train_seed.py
date -Iseconds
cp deberta/{best_by_dev_loss.pt,training_log.csv,gen.jsonl,config.yaml,lengths.json} .
sha256sum best_by_dev_loss.pt gen.jsonl training_log.csv >SHA256SUMS
touch done
