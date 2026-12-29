#!/bin/bash
set -eu
cd "$(dirname "$0")/../../experiments/phase13/deberta"
until ssh -o BatchMode=yes -o ConnectTimeout=8 "${NL4OPT_HOST:?set NL4OPT_HOST}" 'cd phase13/deberta && test -e complete && ../..//nl4opt/nl4opt-ner/bin/python -c "import torch; z=torch.load(\"best_by_dev_loss.pt\",weights_only=True,map_location=\"cpu\",mmap=True); torch.save({k[4:]:v for k,v in z.items() if k.startswith(\"crf.\")},\"crf.pt\")"'; do sleep 20; done
copy13() {
 for i in {1..12}; do
 if rsync -a --partial "$@"; then return 0; fi
 sleep 6
 done
 return 1
}
copy13 --exclude='best*.pt' --exclude=last.pt --exclude=smoke.pt "${NL4OPT_HOST:?set NL4OPT_HOST}":phase13/deberta/ .
copy13 "${NL4OPT_HOST:?set NL4OPT_HOST}":phase13/train.log "${NL4OPT_HOST:?set NL4OPT_HOST}":phase13/dl.log .
grep -v '.pt$' best.sha256 | shasum -a 256 -c -
date
copy13 "${NL4OPT_HOST:?set NL4OPT_HOST}":phase13/deberta/best_by_dev_loss.pt .
grep 'loss.pt' best.sha256 | shasum -a 256 -c -
copy13 "${NL4OPT_HOST:?set NL4OPT_HOST}":phase13/deberta/best_by_dev_f1.pt .
shasum -a 256 -c best.sha256
date
