#!/bin/bash
set -euxo pipefail
cd "$(dirname "$0")"/../../..
u=scripts/phase13/uiuc
d=experiments/phase13
until [[ -f $d/ensemble_complete ]];do sleep 10; done
for f in D1 D2 F1 F2 I1 I2;do test -s "$d/inputs/$f.jsonl";done
extra=""
if test -s "$d/inputs/D3.jsonl" && ! cmp -s "$d/inputs/D2.jsonl" "$d/inputs/D3.jsonl";then extra=D3;fi
idle(){
  ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" '! tmux ls 2>/dev/null | grep -q "^uiuc13"'
}
until idle;do sleep 15;done
until bash "$u/lane.sh" 1 B4 D1 I1;do sleep 8;done
until bash "$u/lane.sh" 2 B2 D2 I2;do sleep 8;done
until bash "$u/submit.sh" F1 F2 $extra;do sleep 8;done
until idle;do sleep 45;bash "$u/sync.sh" || true;done
for n in 1 2 3 4 5;do bash "$u/sync.sh" && break; sleep 10;done
for f in D1 D2 F1 F2 I1 I2 B2 B4 $extra;do test -s "$d/end_to_end/$f/done.json";done
touch "$d/uiuc_complete"
