#!/bin/bash
# Local coordination only; every GPU workload stays in remote tmux.
set -eu
cd "$(dirname "$0")/../../.."
for m in "$@"; do
  n=99
  if [[ "$m" = I* ]]; then n=24; fi
  if [[ "$m" = B* ]]; then continue; fi
  until [[ -s "experiments/phase13/inputs/$m.jsonl" ]] && [[ $(wc -l <"experiments/phase13/inputs/$m.jsonl") -eq $n ]]; do sleep 10; done
done
until ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" '! tmux has-session -t uiuc13 2>/dev/null && test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 11000'; do sleep 15; done
bash scripts/phase13/uiuc/submit.sh "$@"
