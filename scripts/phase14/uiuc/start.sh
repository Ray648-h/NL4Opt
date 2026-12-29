#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../../..
for k in "$@"; do [[ "$k" =~ ^(seed123|seed2026|original|adapter|mixed)$ ]];done
COPYFILE_DISABLE=1 tar -czf - -C scripts/phase14/uiuc infer.py job.py run.sh -C ../../../experiments/phase13/upstream improvements |
ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" "mkdir -p phase14uiuc && cd phase14uiuc && ! tmux has-session -t ui14 2>/dev/null && tar -xzf - && tmux new -d -s ui14 'bash run.sh $* >>queue.log 2>&1'"
