#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tar -cf - -C scripts/phase13 train.sh -C ../../phase10/NL4Opt/task1_span train13.py -C ../task1_retrieval core.py | ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'cd phase13 && ! tmux has-session -t train13 2>/dev/null && tar -xf - && tmux new -d -s train13 "bash train.sh >>train.log 2>&1"'
