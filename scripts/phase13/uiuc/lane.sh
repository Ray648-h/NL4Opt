#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
lane=$1
shift
[[ $lane =~ ^[12]?$ ]]
for k in "$@"; do [[ $k =~ ^[a-zA-Z0-9_]+$ ]];done
session=uiuc13
if [[ -n $lane ]];then session=uiuc13lane$lane;fi
COPYFILE_DISABLE=1 tar -czf - -C scripts/phase13/uiuc job.py start.sh infer13.py -C ../../../experiments/phase13 inputs -C upstream improvements |
  ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" "mkdir -p ~/phase13uiuc && cd ~/phase13uiuc && ! tmux has-session -t $session 2>/dev/null && tar -xzf - && tmux new-session -d -s $session 'LANE=$lane bash start.sh $* >>queue$lane.log 2>&1'"
