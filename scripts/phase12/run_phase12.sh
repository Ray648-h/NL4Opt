#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:-features}
case "$stage" in features|retrieve|downstream|oracle|all) ;; *) exit 2;; esac
ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'mkdir -p ~/phase12 && ! tmux has-session -t retrieval12 2>/dev/null && ! tmux has-session -t oracle12 2>/dev/null'
rsync -a --exclude='__pycache__' phase10/NL4Opt/task1_retrieval scripts/phase12/remote.sh experiments/phase11/splits/frozen.json "${NL4OPT_HOST:?set NL4OPT_HOST}":phase12/
ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" "cd ~/phase12 && tmux new-session -d -s retrieval12 'bash remote.sh $stage >> run.log 2>&1' && tmux ls"
