#!/bin/bash
set -euxo pipefail
cd ~/phase14uiuc
exec 9>lock
flock -n 9
mkdir -p inputs
trap 'echo "$* $? $(date -Iseconds)" >>status.txt' EXIT
export PYTHONPATH=$HOME/phase11/uiuc11/deps:$HOME/phase11/uiuc11 HF_HUB_OFFLINE=1
~/nl4opt/nl4opt-gen/bin/python -u job.py "$@"
