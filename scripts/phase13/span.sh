#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export MPLCONFIGDIR="${TMPDIR:-/tmp}/phase12plots"
for script in phrase neighbors rerank span_analysis sensitivity; do
 python3 "phase10/NL4Opt/task1_span/$script.py" >>"experiments/phase13/$script.log" 2>&1
done
