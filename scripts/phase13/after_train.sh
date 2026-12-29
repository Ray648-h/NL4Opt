#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=experiments/phase13
until [[ -s $d/deberta/crf.pt && -s $d/deberta/best.sha256 ]] && (cd "$d/deberta" && grep -v '.pt$' best.sha256 | shasum -a256 -c -); do sleep 10; done
s=phase10/NL4Opt/task1_span
python3 "$s/ensemble13.py"
python3 "$s/fusion.py"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/phase12plots"
python3 scripts/phase13/visible.py
python3 scripts/phase13/industrial_summary.py
touch "$d/ensemble_complete"
