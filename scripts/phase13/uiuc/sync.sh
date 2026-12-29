#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../../..
d=experiments/phase13/end_to_end
mkdir -p "$d"
ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'set -e; cd phase13uiuc; shopt -s nullglob; logs=(queue*.log old-B3*/run.log); cd results; files=(); for f in */done.json; do if test -f "$f"; then files+=("${f%/*}"); fi; done; test ${#files[@]} -gt 0; for dir in "${files[@]}";do sha256sum "$dir"/*;done > manifest.sha256; tar -czf - manifest.sha256 "${files[@]}" -C .. "${logs[@]}" status.txt' | tar -xzf - -C "$d"
(cd "$d" && shasum -a 256 -c manifest.sha256 > verify.log)
python3 scripts/phase13/uiuc/report.py
