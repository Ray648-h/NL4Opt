#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../../..
d=experiments/phase14/e2e
mkdir -p "$d"
ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'set -e; cd phase14uiuc/results; files=(); for f in */done.json; do if test -f "$f"; then files+=("${f%/*}"); fi; done; test ${#files[@]} -gt 0; for dir in "${files[@]}";do sha256sum "$dir"/*;done > manifest.sha256; tar -czf - manifest.sha256 "${files[@]}" -C .. queue.log inputs status.txt' |tar -xzf - -C "$d"
(cd "$d" && shasum -a 256 -c manifest.sha256 >verify.log)
