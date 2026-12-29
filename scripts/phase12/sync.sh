#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
mkdir -p experiments/phase12
rsync -a --exclude='*.pt' --exclude='*.npy' --exclude='*.npz' "${NL4OPT_HOST:?set NL4OPT_HOST}":phase12/results/ experiments/phase12/
rsync -a --include='*.log' --include='*.env' --include='*.txt' --exclude='*' "${NL4OPT_HOST:?set NL4OPT_HOST}":phase12/ experiments/phase12/
