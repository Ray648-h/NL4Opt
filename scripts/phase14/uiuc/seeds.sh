#!/bin/bash
set -eu
cd ~/phase14uiuc
for i in {1..100}; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free > 11264 )); then
        for s in seed123 seed2026; do
            if [[ -e $HOME/phase14/$s/done && ! -e results/$s/done.json ]]; then
                bash run.sh "$s"
                break
            fi
        done
    fi
    if [[ -e results/seed123/done.json && -e results/seed2026/done.json ]];then exit 0;fi
    sleep 12
done
exit 2
