#!/bin/bash
ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'cd phase13; date; tmux ls; ls -lh model; tail -c 900 train.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv'
