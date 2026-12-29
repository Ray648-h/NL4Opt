#!/bin/bash
ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'cd ~/phase12; tmux ls; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; tail status.txt; tail -c 1100 run.log'
