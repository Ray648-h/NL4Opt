set -eo pipefail
COPYFILE_DISABLE=1 tar cf - -C scripts/phase14/test run.sh d1.py -C ../../../experiments/phase14/test/stage . | ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'mkdir -p phase14test && cd phase14test && ! tmux has-session -t test14 2>/dev/null && tar xf - && tmux new -d -s test14 "bash run.sh >>run.log 2>&1"'
