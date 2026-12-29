set -e
until ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'test -s phase14test/hash.txt';do sleep 75;done
bash scripts/phase14/test/sync.sh
