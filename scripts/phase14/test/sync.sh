set -eo pipefail
cd "$(dirname "$0")"/../../../experiments/phase14/test
for i in {1..8}; do
 if ssh -o BatchMode=yes "${NL4OPT_HOST:?set NL4OPT_HOST}" 'cd phase14test && test -s hash.txt && tar czf - test.jsonl raw.jsonl gen.json run.log hash.txt results inputs'|tar xzf - && shasum -a256 -c hash.txt >verified.log; then exit 0;fi
 sleep 15
done
exit 1
