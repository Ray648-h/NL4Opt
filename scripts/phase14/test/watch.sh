set -e
until ssh -o BatchMode=yes nl4opt-cloud 'test -s phase14test/hash.txt';do sleep 75;done
bash scripts/phase14/test/sync.sh
