set -euxo pipefail
cd ~/phase14test
mkdir -p inputs
repo=~/nl4opt/NL4Opt
source ~/nl4opt/nl4opt-ner/bin/activate
export PYTHONPATH="$PWD:$repo/task1/baseline:$repo/scripts:$repo" HF_HUB_OFFLINE=1
mem(){ until [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -ge 11000 ]];do sleep 10;done; }
if [[ ! -f gen.json ]];then mem; (cd "$repo"; python -u ~/phase14test/features.py);fi
if [[ ! -f phrase_retrieval/memory_manifest.json ]];then python -u phrase.py;fi
if [[ ! -f phrase_retrieval/boundary.npz ]];then python -u neighbors.py;fi
if [[ ! -f inputs/F1.jsonl ]];then mem; python -u d1.py;fi
export PYTHONPATH="$HOME/phase11/uiuc11/deps:$HOME/phase11/uiuc11"
mem
~/nl4opt/nl4opt-gen/bin/python -u job.py B1 B2 B4
sha256sum test.jsonl inputs/* results/*/* > hash.txt
date
