#!/usr/bin/env bash
set -euxo pipefail

# Step 1: Run Unified All-in-One NER (Mixed 5-shot DeBERTa + Context Span Reranking)
# on BOTH Official Test (289) and Industrial Adapter (24)
source ~/nl4opt/nl4opt-ner/bin/activate
export PYTHONPATH="$HOME/nl4opt/NL4Opt/task1/baseline:$HOME/phase14test:$HOME/nl4opt/NL4Opt/scripts:$HOME/nl4opt/NL4Opt" HF_HUB_OFFLINE=1
cd ~/phase14test
python -u ~/phase14/run_unified_ner.py

# Step 2: Official Test (289) with Frozen UIUC + XML Grammar-Constrained Beam=4
export PYTHONPATH="$HOME/phase11/uiuc11/deps:$HOME/phase11/uiuc11"
mkdir -p ~/phase14test/results/B4_unified
cd ~/phase14test
~/nl4opt/nl4opt-gen/bin/python -u infer13.py A4 results/B4_unified F1_mixed
~/nl4opt/nl4opt-gen/bin/python -u uiuc_eval.py A4 results/B4_unified official
~/nl4opt/nl4opt-gen/bin/python -u uiuc_eval.py A4 results/B4_unified uiuc

# Step 3: Industrial (24, 10 Frozen Test) with Frozen UIUC + XML Grammar-Constrained Beam=4
mkdir -p ~/phase14uiuc/results/mixed_rerank
cd ~/phase14uiuc
~/nl4opt/nl4opt-gen/bin/python -u infer.py industrial results/mixed_rerank mixed_rerank
~/nl4opt/nl4opt-gen/bin/python -u ~/phase11/uiuc11/uiuc_eval.py industrial results/mixed_rerank uiuc

touch ~/phase14/unified_done
echo "=== B4_unified (Official Test 289) ==="
cat ~/phase14test/results/B4_unified/metrics.json
echo "=== mixed_rerank (Industrial 24) ==="
cat ~/phase14uiuc/results/mixed_rerank/metrics.json
