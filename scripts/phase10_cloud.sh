#!/usr/bin/env bash
# Run from the cloud NL4Opt checkout after training completes.
set -euo pipefail
repo=$PWD
base=$(dirname "$repo")
ner=$base/nl4opt-ner/bin/python
gen=$base/nl4opt-gen/bin/python
out=$repo/experiments/phase10/ner_cloud
data=$base/LLM4OR/third_party/nl4opt-competition/generation_data/dev.jsonl
export HF_HUB_OFFLINE=1
"$ner" -m pip freeze > "$out/ner.freeze"
"$gen" -m pip freeze > "$out/gen.freeze"
"$ner" scripts/phase10_predict_entities.py --checkpoint "$(cat "$out/best.txt")" \
  --generation-data "$data" --output "$out/dev.jsonl"
"$ner" scripts/phase10_convert_bio.py --predictions "$out/dev.jsonl" \
  --entities-output "$out/entities.jsonl" --task2-output "$out/records.jsonl" \
  --diagnostics-output "$out/adapter.jsonl"
cd "$base/LLM4OR"
"$gen" "$repo/scripts/phase10_pipeline.py" "$out/dev.jsonl" "$out/smoke" --smoke
"$gen" "$repo/scripts/phase10_pipeline.py" "$out/dev.jsonl" "$out/e1"
"$gen" "$repo/scripts/phase10_score.py" "$out/e1/predictions.jsonl" "$data" "$out/e1/score.json"
