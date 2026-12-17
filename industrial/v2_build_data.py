"""Build V2 few-shot data (Step 3) and configs (Step 4 prep) in WSL subtask2.

Run from within the subtask2 directory. Copies the 2 industrial samples into
data/fewshot/{train,dev,test}.jsonl (transductive few-shot: all three contain both
complete instances, 11 declarations total) and writes the two V2 config files.
"""
import json
import os
import shutil

HERE = os.getcwd()
SAMPLES = "/mnt/c/Users/Ray/nl4opt_push_staging/industrial/results/samples.jsonl"

# --- Step 3: few-shot data -------------------------------------------------
fewshot_dir = os.path.join(HERE, "data", "fewshot")
os.makedirs(fewshot_dir, exist_ok=True)
for split in ("train", "dev", "test"):
    shutil.copyfile(SAMPLES, os.path.join(fewshot_dir, f"{split}.jsonl"))

# verify gold var declarations carry correct var types
with open(SAMPLES, encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]
total_decls = 0
for line in samples:
    for doc_id, content in line.items():
        n = 1 + len(content["const_declarations"]) + len(content.get("var_declarations", []))
        total_decls += n
        vds = content.get("var_declarations", [])
        bad = [vd for vd in vds if content["var_types"].get(vd["var"]) != vd["var_type"].strip("[]").lower()]
        assert not bad, (doc_id, bad)
        print(f"{doc_id}: {n} declarations, {len(vds)} var decls OK (var_types={set(content['var_types'].values())})")
print(f"TOTAL declarations = {total_decls}")
print("few-shot data ->", fewshot_dir)

# --- Step 4 prep: V2 configs ----------------------------------------------
span_base = json.load(open(os.path.join(HERE, "configs", "span-in.json"), encoding="utf-8"))
attack_base = json.load(open(os.path.join(HERE, "configs", "prompt-in-attack_fix_const_2.json"), encoding="utf-8"))

span_v2 = dict(span_base)
span_v2.update({
    "train_file": "data/fewshot/train.jsonl",
    "dev_file": "data/fewshot/dev.jsonl",
    "test_file": "data/fewshot/test.jsonl",
    "log_path": "./log/v2_span_fewshot",
    "output_path": "./output/v2_span_fewshot",
})
attack_v2 = dict(attack_base)
attack_v2.update({
    "train_file": "data/fewshot/train.jsonl",
    "dev_file": "data/fewshot/dev.jsonl",
    "test_file": "data/fewshot/test.jsonl",
    "log_path": "./log/v2_attack_fewshot",
    "output_path": "./output/v2_attack_fewshot",
})

with open(os.path.join(HERE, "configs", "span-in-v2.json"), "w", encoding="utf-8") as f:
    json.dump(span_v2, f, indent=4)
with open(os.path.join(HERE, "configs", "prompt-in-attack-v2.json"), "w", encoding="utf-8") as f:
    json.dump(attack_v2, f, indent=4)

print("Wrote configs/span-in-v2.json and configs/prompt-in-attack-v2.json")
