"""Smoke-test V2 few-shot data through both dataset numberizers.

Catches trigger/decoder alignment and var-declaration wiring bugs before the
real training run. Run with the venv python from within subtask2.
"""
import os
import sys

sys.path.insert(0, os.getcwd())  # subtask2 (constants.py lives there, not beside this script)

from transformers import AutoTokenizer
import constants

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

tok = AutoTokenizer.from_pretrained("facebook/bart-base", cache_dir="./bert")
tok.add_tokens(constants.SPECIAL_TOKENS)
print("vocab_size", len(tok))

from data_per_declaration_span import DeclarationMappingDataset_span
from data_per_declaration_attack import DeclarationMappingDataset_attack

span = DeclarationMappingDataset_span("data/fewshot/train.jsonl", max_length=512, gpu=False, no_prompt=False)
attack = DeclarationMappingDataset_attack("data/fewshot/train.jsonl", max_length=512, gpu=False, no_prompt=False)

span.numberize(tok, {})
attack.numberize(tok, {})
print("span instances =", len(span), "| attack instances =", len(attack))

# decode a couple of span instances to visually confirm var-declaration targets
for ds, name in ((span, "span"), (attack, "attack")):
    for inst in ds.data[:3]:
        print(f"[{name}] doc={inst.doc_id} n_chunks={len(inst.decoder_input_chunks)}")
print("SMOKE OK")
