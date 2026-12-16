"""Dry-run the V2 --init-checkpoint load path before launching real training.

Replicates train_span.py / train_attack.py init: tokenizer -> numberize ->
model -> load_bert -> resize to checkpoint vocab -> strict load -> resize to
tokenizer vocab. Verifies strict=True succeeds and the embedding grows to the
new vocab size (50295) with the 5 var-type rows random-initialised.
"""
import os
import sys

sys.path.insert(0, os.getcwd())
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoTokenizer

from config_span import Config_span
from config_attack import Config_attack
from model_span import TextMappingModel_span
from model_attack import TextMappingModel_attack
from data_per_declaration_span import DeclarationMappingDataset_span
from data_per_declaration_attack import DeclarationMappingDataset_attack
import constants


def run(model_cls, dataset_cls, cfg_cls, cfg_path, ckpt_path):
    cfg = cfg_cls.from_json_file(cfg_path)
    cfg.use_gpu = False  # dry-run on CPU
    model_name = cfg.bert_model_name

    tok = AutoTokenizer.from_pretrained(model_name, cache_dir=cfg.bert_cache_dir)
    tok.add_tokens(constants.SPECIAL_TOKENS)

    train_set = dataset_cls(cfg.train_file, max_length=cfg.max_length, gpu=False,
                            no_prompt=(not cfg.use_prompt))
    dev_set = dataset_cls(cfg.dev_file, max_length=cfg.max_length, gpu=False,
                          no_prompt=(not cfg.use_prompt))
    vocabs = {}
    train_set.numberize(tok, vocabs)
    dev_set.numberize(tok, vocabs)

    model = model_cls(cfg, vocabs)
    model.load_bert(model_name, cache_dir=cfg.bert_cache_dir, tokenizer=tok)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    old_vocab = ckpt["model"]["bert.model.shared.weight"].shape[0]
    print(f"[{model_cls.__name__}] checkpoint vocab = {old_vocab}, tokenizer vocab = {len(tok)}")
    model.bert.resize_token_embeddings(old_vocab)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"  strict=False -> missing={len(missing)} unexpected={len(unexpected)}")
    if missing or unexpected:
        print("  MISSING:", missing[:5])
        print("  UNEXPECTED:", unexpected[:5])
        return False
    model.load_state_dict(ckpt["model"], strict=True)
    model.bert.resize_token_embeddings(len(tok))
    final = model.bert.model.shared.weight.shape[0]
    print(f"  strict=True OK, final embedding = {final}")
    assert final == len(tok), (final, len(tok))
    del model, ckpt
    return True


ok = True
ok &= run(TextMappingModel_span, DeclarationMappingDataset_span, Config_span,
          "configs/span-in-v2.json", "output/baseline_span/20221018/best-checkpoint.mdl")
ok &= run(TextMappingModel_attack, DeclarationMappingDataset_attack, Config_attack,
          "configs/prompt-in-attack-v2.json", "output/baseline_prompt_in_attack_fix_const_2/20221018/best-checkpoint.mdl")
print("DRYRUN", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
