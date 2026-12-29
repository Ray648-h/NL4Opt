"""Phase 14: Frozen DeBERTa inference (original & adapter) + Mixed 5-shot DeBERTa adaptation.

Runs on EasyAI RTX 4090 from ~/phase14 inside nl4opt-ner environment.
Strictly zero access to frozen Test labels (only Train & Dev labels exist in data.jsonl).
"""
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from core import decode
from e2e.bio import bio_tags_to_spans
from model.crf_compat import ConditionalRandomField, allowed_transitions
from utils.metric import SpanF1
from utils.reader_utils import extract_spans, get_ner_reader

HOME = Path.home()
CACHE = HOME / "phase12/results"
REPO = HOME / "nl4opt/NL4Opt"
P13 = HOME / "phase13"
P14 = HOME / "phase14"
IN_DIR = P14 / "inputs"
OUT_DIR = P14 / "mixed5"
IN_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CFG = dict(
    seed=42,
    initial_checkpoint=str(P13 / "deberta/best_by_dev_loss.pt"),
    model_dir=str(P13 / "model"),
    batch=16,
    epochs=3,
    encoder_lr=2e-6,
    classifier_lr=1e-5,
    crf_lr=1e-5,
    weight_decay=0.01,
    warmup=0.1,
    clip=1.0,
    source_sampling_ratio=0.7,
    industrial_sampling_ratio=0.3,
    nl4opt_dev_floor=0.895,
)

TAGS = list(json.loads((CACHE / "memory_bank/label_mapping.json").read_text()))
TAG2ID = {t: i for i, t in enumerate(TAGS)}
NUM_NOISE_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?%?$")


class Ner(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.enc = AutoModel.from_pretrained(path, local_files_only=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.enc.config.hidden_size, 13))
        self.crf = ConditionalRandomField(13, constraints=allowed_transitions("BIO", dict(enumerate(TAGS))))

    def forward(self, b, pad_id):
        def pad(k, val=0):
            return pad_sequence([x[k] for x in b], batch_first=True, padding_value=val).cuda()

        ids = pad("ids", pad_id)
        pos = pad("first")
        mask = pos > 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.enc(input_ids=ids, attention_mask=ids.ne(pad_id)).last_hidden_state
            e = self.head(h[torch.arange(len(b), device="cuda")[:, None], pos]).float()
        return -self.crf(e, pad("gold", 12), mask) / len(b), e, mask


def make_encoder(tok):
    @lru_cache(None)
    def pieces(word):
        return tok.encode(word, add_special_tokens=False)

    def encode(words, y):
        ids, first = [], []
        for w in words:
            v = pieces(w)
            assert v and tok.pad_token_id not in v, f"bad token: {w!r}"
            first.append(len(ids) + 1)
            ids.extend(v)
        seq = tok.build_inputs_with_special_tokens(ids)
        assert seq[1:-1] == ids and seq[0] == tok.cls_token_id and seq[-1] == tok.sep_token_id
        assert len(seq) <= 512, f"sequence too long: {len(seq)}"
        return dict(ids=torch.tensor(seq), first=torch.tensor(first), gold=torch.tensor(y))

    return encode


def load_nl4opt(split, encode):
    path = REPO / "task1/data" / split / f"{split}.txt"
    return [encode(f[0], [TAG2ID[y] for y in f[-1]]) for f, _ in get_ner_reader(str(path))]


def batches(data, bs):
    for i in range(0, len(data), bs):
        yield data[i : i + bs]


@torch.inference_mode()
def evaluate(net, data, pad_id, bs=16):
    net.eval()
    total = 0.0
    preds = []
    metric = SpanF1()
    for b in batches(data, bs):
        loss, e, mask = net(b, pad_id)
        total += loss.item() * len(b)
        paths = decode(net.crf, e, mask).cpu()
        for r, x in zip(b, paths):
            n = len(r["first"])
            seq = [TAGS[i] for i in x[:n]]
            metric([extract_spans(seq)], [extract_spans([TAGS[i] for i in r["gold"]])])
            preds.append(seq)
    return total / len(data), metric.get_metric(), preds


def summarize_industrial(rows, mode, seqs):
    out_records = []
    det = Counter()
    noise_spans = 0
    total_spans = 0
    by_split = Counter()
    for r, seq in zip(rows, seqs):
        doc, toks, _ = r[mode]
        spans, _ = bio_tags_to_spans(doc, toks, seq)
        for s in spans:
            assert doc[s["start"] : s["end"]] == s["text"]
            total_spans += 1
            if s["label"] == "VAR" and NUM_NOISE_RE.match(s["text"].strip()):
                noise_spans += 1
        present = {s["label"] for s in spans}
        for lbl in ["VAR", "OBJ_DIR", "OBJ_NAME", "CONST_DIR", "PARAM", "LIMIT"]:
            if lbl in present:
                det[lbl] += 1
                by_split[f"{r['split']}_{lbl}"] += 1
        out_records.append(dict(problem_id=r["problem_id"], document=doc, spans=spans))
    return out_records, dict(
        docs=len(rows),
        total_spans=total_spans,
        numeric_var_noise_spans=noise_spans,
        detected_docs=dict(det),
        detected_by_split=dict(by_split),
    )


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            assert set(r) == {"problem_id", "document", "spans"}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    torch.set_num_threads(2)
    random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    torch.cuda.manual_seed_all(CFG["seed"])

    tok = AutoTokenizer.from_pretrained(CFG["model_dir"], use_fast=False, local_files_only=True)
    encode = make_encoder(tok)

    data_rows = [json.loads(line) for line in (P14 / "data.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(data_rows) == 24, f"expected 24 industrial rows, got {len(data_rows)}"

    nl4opt_train = load_nl4opt("train", encode)
    nl4opt_dev = load_nl4opt("dev", encode)
    assert (len(nl4opt_train), len(nl4opt_dev)) == (713, 99)

    ind_orig_enc = [encode([t["text"] for t in r["original"][1]], [TAG2ID[y] for y in r["original"][2]]) for r in data_rows]
    ind_adap_enc = [encode([t["text"] for t in r["adapter"][1]], [TAG2ID[y] for y in r["adapter"][2]]) for r in data_rows]

    train_idx = [i for i, r in enumerate(data_rows) if r["split"] == "train"]
    dev_idx = [i for i, r in enumerate(data_rows) if r["split"] == "dev"]
    assert (len(train_idx), len(dev_idx)) == (10, 4)

    ind_train_enc = [ind_adap_enc[i] for i in train_idx]
    ind_dev_enc = [ind_adap_enc[i] for i in dev_idx]

    # Load frozen Phase 13 DeBERTa main checkpoint
    net = Ner(CFG["model_dir"]).cuda()
    init_state = torch.load(CFG["initial_checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    net.load_state_dict(init_state, strict=True)
    print("Loaded Phase 13 DeBERTa checkpoint strictly.")

    # Step 1: Frozen DeBERTa on original & adapter (24 docs each)
    _, _, orig_seqs = evaluate(net, ind_orig_enc, tok.pad_token_id)
    orig_recs, orig_diag = summarize_industrial(data_rows, "original", orig_seqs)
    write_jsonl(IN_DIR / "original.jsonl", orig_recs)

    _, _, adap_seqs = evaluate(net, ind_adap_enc, tok.pad_token_id)
    adap_recs, adap_diag = summarize_industrial(data_rows, "adapter", adap_seqs)
    write_jsonl(IN_DIR / "adapter.jsonl", adap_recs)

    # Epoch 0 baseline diagnostics on Industrial Dev & NL4Opt Dev
    ind0_loss, ind0_m, _ = evaluate(net, ind_dev_enc, tok.pad_token_id)
    nl0_loss, nl0_m, _ = evaluate(net, nl4opt_dev, tok.pad_token_id)
    print(f"Epoch 0 (Frozen): ind_dev_F1={ind0_m['micro@F1']:.4f} nl4opt_dev_F1={nl0_m['micro@F1']:.4f}")
    print("Frozen original diag:", orig_diag)
    print("Frozen adapter  diag:", adap_diag)

    # Step 2: Mixed 5-shot DeBERTa fine-tuning (70% NL4Opt / 30% Industrial)
    n_ind_per_epoch = round(len(nl4opt_train) * CFG["industrial_sampling_ratio"] / CFG["source_sampling_ratio"])
    total_per_epoch = len(nl4opt_train) + n_ind_per_epoch
    total_steps = math.ceil(total_per_epoch / CFG["batch"]) * CFG["epochs"]

    opt = torch.optim.AdamW(
        [
            dict(params=net.enc.parameters(), lr=CFG["encoder_lr"]),
            dict(params=net.head.parameters(), lr=CFG["classifier_lr"]),
            dict(params=net.crf.parameters(), lr=CFG["crf_lr"]),
        ],
        weight_decay=CFG["weight_decay"],
        fused=True,
    )
    sched = get_linear_schedule_with_warmup(opt, round(total_steps * CFG["warmup"]), total_steps)

    history = [
        dict(
            epoch=0,
            train_loss=0.0,
            ind_dev_loss=ind0_loss,
            ind_dev_f1=ind0_m["micro@F1"],
            ind_dev_var=ind0_m["F1@VAR"],
            ind_dev_obj_name=ind0_m["F1@OBJ_NAME"],
            ind_dev_const_dir=ind0_m["F1@CONST_DIR"],
            nl4opt_dev_loss=nl0_loss,
            nl4opt_dev_f1=nl0_m["micro@F1"],
            steps=0,
            seconds=0.0,
        )
    ]

    best_score = (-1.0, -1.0)
    best_epoch = 0
    # Save epoch 0 as fallback
    torch.save(net.state_dict(), OUT_DIR / "best.pt")

    t0_all = time.monotonic()
    cum_steps = 0
    for ep in range(1, CFG["epochs"] + 1):
        t_ep = time.monotonic()
        # Balanced cycling of the 10 industrial Train versions to reach 30% mix
        ind_pool = []
        while len(ind_pool) < n_ind_per_epoch:
            chunk = list(ind_train_enc)
            random.shuffle(chunk)
            ind_pool.extend(chunk)
        mix = list(nl4opt_train) + ind_pool[:n_ind_per_epoch]
        random.shuffle(mix)

        net.train()
        losses = []
        for b in batches(mix, CFG["batch"]):
            opt.zero_grad(set_to_none=True)
            loss, _, _ = net(b, tok.pad_token_id)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), CFG["clip"], error_if_nonfinite=True)
            opt.step()
            sched.step()
            losses.append(loss.detach())
            cum_steps += 1

        ind_loss, ind_m, _ = evaluate(net, ind_dev_enc, tok.pad_token_id)
        nl_loss, nl_m, _ = evaluate(net, nl4opt_dev, tok.pad_token_id)
        dt = time.monotonic() - t_ep

        row = dict(
            epoch=ep,
            train_loss=torch.stack(losses).mean().item(),
            ind_dev_loss=ind_loss,
            ind_dev_f1=ind_m["micro@F1"],
            ind_dev_var=ind_m["F1@VAR"],
            ind_dev_obj_name=ind_m["F1@OBJ_NAME"],
            ind_dev_const_dir=ind_m["F1@CONST_DIR"],
            nl4opt_dev_loss=nl_loss,
            nl4opt_dev_f1=nl_m["micro@F1"],
            steps=cum_steps,
            seconds=dt,
        )
        history.append(row)
        print(
            f"Epoch {ep}: train_loss={row['train_loss']:.4f} "
            f"ind_dev_F1={row['ind_dev_f1']:.4f} nl4opt_dev_F1={row['nl4opt_dev_f1']:.4f} ({dt:.1f}s)"
        )

        # Selection: maximize industrial Dev F1 subject to NL4Opt Dev floor
        ok = row["nl4opt_dev_f1"] >= CFG["nl4opt_dev_floor"]
        cand = (1.0 if ok else 0.0, row["ind_dev_f1"], row["nl4opt_dev_f1"])
        cur_best = (1.0 if best_score[1] >= CFG["nl4opt_dev_floor"] else 0.0, best_score[0], best_score[1])
        if best_epoch == 0 or cand > cur_best:
            best_score = (row["ind_dev_f1"], row["nl4opt_dev_f1"])
            best_epoch = ep
            tmp = OUT_DIR / "best.pt.tmp"
            torch.save(net.state_dict(), tmp)
            tmp.replace(OUT_DIR / "best.pt")

    total_time = time.monotonic() - t0_all

    # Reload selected best checkpoint and predict all 24 verbalized industrial docs
    net.load_state_dict(torch.load(OUT_DIR / "best.pt", map_location="cpu", weights_only=True, mmap=True), strict=True)
    _, _, mixed_seqs = evaluate(net, ind_adap_enc, tok.pad_token_id)
    mixed_recs, mixed_diag = summarize_industrial(data_rows, "adapter", mixed_seqs)
    write_jsonl(IN_DIR / "mixed.jsonl", mixed_recs)
    print("Mixed 5-shot diag:", mixed_diag)

    with (OUT_DIR / "training_log.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    meta = dict(
        config=CFG,
        best_epoch=best_epoch,
        total_steps=cum_steps,
        total_seconds=total_time,
        train_independent_problems=5,
        train_versions=10,
        dev_independent_problems=2,
        dev_versions=4,
        diagnostics=dict(original=orig_diag, adapter=adap_diag, mixed=mixed_diag),
    )
    (OUT_DIR / "ner_diagnostics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Write SHA256SUMS
    sums = []
    for p in [
        OUT_DIR / "best.pt",
        OUT_DIR / "training_log.csv",
        OUT_DIR / "ner_diagnostics.json",
        IN_DIR / "original.jsonl",
        IN_DIR / "adapter.jsonl",
        IN_DIR / "mixed.jsonl",
    ]:
        sums.append(f"{sha256(p)}  {p.relative_to(P14)}")
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (OUT_DIR / "done").touch()
    print(f"ALL DONE in {total_time:.1f}s! Best epoch={best_epoch}")


if __name__ == "__main__":
    main()
