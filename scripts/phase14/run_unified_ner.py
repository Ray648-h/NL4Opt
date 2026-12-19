"""Phase 14 Unified All-in-One NER:
Uses ONE single checkpoint (~/phase14/mixed5/best.pt) + Span Reranking (context phrase vectors)
on BOTH benchmarks:
  1. Official NL4Opt Generation Test (289 problems) -> ~/phase14test/inputs/F1_mixed.jsonl
  2. Industrial Verbalized Dataset (24 docs, 10 frozen Test) -> ~/phase14/inputs/mixed_rerank.jsonl
"""
from collections import defaultdict
from pathlib import Path, PosixPath
import json, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HOME = Path.home()
T14 = HOME / "phase14test"
P14 = HOME / "phase14"
P13 = HOME / "phase13"
REPO = HOME / "nl4opt/NL4Opt"

sys.path[:0] = [
    str(REPO / "task1/baseline"),
    str(T14),
    str(REPO / "scripts"),
    str(REPO),
]

from rerank import votes, select, spans, export, pool, phrase, labs, tags, M
from topk_viterbi import params, paths
from ensemble13 import marginals
import train13 as t
from utils.utils import get_reader, get_tagset
from utils.reader_utils import get_ner_reader
from model.ner_model import NERBaseAnnotator
from phase10_predict_entities import _write_label_free_conll

torch.set_num_threads(2)


def load_mixed_deberta():
    ck = P14 / "mixed5/best.pt"
    assert ck.is_file(), f"Missing {ck}"
    t.tok = t.AutoTokenizer.from_pretrained(str(P13 / "model"), use_fast=False, local_files_only=True)
    t.net = t.Ner(str(P13 / "model"))
    t.net.load_state_dict(torch.load(ck, mmap=True, weights_only=True, map_location="cpu"), strict=True)
    t.net.cuda().eval()
    crf = tuple(a.cpu() for a in params(t.net.crf.state_dict()))
    return crf


def run_official_test_289(crf, legal):
    t0 = time.time()
    X = torch.load(T14 / "gen.pt", weights_only=True, map_location="cpu", mmap=True)["rows"]
    assert len(X) == 289
    _, _, out = t.predict([t.encode(x["words"], [12] * len(x["words"])) for x in X])
    ev, _, _ = votes()
    pred = []
    for x, (seq, prob) in zip(X, out):
        e = marginals(prob.clamp_min(1e-30).log(), crf).clamp_min(1e-12).log()
        y, s = paths(e, 50, legal)
        cand = {}
        for w, v in zip(y.tolist(), s.tolist()):
            cand.setdefault(frozenset(spans(w)), (v, w, w, False))
        a = select(x, cand, ev[x["pid"]], "context")
        pred.append(dict(problem_id=x["pid"], document=x["document"], spans=export(x, cand[a][2])))
    out_path = T14 / "inputs/F1_mixed.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in pred:
            print(json.dumps(r, ensure_ascii=False), file=f)
    # Compare with standard F1.jsonl if present
    f1_path = T14 / "inputs/F1.jsonl"
    changed = -1
    if f1_path.is_file():
        old_f1 = [json.loads(l) for l in f1_path.read_text().splitlines() if l.strip()]
        changed = sum(a["spans"] != b["spans"] for a, b in zip(pred, old_f1))
    print(f"[Official 289] Wrote {out_path} ({len(pred)} docs, changed_vs_F1={changed}) in {time.time()-t0:.1f}s")


@torch.inference_mode()
def extract_xlmr_industrial(rows):
    import os
    old_cwd = os.getcwd()
    os.chdir(REPO)
    labels = get_tagset("conll")
    ck = REPO / "experiments/phase10/ner_cloud/best.pt"
    with torch.serialization.safe_globals([PosixPath]):
        w = torch.load(ck, weights_only=True, map_location="cpu", mmap=True)
    try:
        model = NERBaseAnnotator(**w["hyper_parameters"], stage="predict", tag_to_id=labels)
    except Exception:
        from transformers import AutoConfig, AutoModel
        hp = dict(w["hyper_parameters"])
        cfg = AutoConfig.from_pretrained(hp["encoder_model"], local_files_only=True)
        model = NERBaseAnnotator.__new__(NERBaseAnnotator)
        torch.nn.Module.__init__(model)
        model.encoder_model = hp["encoder_model"]
        model.encoder = AutoModel.from_config(cfg)
        model.feedforward = torch.nn.Linear(cfg.hidden_size, len(labels))
    model.load_state_dict(w["state_dict"], strict=False)
    model.requires_grad_(False).cuda().eval()

    tmp_conll = P14 / "adapter_unified.conll"
    _write_label_free_conll([(r["problem_id"], dict(tokens=r["adapter"][1])) for r in rows], str(tmp_conll))
    ds = get_reader(str(tmp_conll), target_vocab=labels, encoder_model=model.encoder_model, max_length=512)
    fields = list(get_ner_reader(str(tmp_conll)))
    assert len(ds) == len(fields) == len(rows) == 24

    cache = []
    for a in range(0, len(ds), 4):
        batch = model.collate_batch([ds[j] for j in range(a, min(a + 4, len(ds)))])
        batch = tuple(z.cuda() if torch.is_tensor(z) else z for z in batch)
        ids, y, mask, first, gold = batch
        h = model.encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        e = model.feedforward(F.leaky_relu(h.last_hidden_state)).log_softmax(-1)
        for j, m in enumerate(mask):
            idx = a + j
            r = rows[idx]
            n = int(m.sum())
            words = fields[idx][0][0]
            assert int(first[j].sum()) == len(words), (r["problem_id"], int(first[j].sum()), len(words))
            cache.append(dict(
                pid=r["problem_id"],
                words=words,
                first=first[j, :n].bool().tolist(),
                ids=ids[j, :n].tolist(),
                e=e[j, :n].cpu(),
                H1=h.last_hidden_state[j, :n].cpu(),
                tokens=r["adapter"][1],
                document=r["adapter"][0],
            ))
    del model
    torch.cuda.empty_cache()
    return cache


def run_industrial_24(crf, legal):
    t0 = time.time()
    rows = [json.loads(l) for l in (P14 / "data.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 24
    X = extract_xlmr_industrial(rows)

    # 1. Mixed 5-shot DeBERTa Top-50 candidate paths
    _, _, out = t.predict([t.encode(x["words"], [12] * len(x["words"])) for x in X])

    # 2. Load NL4Opt training phrase context memory bank & labels
    meta = [json.loads(l) for l in (M / "span_metadata.jsonl").read_text().splitlines() if l.strip()]
    lab = torch.tensor([labs.index(m["entity_type"]) for m in meta])
    bank_ctx = torch.from_numpy(np.load(M / "context_memory.npy")).float()
    bank_norm = F.normalize(bank_ctx, dim=1).T  # (2048, N_bank)

    pred = []
    changed_vs_top1 = 0
    for x, (seq, prob) in zip(X, out):
        e = marginals(prob.clamp_min(1e-30).log(), crf).clamp_min(1e-12).log()
        y, s = paths(e, 50, legal)
        cand = {}
        for w, v in zip(y.tolist(), s.tolist()):
            cand.setdefault(frozenset(spans(w)), (v, w, w, False))

        # Collect all unique spans appearing in Top-50 candidates
        all_ij = sorted({(i, j) for a in cand for (i, j, _) in a})
        ev_doc = {}
        if all_ij:
            q_all = pool(x, all_ij)  # (Q, 5, 1024)
            q_ctx = F.normalize(q_all[:, 3:].flatten(1), dim=1)  # (Q, 2048)
            scores, idx = (q_ctx @ bank_norm).topk(10, dim=1)
            w_vote = (scores / 0.07).softmax(1)
            probs = torch.zeros(len(all_ij), 7).scatter_add_(1, lab[idx], w_vote)
            for u, (i, j) in enumerate(all_ij):
                z_ctx = np.log((probs[u, :6].numpy() + 0.08) / (probs[u, 6].item() + 0.08)).clip(-2, 2)
                ev_doc[(i, j)] = dict(context=z_ctx)

        base_a = next(iter(cand))
        best_a = select(x, cand, ev_doc, "context")
        if best_a != base_a:
            changed_vs_top1 += 1
        pred.append(dict(problem_id=x["pid"], document=x["document"], spans=export(x, cand[best_a][2])))

    out_p14 = P14 / "inputs/mixed_rerank.jsonl"
    out_uiuc = HOME / "phase14uiuc/inputs/mixed_rerank.jsonl"
    out_uiuc.parent.mkdir(parents=True, exist_ok=True)
    for p in (out_p14, out_uiuc):
        with p.open("w", encoding="utf-8") as f:
            for r in pred:
                print(json.dumps(r, ensure_ascii=False), file=f)
    print(f"[Industrial 24] Wrote {out_p14} ({len(pred)} docs, changed_vs_mixed_top1={changed_vs_top1}) in {time.time()-t0:.1f}s")


def main():
    crf = load_mixed_deberta()
    legal = tuple(
        torch.where(a.isfinite(), 0.0, a)
        for a in params(torch.load(HOME / "phase12/results/crf.pt", weights_only=True, map_location="cpu")["state"])
    )
    run_official_test_289(crf, legal)
    run_industrial_24(crf, legal)


if __name__ == "__main__":
    main()
