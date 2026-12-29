from pathlib import Path, PosixPath
import time, sys, os, hashlib, json, torch
from types import SimpleNamespace
from utils.utils import get_reader, get_tagset
from utils.reader_utils import get_ner_reader, extract_spans
from utils.metric import SpanF1
from model.ner_model import NERBaseAnnotator
from phase10_predict_entities import _write_label_free_conll, _restore_whitespace_tags
from core import *
from e2e.bio import bio_tags_to_spans

HOME = Path.home()
D = HOME / "phase12/results"
D.mkdir(exist_ok=True, parents=True)
CK = Path("experiments/phase10/ner_cloud/best.pt")
SHA = "6776abe51bc6dd75e7ac46e6dcf537cfdbd280d8f0bbf32ad81aead80f3e4939"
labels = get_tagset("conll")
tags = list(labels)
assert list(labels.values()) == list(range(13)) and tags[-1] == "O"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    (D / p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False))


def lines(p, rows):
    with (D / p).open("w") as f:
        for x in rows:
            print(json.dumps(x, ensure_ascii=False), file=f)


def read(p):
    return list(map(json.loads, Path(p).read_text().splitlines()))


def paths(kind):
    return (
        Path("experiments/phase10/ner_cloud/dev.jsonl")
        if kind == "gen"
        else HOME / "phase11/experiments/phase11/runs/NER/1797500004/predictions.jsonl"
    )


def spans(path):
    return {k: v for k, v in extract_spans([tags[i] for i in path]).items() if v != "O"}


def exports(cache, ys):
    results = []
    for x, y in zip(cache, ys):
        words = [tags[i] for i, b in zip(y, x["first"]) if b]
        z = _restore_whitespace_tags(x["tokens"], words)
        ents, fix = bio_tags_to_spans(x["document"], x["tokens"], z)
        results.append(
            dict(
                problem_id=x["pid"],
                document=x["document"],
                spans=ents,
                bio=z,
                repairs=fix,
            )
        )
    return results


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    verify_hash(digest(CK), SHA)
    with torch.serialization.safe_globals([PosixPath]):
        w = torch.load(CK, weights_only=True, map_location="cpu", mmap=True)
    model = NERBaseAnnotator(**w["hyper_parameters"], stage="predict", tag_to_id=labels)
    print(model.load_state_dict(w["state_dict"], strict=True))
    model.requires_grad_(False).cuda().eval()
    crf = model.crf_layer
    torch.save(dict(hash=SHA, state=crf.state_dict()), D / "crf.pt")
    for kind in ("dev", "gen", "industrial", "train"):
        dest = D / (kind + ".pt")
        if dest.exists() and (D / (kind + ".json")).exists():
            continue
        t = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        named = kind in ("gen", "industrial")
        if named:
            old = read(paths(kind))
            file = D / (kind + ".conll")
            _write_label_free_conll(
                [(x["problem_id"], dict(tokens=x["tokens"])) for x in old], str(file)
            )
        else:
            file = Path("task1/data") / kind / (kind + ".txt")
        ds = get_reader(
            str(file),
            target_vocab=labels,
            encoder_model=model.encoder_model,
            max_length=512 if named else -1,
        )
        fields = list(get_ner_reader(str(file)))
        assert (
            len(fields)
            == len(ds)
            == dict(dev=99, train=713, gen=99, industrial=24)[kind]
        )
        cache = []
        size = 4 if kind == "industrial" else 16
        metric = SpanF1()
        for a in range(0, len(ds), size):
            batch = model.collate_batch(
                [ds[j] for j in range(a, min(a + size, len(ds)))]
            )
            batch = tuple(z.cuda() if torch.is_tensor(z) else z for z in batch)
            ids, y, mask, first, gold = batch
            h = model.encoder(
                input_ids=ids, attention_mask=mask, output_hidden_states=True
            )
            e = model.feedforward(F.leaky_relu(h.last_hidden_state)).log_softmax(-1)
            h2 = torch.stack(h.hidden_states[-4:]).mean(0)
            pred = decode(crf, e, mask)
            if kind != "train" or a == 0:
                native = model.perform_forward_step(batch, mode="predict")["token_tags"]
                assert [
                    [tags[v] for v in r[m].tolist()] for r, m in zip(pred, mask)
                ] == native
                if a == 0:
                    assert torch.equal(decode(crf, fuse(e, None, None, 0), mask), pred)
                    print(kind, "smoke native match", e.shape)
            for j, m in enumerate(mask):
                idx = a + j
                words = fields[idx][0][0]
                pid = (
                    old[idx]["problem_id"]
                    if named
                    else (fields[idx][1] or f"{kind}-{idx:04d}")
                )
                n = int(m.sum())
                assert int(first[j].sum()) == len(words), (pid, n, len(words))
                out = pred[j, :n].tolist()
                if kind == "dev":
                    metric([spans(out)], [gold[j]])
                row = dict(
                    pid=pid,
                    words=words,
                    first=first[j, :n].tolist(),
                    ids=ids[j, :n].tolist(),
                    gold=y[j, :n].tolist(),
                    base=out,
                    e=e[j, :n].cpu(),
                    H1=h.last_hidden_state[j, :n].cpu(),
                    H2=h2[j, :n].cpu(),
                )
                if named:
                    row.update(tokens=old[idx]["tokens"], document=old[idx]["document"])
                cache.append(row)
            if a % 128 == 0:
                print(kind, a)
        info = dict(
            dataset=kind,
            sha=SHA,
            data=digest(file),
            tokenizer=model.encoder_model,
            special=ds.tokenizer.all_special_ids,
            dimension=cache[0]["H1"].shape[-1],
            seconds=time.perf_counter() - t,
            problems=len(cache),
            max_subwords=max(len(x["ids"]) for x in cache),
            truncated=0,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        )
        if kind == "dev":
            info["metrics"] = metric.get_metric()
            lines(
                "N0.jsonl",
                [
                    dict(
                        pid=x["pid"],
                        bio=[tags[i] for i in x["base"]],
                        spans=[[a, b, v] for (a, b), v in spans(x["base"]).items()],
                        emissions=x["e"].tolist(),
                    )
                    for x in cache
                ],
            )
        if named:
            results = exports(cache, [x["base"] for x in cache])
            info["bio_matches"] = sum(
                r["bio"] == s["bio_tags"] for r, s in zip(results, old)
            )
            info["span_matches"] = sum(
                r["spans"] == s["entities"] for r, s in zip(results, old)
            )
            lines(kind + "_N0.jsonl", results)
            assert info["bio_matches"] == len(results), info
        torch.save(dict(hash=SHA, rows=cache), dest)
        write(kind + ".json", info)
        print(info)


if __name__ == "__main__":
    main()
