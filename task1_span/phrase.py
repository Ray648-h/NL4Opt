from pathlib import Path
import csv, json, sys, hashlib, time, math
from collections import Counter, defaultdict
import numpy as np, torch
from topk_viterbi import params, paths, score, test_paths

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "phase10/NL4Opt"))
from e2e.bio import bio_tags_to_spans

old = root / "experiments/phase12"
D = root / "experiments/phase13"
M = D / "phrase_retrieval"
T = D / "topk"
for d in [M, T, D / "inputs"]:
    d.mkdir(exist_ok=True, parents=True)
sha = json.loads((old / "memory_bank/manifest.json").read_text())["checkpoint"]
tags = list(json.loads((old / "memory_bank/label_mapping.json").read_text()))
labs = [t[2:] for t in tags[:12:2]] + ["O"]
torch.set_num_threads(4)


def load(k):
    z = torch.load(old / (k + ".pt"), weights_only=True, map_location="cpu", mmap=True)
    assert z["hash"] == sha
    return z["rows"] if k != "crf" else params(z["state"])


def dump(p, rows):
    with p.open("w") as f:
        for r in rows:
            print(json.dumps(r), file=f)


def table(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def spans(y):
    out = set()
    i = 0
    while i < len(y):
        j = i + 1
        v = y[i] // 2
        if v != 6:
            while j < len(y) and y[j] == 2 * v + 1:
                j += 1
            out.add((i, j, v))
        i = j
    return out


def project(x, y):
    return tuple(a for a, b in zip(y, x["first"]) if b)


def phrase(x, i, j):
    return " ".join(x["words"][i:j]).lower()


def pool(x, ij):
    starts = np.flatnonzero(x["first"]).tolist() + [len(x["ids"]) - 1]
    h = x["H1"].float()
    means = torch.stack([h[i:j].mean(0) for i, j in zip(starts, starts[1:])])
    i, j = torch.tensor(ij).T
    pre = torch.cat([torch.zeros(1, h.size(1)), means.cumsum(0)])

    def avg(a, b):
        return (pre[b] - pre[a]) / (b - a).clamp_min(1)[:, None]

    return torch.stack(
        [
            avg(i, j),
            means[i],
            means[j - 1],
            avg((i - 3).clamp_min(0), i),
            avg(j, (j + 3).clamp_max(len(means))),
        ],
        1,
    )


def build():
    train = load("train")
    records = []
    features = []
    counts = Counter()
    vocab = set()
    for x in train:
        for i, j, l in spans(project(x, x["gold"])):
            counts[l] += 1
            vocab.add(phrase(x, i, j))
    print(counts)
    stats = defaultdict(Counter)
    maxlen = max(len(s.split()) for s in vocab)
    for x in train:
        w = x["words"]
        y = project(x, x["gold"])
        pos = {(i, j): l for i, j, l in spans(y)}
        starts = np.cumsum([0] + [len(z) + 1 for z in w])
        ix = []
        for i in range(len(w)):
            for j in range(i + 1, min(len(w), i + maxlen) + 1):
                s = phrase(x, i, j)
                if s not in vocab and not (j == i + 1 and i % 10 == 0 and y[i] == 12):
                    continue
                l = pos.get((i, j), 6)
                stats[s][l] += 1
                if l == 6 and any(t != 12 for t in y[i:j]):
                    continue
                ix.append((i, j))
                records.append(
                    dict(
                        problem_id=x["pid"],
                        sentence_id=x["pid"],
                        entity_type=labs[l],
                        surface_text=" ".join(w[i:j]),
                        normalized_text=s,
                        char_start=int(starts[i]),
                        char_end=int(starts[j] - 1),
                        word_start=i,
                        word_end=j,
                        source_context=" ".join(w),
                        neighboring_words=[w[max(i - 3, 0) : i], w[j : j + 3]],
                    )
                )
        features.append(pool(x, ix))
    for n, r in enumerate(records):
        r.update(
            embedding=n, occurrence_count=sum(stats[r["normalized_text"]].values())
        )
    h = torch.cat(features)
    print(h.shape)
    dump(M / "span_metadata.jsonl", records)
    for n, t in [
        ("span", h[:, 0]),
        ("context", h[:, 3:].flatten(1)),
        ("boundary", h[:, 1:3].flatten(1)),
    ]:
        np.save(M / (n + "_memory.npy"), t.numpy())
    data = []
    for s, c in stats.items():
        n = sum(c.values())
        data.append(
            dict(
                surface=s,
                total=n,
                entity=n - c[6],
                negative=c[6],
                entropy=-sum(v / n * math.log(v / n) for v in c.values()),
                multi=" " in s,
                counts=[c[i] for i in range(7)],
            )
        )
    dump(M / "prior.jsonl", data)
    (M / "memory_manifest.json").write_text(
        json.dumps(
            dict(
                sha=sha,
                train=713,
                shape=list(h.shape),
                counts=counts,
                source="train.pt",
                window=3,
            )
        )
    )


if __name__ == "__main__":
    build()
