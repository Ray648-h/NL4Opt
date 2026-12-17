from features import *
import numpy as np, re, random, resource
from collections import Counter, defaultdict


def load(kind):
    data = torch.load(
        D / (kind + ".pt"), weights_only=True, map_location="cpu", mmap=True
    )
    verify_hash(data["hash"], SHA)
    return data["rows"]


def fingerprint(x):
    w = re.findall(r"[a-z]+|\d+", " ".join(x["words"]).lower())
    w = ["#" if z.isdigit() else z for z in w]
    return set(zip(w, w[1:], w[2:]))


def metadata(x, ids):
    ws = x["words"]
    cur = -1
    pos = []
    offset = []
    z = 0
    for w in ws:
        offset.append(z)
        z += len(w) + 1
    for b in x["first"]:
        cur += int(b)
        pos.append(cur)
    entity = {}
    for (l, r), tag in spans(x["gold"]).items():
        for i in range(l, r + 1):
            entity[i] = " ".join(ws[pos[l] : pos[r] + 1])
    for i in ids:
        j = pos[i]
        lab = tags[x["gold"][i]]
        yield dict(
            problem_id=x["pid"],
            sentence_id=x["pid"],
            source_split="train",
            token_index=j,
            subword=i,
            token_text=ws[j],
            start=offset[j],
            end=offset[j] + len(ws[j]),
            entity_text=entity.get(i, ""),
            entity_type=lab[2:] or "O",
            bio_label=lab,
        )


def build(train, queries, special):
    t = time.perf_counter()
    refs = [fingerprint(x) for x in queries]
    seen = set()
    excluded = []
    meta = []
    kept = []
    for x in train:
        f = fingerprint(x)
        if frozenset(f) in seen or any(len(f & r) >= 0.85 * len(f | r) for r in refs):
            excluded.append(x["pid"])
            continue
        seen.add(frozenset(f))
        ix = eligible("train", x["ids"], special)
        kept.append((x, ix))
        meta.extend(metadata(x, ix))
    for i, row in enumerate(meta):
        row["embedding_index"] = i
    y = torch.tensor([labels[r["bio_label"]] for r in meta])
    folder = D / "memory_bank"
    folder.mkdir(exist_ok=True)
    lines(folder / "metadata.jsonl", meta)
    write(folder / "label_mapping.json", labels)
    np.save(folder / "labels.npy", y.numpy())
    rng = random.Random(42)
    counts = Counter(y.tolist())
    # Retain O hard negatives and cap high-frequency word dominance.
    names = {r["token_text"].lower() for r in meta if r["bio_label"] != "O"}
    keep = []
    freq = Counter()
    ids = list(range(len(meta)))
    rng.shuffle(ids)
    for i in ids:
        key = meta[i]["token_text"].lower()
        j = int(y[i])
        if (
            counts[j] <= 3000
            or (freq[j] < 3000 and freq[j, key] < 60)
            or (j == 12 and key in names and freq[j, key] < 20)
        ):
            keep.append(i)
            freq[j] += 1
            freq[j, key] += 1
    keep = torch.tensor(sorted(keep))
    np.save(folder / "balanced_indices.npy", keep.numpy())

    def get(h):
        return F.normalize(torch.cat([x[h][ix] for x, ix in kept]))

    v = get("H1")
    np.save(folder / "embeddings.npy", v.numpy())
    info = dict(
        seed=42,
        sha=SHA,
        train_documents=len(train),
        excluded=excluded,
        shape=list(v.shape),
        M1={k: counts[i] for k, i in labels.items()},
        M2={k: freq[i] for k, i in labels.items()},
        M2_total=len(keep),
        seconds=time.perf_counter() - t,
        bytes=v.numel() * 4,
        cpu_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(info)
    write(folder / "memory_stats.json", info)
    write(
        folder / "manifest.json",
        dict(
            checkpoint=SHA,
            train=digest("task1/data/train/train.txt"),
            offsets="word offsets in space-joined CoNLL",
            files={
                f.name: digest(f) for f in folder.iterdir() if f.name != "manifest.json"
            },
        ),
    )
    return v, y, keep, meta, get


def neighbors(key, cache, bank, y, h, select=None):
    q = torch.cat([x[h][1:-1] for x in cache]).cuda()
    mat = bank.cuda()
    torch.cuda.synchronize()
    start = time.perf_counter()
    sim, i = search(q, mat)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    sim, i = sim.cpu(), i.cpu()
    if select is not None:
        i = select[i]
    labs = y[i]
    np.savez(
        D / (key + ".npz"),
        similarity=sim.numpy(),
        indices=i.numpy(),
        labels=labs.numpy(),
        checkpoint=SHA,
    )
    return (sim, i, labs), dict(
        index=key,
        queries=len(q),
        vectors=len(bank),
        seconds=duration,
        ms_per_query=duration * 1000 / len(q),
        gpu_peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        cpu_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
