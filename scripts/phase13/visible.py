"""Post-generation diagnostics only. No writes to model inputs."""

from pathlib import Path
import json, csv, hashlib, torch, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2]
D = R / "experiments/phase13"
T = D / "reports"
T.mkdir(exist_ok=True)
labels = "VAR CONST_DIR OBJ_NAME OBJ_DIR LIMIT PARAM".split()
raw = {
    x["pid"]: x
    for x in torch.load(
        R / "experiments/phase12/gen.pt",
        weights_only=True,
        mmap=True,
        map_location="cpu",
    )["rows"]
}


def load(f):
    data = {}
    for x in map(json.loads, f.read_text().splitlines()):
        p = x["problem_id"]
        assert p not in data and x["document"] == raw[p]["document"]
        tokens = raw[p]["tokens"]
        chars = set()
        words = set()
        bio = set()
        for a in x["spans"]:
            l = a["label"]
            s = a["start"]
            e = a["end"]
            i = a["token_start"]
            j = a["token_end"]
            assert (
                l in labels
                and 0 <= i <= j < len(tokens)
                and tokens[i]["start"] == s
                and tokens[j]["end"] == e
            )
            chars.add((s, e, l))
            words.add((i, j, l))
            bio.update(
                (k, ("B-" if k == i else "I-") + l)
                for k in range(i, j + 1)
                if tokens[k]["text"].strip()
            )
        assert len(chars) == len(words) == len(x["spans"])
        data[p] = (chars, words, bio)
    assert data.keys() == raw.keys() and len(data) == 99
    return data


def counts(p, g):
    return [len(p & g), len(p - g), len(g - p)]


def f(a):
    tp, fp, fn = np.moveaxis(a, -1, 0)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def pr(a):
    tp, fp, fn = a
    return dict(
        tp=tp, fp=fp, fn=fn, P=tp / max(tp + fp, 1), R=tp / max(tp + fn, 1), F1=f(a)
    )


def errors(pred, gold):
    p = pred - gold
    g = gold - pred
    outcome = dict(type_errors=0, boundary_errors=0, mixed=0)
    pairs = []
    for a, b, c in p:
        for d, e, l in g:
            overlap = min(b, e) - max(a, d)
            if overlap > 0:
                priority = 0 if (a, b) == (d, e) else 1 if c == l else 2
                pairs.append((priority, -overlap, (a, b, c), (d, e, l)))
    for priority, _, x, y in sorted(pairs):
        if x in p and y in g:
            outcome[list(outcome)[priority]] += 1
            p.remove(x)
            g.remove(y)
    return dict(outcome, missing=len(g), extra=len(p))


gold = load(R / "experiments/phase11/uiuc11/inputs/A3.jsonl")
base = load(D / "inputs/D0.jsonl")
idx = np.random.default_rng(42).integers(0, 99, size=(5000, 99))


def samples(x):
    return f(np.array(x)[idx].sum(1))


def ci(x, b):
    lo, hi = np.percentile(samples(x) - samples(b), [2.5, 97.5])
    return dict(delta=f(np.sum(x, 0)) - f(np.sum(b, 0)), low=lo, high=hi)


def table(path, x):
    with (T / path).open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(x[0]))
        w.writeheader()
        w.writerows(x)


summary = []
per = []
bycase = []
base_scores = {}
for path in sorted(
    (D / "inputs").glob("*.jsonl"), key=lambda p: (p.stem != "D0", p.name)
):
    m = path.stem
    if m.lower().startswith("i"):
        continue
    data = load(path)
    stats = {k: [] for k in labels + ["all", "word", "bio"]}
    for p in gold:
        z, w, b = data[p]
        g, gw, gb = gold[p]
        x = base[p][0]
        stats["all"].append(counts(z, g))
        stats["word"].append(counts(w, gw))
        stats["bio"].append(counts(b, gb))
        for l in labels:
            stats[l].append(
                counts({s for s in z if s[2] == l}, {s for s in g if s[2] == l})
            )
        bycase.append(
            dict(
                method=m,
                pid=p,
                **pr(stats["all"][-1]),
                **errors(z, g),
                changed=int(x != z),
                added=len(z - x),
                removed=len(x - z),
                corrected=len((z - x) & g),
                lost=len((x - z) & g),
                new_fp=len(z - x - g),
                removed_fp=len(x - z - g),
            )
        )
    if m == "D0":
        base_scores = stats
    row = dict(
        method=m, **pr(np.sum(stats["all"], 0)), **ci(stats["all"], base_scores["all"])
    )
    for k in ["word", "bio"]:
        row[k + "_F1"] = f(np.sum(stats[k], 0))
        row.update({k + "_" + a: v for a, v in ci(stats[k], base_scores[k]).items()})
    for l in labels:
        r = pr(np.sum(stats[l], 0))
        row[l] = r["F1"]
        per.append(dict(method=m, label=l, **r, **ci(stats[l], base_scores[l])))
    row["macro"] = np.mean([row[k] for k in labels])
    for k in list(bycase[-1])[8:]:
        row[k] = sum(z[k] for z in bycase[-99:])
    row["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary.append(row)
    print(m, round(row["F1"], 5), row["changed"])
table("visible.csv", summary)
table("visible_labels.csv", per)
table("visible_problems.csv", bycase)
names = [r["method"] for r in summary]
fig, ax = plt.subplots(figsize=(10, 5))
y = np.arange(len(names))
ax.errorbar(
    [100 * r["delta"] for r in summary],
    y,
    xerr=np.array(
        [[100 * abs(r[k] - r["delta"]) for r in summary] for k in ["low", "high"]]
    ),
    fmt="o",
    capsize=3,
)
ax.axvline(0, color="grey", ls="--")
ax.set_yticks(y, [f"{m}   {100 * r['F1']:.2f}%" for m, r in zip(names, summary)])
ax.invert_yaxis()
ax.set_xlabel("Difference from D0 (percentage points)")
ax.set_title("UIUC-visible entity F1 | 95% paired bootstrap interval", loc="left")
fig.tight_layout()
fig.savefig(T / "visible.png", dpi=160)
fig, ax = plt.subplots(figsize=(9, 6))
a = np.array([[100 * r[l] for l in labels] for r in summary])
ax.imshow(a - a[0], aspect="auto", cmap="RdBu", vmin=-3, vmax=3, alpha=0.5)
for i, j in np.ndindex(a.shape):
    ax.text(j, i, f"{a[i, j]:.2f}", ha="center", va="center")
ax.set_yticks(y, names)
ax.set_xticks(range(6), labels)
ax.set_title("Visible span F1 (%) | blue = gain, red = loss vs. D0", loc="left")
fig.tight_layout()
fig.savefig(T / "visible_labels.png", dpi=160)
