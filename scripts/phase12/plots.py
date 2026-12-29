"""Charts and token-level case studies from cached outputs only."""

from pathlib import Path
import json, csv, torch, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[2] / "experiments/phase12"
F = D / "figures"
F.mkdir(exist_ok=True)


def data(name):
    return list(csv.DictReader((D / (name + ".csv")).open()))


def lines(name):
    return list(map(json.loads, (D / (name + ".jsonl")).open()))


def finish(name, title, x, y):
    plt.title(title, loc="left", weight="bold")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(F / (name + ".png"), dpi=160)
    plt.close()


plt.rcParams.update(
    {"figure.figsize": (8, 4.3), "axes.spines.top": False, "axes.spines.right": False}
)
labels = data("per_label_metrics")
methods = ["N0", "N2", "N3", "N5", "N6"]
for i, m in enumerate(methods):
    a = [r for r in labels if r["method"] == m]
    plt.bar(
        np.arange(6) + (i - 2) * 0.16, [100 * float(r["F1"]) for r in a], 0.16, label=m
    )
plt.xticks(range(6), [r["label"] for r in a])
plt.legend(ncol=5, loc="lower center")
finish("labels", "NL4Opt Dev | exact span scores", "Entity", "F1 (%)")
for v in ["k", "tau", "weight"]:
    for m in ("N2", "N3", "N4"):
        a = sorted(
            (float(r[v]), float(r["F1"]) * 100)
            for r in data("hyperparameter_results")
            if r["id"].startswith(m + "_")
            and all(
                float(r[k]) == n
                for k, n in dict(k=10, tau=0.07, weight=0.2).items()
                if k != v
            )
        )
        plt.plot(*zip(*a), "o--" if m == "N4" else "o-", label=m)
    plt.axhline(88.4688995, color="grey", linestyle=":", label="N0")
    plt.legend()
    finish(v, "One-factor sensitivity | N3 and N4 may overlap", v, "Micro-F1 (%)")
diag = lines("dev_diagnostics")
plt.hist([r["sim"] for r in diag], bins=60)
finish("similarity", "Dev subwords | top match", "Cosine similarity", "Count")
a = np.array(sorted((r["confidence"], r["error"]) for r in diag))
b = np.array([v.mean(0) for v in np.array_split(a, 20)])
plt.plot(b[:, 0], 100 * b[:, 1], "o-")
finish("confidence", "Dev | 20 equal-count bins", "Mean confidence", "Token error (%)")
for r in data("downstream"):
    m = r["method"]
    x = next(float(z["F1"]) * 100 for z in data("ner_comparison") if z["method"] == m)
    y = float(r["official"]) * 100
    plt.scatter(x, y)
    plt.annotate(
        m, (x, y), xytext=(3, -13 if m != "N4" else 5), textcoords="offset points"
    )
plt.margins(0.18)
finish(
    "end_to_end",
    "NER vs. official scoring | 99 Dev problems",
    "Micro-F1 (%)",
    "Declaration Accuracy (%)",
)


def load(n):
    return torch.load(
        D / (n + ".pt"), map_location="cpu", weights_only=True, mmap=True
    )["rows"]


dev = load("dev")
gen = {tuple(x["ids"]): x["pid"] for x in load("gen")}
assert len(gen) == 99
tags = list(json.loads((D / "memory_bank/label_mapping.json").read_text()))
nn = np.load(D / "dev_h1.npz")
meta = lines("memory_bank/metadata")
offset = 0
cases = []
trigger = 0
for i, (x, z) in enumerate(zip(dev, lines("N3_dev_bio"))):
    assert x["pid"] == z["pid"]
    pid = gen[tuple(x["ids"])]
    for j in range(1, len(x["ids"]) - 1):
        u = offset + j - 1
        s = nn["similarity"][u, :10]
        w = np.exp((s - s[0]) / 0.07)
        p = np.bincount(nn["labels"][u, :10], weights=w / w.sum(), minlength=13)
        trigger += int(
            x["e"][j].softmax(0)[12] >= 0.95
            and max(p[:12]) >= 0.85
            and s[0] >= 0.9946812391281128
        )
        if z["tags"][j] == tags[x["base"][j]]:
            continue
        cases.append(
            dict(
                pid=pid,
                word=x["words"][sum(x["first"][: j + 1]) - 1],
                first=x["first"][j],
                position=j,
                base=tags[x["base"][j]],
                new=z["tags"][j],
                gold=tags[x["gold"][j]],
                votes=p.tolist(),
                neighbors=[
                    dict(meta[k], similarity=float(t))
                    for k, t in zip(nn["indices"][u, :10], s)
                ],
            )
        )
    offset += len(x["ids"]) - 2
assert offset == len(diag)
(D / "changed_tokens.json").write_text(
    json.dumps(dict(N4_rescue_triggers=trigger, cases=cases), indent=2)
)
print(trigger, [(c["word"], c["first"], c["base"], c["new"], c["gold"]) for c in cases])
for i, c in enumerate(cases):
    plt.barh(
        np.arange(13) + 0.28 * i,
        c["votes"],
        0.25,
        label=f"{c['word']} | {c['base']} to {c['new']} | gold {c['gold']}",
    )
plt.yticks(range(13), tags)
plt.legend(loc="center right", fontsize=8)
finish("cases", "N3 changes | weighted votes on affected subwords", "Vote share", "BIO")
