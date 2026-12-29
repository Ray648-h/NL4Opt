from rerank import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

docs = root / "phase10/NL4Opt/docs"
R = D / "reports"


def csvread(p):
    return list(csv.DictReader(p.open()))


def finish(name, lbl):
    plt.xlabel(lbl[0])
    plt.ylabel(lbl[1])
    plt.title(lbl[2])
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(R / (name + ".png"), dpi=160)
    plt.close()


def audit():
    c = csvread(T / "coverage.csv")
    for t in ["OBJ_NAME", "CONST_DIR", "VAR"]:
        plt.plot(
            [int(x["k"]) for x in c],
            [100 * int(x[t]) / int(x[t + "_n"]) for x in c],
            "o-",
            label=t,
        )
    plt.legend()
    finish("coverage", ("K", "Gold span coverage (%)", "Dev | Union over K-best paths"))
    for n in ["span", "context", "joint", "boundary"]:
        plt.hist(
            np.load(M / (n + ".npz"))["scores"][:, 0], bins=60, label=n, histtype="step"
        )
    plt.legend()
    finish(
        "phrase_similarity",
        ("Top cosine", "Queries", "All queried spans | 99 Dev + 24 industrial"),
    )
    a = csvread(D / "span_metrics.csv")
    plt.figure(figsize=(10, 4))
    plt.bar([x["method"] for x in a], [float(x["F1"]) * 100 for x in a])
    plt.ylim(85, 91)
    plt.axhline(float(a[0]["F1"]) * 100, ls="--", color="gray")
    finish(
        "span_ablation",
        ("Reranking feature", "Word F1 (%)", "Dev | Span and context ablations"),
    )
    gold = {
        x["problem_id"]: key(x["spans"])
        for x in read(old.parent / "phase11/uiuc11/inputs/A3.jsonl")
    }
    preds = {
        n: {
            x["problem_id"]: key(x["spans"])
            for x in read(D / "inputs" / (n + ".jsonl"))
        }
        for n in ["P0", "P1", "P2", "P3", "P4", "context"]
    }
    rows = []
    ex = []
    q = read(M / "queries.jsonl")
    nn = np.load(M / "context.npz")
    meta = read(M / "span_metadata.jsonl")
    prior = {x["surface"]: x for x in read(M / "prior.jsonl")}
    data = {r["problem_id"]: r["document"] for r in read(D / "inputs/P0.jsonl")}
    for i, r in enumerate(q):
        p = r["pid"]
        s = r["surface"]
        if p not in gold or s not in targets:
            continue

        def label(g):
            return next((a[2] for a in g if a[:2] == (r["start"], r["end"])), "O")

        v = nn["scores"][i, :10]
        ix = nn["index"][i, :10]
        w = np.exp((v - v[0]) / 0.07)
        w /= w.sum()
        vote = np.bincount(
            [labs.index(meta[t]["entity_type"]) for t in ix], weights=w, minlength=7
        )
        row = dict(
            surface=s,
            pid=p,
            gold=label(gold[p]),
            **{n: label(preds[n][p]) for n in preds},
        )
        rows.append(row)
        ex.append(
            dict(
                **r,
                document=data[p],
                result=row,
                changed=row["P0"] != row["context"],
                votes=vote.tolist(),
                semantic=np.log((vote[:6] + 0.08) / (vote[6] + 0.08))
                .clip(-2, 2)
                .tolist(),
                prior=prior[s],
                neighbors=[dict(**meta[t], cos=float(b)) for t, b in zip(ix, v)],
            )
        )
    dump(M / "context_examples.jsonl", ex)
    table(M / "ambiguity.csv", rows)
    for n in ["P0", "P1", "P2", "P3", "P4", "context"]:
        print(n, sum(r[n] == r["gold"] for r in rows), len(rows))
    selected = [x for x in ex if x["surface"] == "costs" and x["changed"]][:8]
    if not selected:
        selected = [x for x in ex if x["surface"] == "costs"][:8]
    plt.imshow([x["votes"] for x in selected], vmin=0, vmax=1, aspect="auto")
    plt.xticks(range(7), labs, rotation=30)
    plt.yticks(
        range(len(selected)),
        [
            str(x["pid"])
            + "  "
            + x["result"]["P0"]
            + " → "
            + x["result"]["context"]
            + " ("
            + x["result"]["gold"]
            + ")"
            for x in selected
        ],
        fontsize=8,
    )
    plt.colorbar()
    finish(
        "ambiguous_costs",
        ("Context vote", "ID   baseline → context (gold)", "Dev | costs"),
    )
    for r in selected:
        print(r["pid"], r["result"])
    pre = csvread(old.parent / "phase13_preflight/train_phrase_statistics.csv")
    print(
        "prior match",
        sum(
            x["phrase"] in prior
            and int(x["total_occurrences"]) == prior[x["phrase"]]["total"]
            and int(x["all_entity_hits"]) == prior[x["phrase"]]["entity"]
            for x in pre
        ),
        len(pre),
    )
    print(
        "long",
        sum(
            x["word_end"] - x["word_start"] > 5 for x in meta if x["entity_type"] != "O"
        ),
    )


if __name__ == "__main__":
    audit()
