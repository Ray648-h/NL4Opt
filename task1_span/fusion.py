"""Word-level K-best paths using backbone probabilities and BIO constraints only."""

from rerank import *


def run():
    ev, _, _ = votes()
    gold = {tuple(x["ids"]): x for x in load("dev")}
    visible = {
        r["problem_id"]: key(r["spans"])
        for r in read(old.parent / "phase11/uiuc11/inputs/A3.jsonl")
    }
    X = load("gen")
    base = []
    for x in X:
        target = spans(project(gold[tuple(x["ids"])], gold[tuple(x["ids"])]["gold"]))
        base.append((spans(project(x, x["base"])), target))
    ref = boot(np.array([[len(a & b), len(a), len(b)] for a, b in base]))
    p = tuple(torch.where(t.isfinite(), 0.0, t) for t in load("crf"))
    rows = []
    for m, n in [("D1", "F1"), ("D2", "F2")]:
        path = D / "deberta" / (m + ".jsonl")
        if not path.exists():
            continue
        data = read(path)
        pred = []
        groups = []
        ui = []
        changed = 0
        assert len(data) == 99
        for i, (r, x) in enumerate(zip(data, X)):
            assert str(r["pid"]) == x["pid"] and r["words"] == x["words"]
            e = torch.tensor(r["probs"]).float().clamp_min(1e-12).log()
            assert e.shape == (len(x["words"]), 13)
            y, s = paths(e, 50, p)
            cand = {}
            for w, v in zip(y.tolist(), s.tolist()):
                cand.setdefault(frozenset(spans(w)), (v, w, w, False))
            a = select(x, cand, ev[x["pid"]], "context")
            out = export(x, cand[a][2])
            changed += out != export(x, [tags.index(t) for t in r["tags"]])
            pred.append(dict(problem_id=x["pid"], document=x["document"], spans=out))
            groups.append((a, base[i][1]))
            ui.append((key(out), visible[x["pid"]]))
        dump(D / "inputs" / (n + ".jsonl"), pred)
        z, c = metrics(n, groups, groups, ui)
        z["subword"] = ""
        z["low"], z["high"] = np.percentile(boot(c) - ref, [2.5, 97.5])
        z["changed"] = changed
        rows.append(z)
        print(z)
    if rows:
        table(D / "fusion_metrics.csv", rows)


if __name__ == "__main__":
    run()
