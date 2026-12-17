import csv
from memory import *


def csvout(name, rows):
    with (D / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(cache, ys):
    metric = SpanF1()
    counts = Counter()
    details = []
    conf = []
    for x, y in zip(cache, ys):
        g, b, p = [spans(v) for v in (x["gold"], x["base"], y)]
        metric([p], [g])
        gs, bs, ps = [set(d.items()) for d in (g, b, p)]
        row = Counter(
            tp=len(gs & ps),
            fp=len(ps - gs),
            fn=len(gs - ps),
            added_fp=len(ps - bs - gs),
            lost_tp=len((gs & bs) - ps),
            new_tp=len((gs & ps) - bs),
        )
        for (l, r), v in ps - gs:
            if (l, r) in g:
                row["type_errors"] += 1
            elif any(not (r < a or l > z) and v == w for (a, z), w in gs):
                row["boundary_errors"] += 1
        for base, trial, true in zip(x["base"][1:-1], y[1:-1], x["gold"][1:-1]):
            if base == 12 and true != 12 and trial == true:
                row["O_corrected"] += 1
            if base == true != 12 and trial == 12:
                row["entity_lost_O"] += 1
        for k in set(g) | set(p) | set(b):
            left = b.get(k) == g.get(k)
            right = p.get(k) == g.get(k)
            row[
                ["both_wrong", "gain", "loss", "both_right"][int(left) * 2 + int(right)]
            ] += 1
        counts.update(row)
        details.append(
            dict(
                pid=x["pid"],
                counts=dict(row),
                entities=[
                    [l, r, g.get((l, r)), b.get((l, r)), p.get((l, r))]
                    for l, r in sorted(set(g) | set(p) | set(b))
                ],
            )
        )
        conf.append([len(gs & ps), len(ps), len(gs)])
    vals = metric.get_metric()
    per = [
        dict(
            label=k,
            P=vals["P@" + k],
            R=vals["R@" + k],
            F1=vals["F1@" + k],
            FP=metric._FP[k],
            FN=metric._GT[k] - metric._TP[k],
        )
        for k in tags[0:12:2]
        for k in [k[2:]]
    ]
    totals = dict(
        P=vals["micro@P"],
        R=vals["micro@R"],
        F1=vals["micro@F1"],
        macro=sum(v["F1"] for v in per) / 6,
    )
    totals.update(
        {
            k: counts[k]
            for k in "tp fp fn boundary_errors type_errors O_corrected entity_lost_O added_fp lost_tp new_tp both_right both_wrong gain loss".split()
        }
    )
    return totals, per, details, np.array(conf)


def bootstrap(base, trial):
    idx = np.random.default_rng(42).integers(len(base), size=(2000, len(base)))

    def f(a):
        tp, n, g = a[idx].sum(1).T
        return 2 * tp / (n + g)

    return np.percentile(f(trial) - f(base), [2.5, 97.5]).tolist()


def industrial(stage, preds, split):
    rows = []
    for k in ("all", "train", "dev", "test"):
        group = [r for r in preds if k == "all" or split[r["problem_id"]] == k]
        c = Counter(y for r in group for y in {e["label"] for e in r["spans"]})
        rows.append(
            dict(
                method=stage,
                split=k,
                n=len(group),
                mean_entities=sum(len(r["spans"]) for r in group) / len(group),
                empty=sum(not r["spans"] for r in group),
                **{
                    v: c[v]
                    for v in [
                        "VAR",
                        "OBJ_DIR",
                        "OBJ_NAME",
                        "CONST_DIR",
                        "PARAM",
                        "LIMIT",
                    ]
                },
            )
        )
    return rows
