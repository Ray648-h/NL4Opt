from neighbors import *

torch.set_num_threads(1)


def votes(k=10, tau=0.07):
    meta = read(M / "span_metadata.jsonl")
    lab = torch.tensor([labs.index(x["entity_type"]) for x in meta])
    prior = {x["surface"]: x for x in read(M / "prior.jsonl")}
    rows = read(M / "queries.jsonl")
    v = {}
    for n in ("joint", "span", "context", "boundary"):
        data = np.load(M / (n + ".npz"))
        a = torch.from_numpy(data["scores"][:, :k])
        idx = torch.from_numpy(data["index"][:, :k])
        w = (a / tau).softmax(1)
        v[n] = torch.zeros(len(a), 7).scatter_add_(1, lab[idx], w)
    out = defaultdict(dict)
    examples = []
    for u, r in enumerate(rows):
        l = prior.get(r["surface"], dict(counts=[0] * 7, total=0))
        c = np.array(l["counts"])
        f = (c + 1) / (l["total"] + 2)
        stats = (f[:6] - 0.5) * 4
        z = {
            n: np.log((p[u, :6].numpy() + 0.08) / (p[u, 6].item() + 0.08)).clip(-2, 2)
            for n, p in v.items()
        }
        z.update(
            stats=stats,
            context_prior=0.6 * z["context"] + 0.4 * stats,
            combined=0.6 * z["joint"] + 0.4 * stats,
        )
        out[r["pid"]][r["i"], r["j"]] = z
        if r["surface"] in targets:
            examples.append((u, r, f.tolist()))
    return out, examples, meta


def candidates(x, row, ev, p):
    cand = {}
    wds = [project(x, y) for y in row["y"]]
    for y, w, s in zip(row["y"], wds, row["scores"]):
        a = frozenset(spans(w))
        if a not in cand:
            cand[a] = (s, y, w, False)
    known = set().union(*cand)
    e = x["e"]
    ix = np.flatnonzero(x["first"]).tolist() + [len(e) - 1]
    for (i, j), z in ev.items():
        for l in [1, 4]:
            if (i, j, l) in known or z["combined"][l] < 1:
                continue
            a, b = ix[i], ix[j]
            h = e.clone()
            h[a:b] = -torch.inf
            h[a, 2 * l] = e[a, 2 * l]
            h[a + 1 : b, 2 * l + 1] = e[a + 1 : b, 2 * l + 1]
            h[b, 2 * l + 1] = -torch.inf
            seq, _ = paths(h, 1, p)
            y = seq[0].tolist()
            w = project(x, y)
            val = score(e, seq, p)[0].item()
            cand.setdefault(frozenset(spans(w)), (val, y, w, True))
    return cand, wds


methods = {
    "P0": "none",
    "context_prior": "context_prior",
    "P1": "stats",
    "P2": "span",
    "P3": "joint",
    "P4": "combined",
    "context": "context",
    "boundary": "boundary",
    "S0": "none",
    "S1": "combined",
    "S2": "combined",
    "S3": "combined",
    "S4": "combined",
    "S5": "combined",
}


def select(x, cand, ev, m):
    base = next(iter(cand))
    src = methods[m]
    conf = x["e"][x["first"]].exp().tolist()

    def feat(a):
        i, j, l = a
        if l not in (
            {1}
            if m == "S1"
            else {4}
            if m == "S2"
            else {1, 4}
            if m.startswith("S")
            else {1, 2, 4}
        ):
            return 0
        if (i, j) not in ev:
            return 0
        val = ev[i, j][src][l]
        if m.startswith("S"):
            if l == 1 and j - i > 1 and ev[i, j]["stats"][l] > 1:
                val += 0.6
            if l == 4:
                val -= 0.25 * (j - i - 1)
        return val

    def total(k):
        s, y, w, new = cand[k]
        if src == "none":
            return s
        if new and m != "S5":
            return -math.inf
        plus = k - base
        minus = base - k
        diff = sum(map(feat, plus)) - sum(map(feat, minus))
        penalty = 0
        if m in ("S4", "S5"):
            penalty = sum(2 * conf[i][4] for i, j, l in minus if l == 2) + sum(
                2 for i, j, l in plus if l == 2 and phrase(x, i, j).isdigit()
            )
        return s + 1.25 * diff - penalty

    return max(cand, key=total)


def f1(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def metrics(m, groups, sub, ui):
    def counts(xs):
        return np.array([[len(a & b), len(a), len(b)] for a, b in xs])

    def calc(c):
        t, n, g = c.sum(0)
        return 2 * t / max(n + g, 1)

    c = counts(groups)
    t, n, g = c.sum(0)
    labels = {
        l: calc(
            counts(
                [
                    ({v for v in a if v[2] == i}, {v for v in b if v[2] == i})
                    for a, b in groups
                ]
            )
        )
        for i, l in enumerate(labs[:-1])
    }
    errors = Counter()
    for a, b in groups:
        for i, j, l in a - b:
            if any((i, j) == (k, z) for k, z, _ in b):
                errors["type"] += 1
            elif any(l == v and i < z and k < j for k, z, v in b):
                errors["boundary"] += 1
    return dict(
        method=m,
        F1=calc(c),
        **labels,
        macro=np.mean(list(labels.values())),
        precision=t / n,
        recall=t / g,
        missing=g - t,
        extra=n - t,
        boundary=errors["boundary"],
        type=errors["type"],
        subword=calc(counts(sub)),
        visible=calc(counts(ui)),
    ), c


def boot(c):
    ids = np.random.default_rng(42).integers(99, size=(2000, 99))
    a, b, d = c[ids].sum(1).T
    return 2 * a / (b + d)


def key(v):
    return {(s["start"], s["end"], s["label"]) for s in v}


def main():
    start = time.time()
    ev, examples, meta = votes()
    gold = {tuple(x["ids"]): x for x in load("dev")}
    visible = {
        r["problem_id"]: key(r["spans"])
        for r in read(old.parent / "phase11/uiuc11/inputs/A3.jsonl")
    }
    pred = defaultdict(list)
    groups = defaultdict(list)
    sub = defaultdict(list)
    ui = defaultdict(list)
    coverage = defaultdict(Counter)
    p = load("crf")
    byid = {}
    chosen = {}
    for x, row in zip(load("gen") + load("industrial"), read(T / "paths.jsonl")):
        pid = x["pid"]
        byid[pid] = x
        assert pid == row["pid"]
        cand, ws = candidates(x, row, ev[pid], p)
        dev = pid in visible
        if dev:
            g = gold[tuple(x["ids"])]
            target = spans(project(g, g["gold"]))
            for k in [1, 5, 10, 20, 50]:
                a = list(map(spans, ws[:k]))
                allset = set.union(*a)
                best = max(a, key=lambda v: f1(v, target))
                c = coverage[k]
                c.update(
                    raw=k,
                    bio=len(set(ws[:k])),
                    unique=len(set(map(frozenset, a))),
                    uiuc=len(set(frozenset(key(export(x, w))) for w in ws[:k])),
                    exact=int(target in a),
                    tp=len(best & target),
                    denom=len(best) + len(target),
                    recovered=len((allset & target) - a[0]),
                )
                for t in target:
                    c[labs[t[2]] + "_n"] += 1
                    c[labs[t[2]]] += t in allset
        for m in methods:
            a = select(x, cand, ev[pid], m)
            chosen[m, pid] = a
            s, y, w, expanded = cand[a]
            r = export(x, w)
            pred[m if dev else "ind_" + m].append(
                dict(problem_id=pid, document=x["document"], spans=r)
            )
            if dev:
                groups[m].append((a, target))
                sub[m].append((spans(y), spans(g["gold"])))
                ui[m].append((key(r), visible[pid]))
    for m, v in pred.items():
        dump(D / "inputs" / (m + ".jsonl"), v)
    assert pred["P0"] == read(old / "N0_uiuc.jsonl")
    for m, a in [("I3", "ind_P4"), ("I4", "ind_S5")]:
        dump(D / "inputs" / (m + ".jsonl"), pred[a])
    rows = []
    for m in methods:
        r, c = metrics(m, groups[m], sub[m], ui[m])
        if m == "P0":
            ref = boot(c)
        r["low"], r["high"] = np.percentile(boot(c) - ref, [2.5, 97.5])
        r["changed"] = sum(a != b for a, b in zip(pred[m], pred["P0"]))
        rows.append(r)
        print(m, r["F1"], r["subword"], r["visible"], r["changed"])
    table(D / "span_metrics.csv", rows)
    table(
        T / "coverage.csv",
        [dict(k=k, **c, oracle=2 * c["tp"] / c["denom"]) for k, c in coverage.items()],
    )
    print("elapsed", time.time() - start)
    nn = np.load(M / "joint.npz")
    ex = []
    for u, r, f in examples:
        pid = r["pid"]
        ij = r["i"], r["j"]
        a = chosen["P4", pid]
        ex.append(
            dict(
                **r,
                context=byid[pid]["document"],
                prior=f,
                score=ev[pid][ij]["combined"].tolist(),
                final=[v for v in a if v[0] < ij[1] and v[1] > ij[0]],
                neighbors=[
                    dict(**meta[z], cos=float(t))
                    for z, t in zip(nn["index"][u, :10], nn["scores"][u, :10])
                ],
            )
        )
    dump(M / "retrieval_examples.jsonl", ex)
    table(
        M / "retrieval_statistics.csv",
        [
            dict(
                pool=n,
                queries=len(nn["index"]),
                seconds=float(np.load(M / (n + ".npz"))["seconds"]),
            )
            for n in ["span", "context", "boundary", "joint"]
        ],
    )


if __name__ == "__main__":
    main()
