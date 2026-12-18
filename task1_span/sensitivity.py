from rerank import *


def run():
    gold = {tuple(x["ids"]): x for x in load("dev")}
    gen = load("gen")
    cand = []
    for x, row in zip(gen, read(T / "paths.jsonl")):
        pool = {}
        for y, s in zip(row["y"], row["scores"]):
            w = project(x, y)
            pool.setdefault(frozenset(spans(w)), (s, y, w, False))
        cand.append(pool)
    rows = []
    for k, tau in [(3, 0.07), (5, 0.07), (10, 0.07), (20, 0.07), (10, 0.03), (10, 0.1)]:
        ev, *_ = votes(k, tau)
        for m in ["P2", "P3", "P4", "context", "context_prior"]:
            start = time.perf_counter()
            c = []
            b = []
            for x, v in zip(gen, cand):
                r = select(x, v, ev[x["pid"]], m)
                g = gold[tuple(x["ids"])]
                target = spans(project(g, g["gold"]))
                for a, o in [(r, c), (next(iter(v)), b)]:
                    o.append([len(a & target), len(a), len(target)])
            lo, hi = np.percentile(boot(np.array(c)) - boot(np.array(b)), [2.5, 97.5])
            tp, n, d = np.sum(c, axis=0)
            rows.append(
                dict(
                    method=m,
                    k=k,
                    tau=tau,
                    F1=2 * tp / (n + d),
                    low=lo,
                    high=hi,
                    ranking_sec=time.perf_counter() - start,
                )
            )
    table(M / "sensitivity.csv", rows)
    print(max(rows, key=lambda r: r["F1"]))


if __name__ == "__main__":
    run()
