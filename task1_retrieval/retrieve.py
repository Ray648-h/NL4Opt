from evaluate import *
from model.crf_compat import ConditionalRandomField, allowed_transitions
from torch.nn.utils.rnn import pad_sequence


def decode_set(crf, cache, nn, params):
    s, idx, labs = nn
    k, tau, lam, kind, rule, threshold, rescue = params
    p = vote(s, labs, k, tau, rule)
    orig = pad_sequence([x["e"] for x in cache], batch_first=True)
    lengths = torch.tensor([len(x["ids"]) for x in cache])
    i = torch.arange(orig.size(1))[None, :]
    mask = i < lengths[:, None]
    interior = (i > 0) & (i < lengths[:, None] - 1)
    old = orig[interior]
    updated = fuse(old, p, s[:, 0], lam, kind, threshold, rescue)
    coverage = float((updated != old).any(1).float().mean())
    orig[interior] = updated
    y = decode(crf, orig, mask)
    return [r[m].tolist() for r, m in zip(y, mask)], coverage


def examples(cache, nn, meta, part):
    s, i, l = nn
    p = vote(s, l, 10, 0.07)
    offset = 0
    seen = Counter()
    targets = [
        "processing nodes",
        "facilities",
        "equipment",
        "capacity",
        "operating cost",
        "transportation cost",
        "at least",
        "no more than",
        "must not exceed",
    ]
    for x in cache:
        words = x["words"]
        j = -1
        for t, first in enumerate(x["first"][1:-1]):
            if not first:
                continue
            j += 1
            u = offset + t
            pattern = next(
                (
                    v
                    for v in targets
                    if " ".join(words[j : j + len(v.split())]).lower() == v
                ),
                None,
            )
            if (
                not pattern
                and part == "industrial"
                and (
                    j < 3
                    or words[j].lower()
                    in (
                        "cost",
                        "staffing",
                        "aircraft",
                        "node",
                        "packages",
                        "requirements",
                    )
                )
            ):
                pattern = words[j]
            if not pattern or seen[pattern] >= 4:
                continue
            seen[pattern] += 1
            yield dict(
                split=part,
                pid=x["pid"],
                phrase=pattern,
                word=j,
                token=words[j],
                base=tags[x["base"][t + 1]],
                max_sim=float(s[u, 0]),
                distribution=dict(zip(tags, p[u].tolist())),
                entropy=float(entropy(p[u : u + 1])[0]),
                agreement=max(Counter(l[u, :10].tolist()).values()) / 10,
                neighbors=[
                    dict(**meta[int(z)], score=float(w))
                    for z, w in zip(i[u, :10], s[u, :10])
                ],
            )
        offset += len(x["ids"]) - 2


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    verify_hash(digest(CK), SHA)
    crf = ConditionalRandomField(
        13, constraints=allowed_transitions("BIO", dict(enumerate(tags)))
    )
    blob = torch.load(D / "crf.pt", weights_only=True)
    verify_hash(blob["hash"], SHA)
    crf.load_state_dict(blob["state"], strict=True)
    crf.eval()
    train, dev, gen, ind = map(load, ["train", "dev", "gen", "industrial"])
    special = json.loads((D / "train.json").read_text())["special"]
    bank, y, keep, meta, get = build(train, dev + gen + ind, special)
    stats = []

    def index(name, cache, b=bank, h="H1", sel=None):
        nn, t = neighbors(name, cache, b, y, h, sel)
        stats.append(t)
        print(t)
        return nn

    nn = index("dev_h1", dev)
    s = nn[0][:, 0]
    threshold, high = torch.quantile(s, torch.tensor([0.25, 0.75])).tolist()
    print("thresholds", threshold, high)
    start = (10, 0.07, 0.2, "fixed", "weighted", threshold, high)
    params = {}
    scores = {}
    runs = {}
    trials = []

    def trial(name, param, neigh=nn):
        pred, coverage = decode_set(crf, dev, neigh, param)
        result = evaluate(dev, pred)
        result[0]["coverage"] = coverage
        params[name] = param
        scores[name] = result[0]["F1"]
        runs[name] = (result, pred)
        trials.append(
            dict(
                id=name,
                **dict(
                    zip(
                        ["k", "tau", "weight", "mode", "rule", "threshold", "rescue"],
                        param,
                    )
                ),
                **result[0],
            )
        )
        print(name, scores[name])
        return name

    def config(k=10, t=0.07, w=0.2, mode="fixed", rule="weighted"):
        return (k, t, w, mode, rule, threshold, high)

    trial("N0", config(w=0))
    assert [x["base"] for x in dev] == runs["N0"][1]
    trial("N1", config(k=1, w=1, rule="nearest"))
    trial("majority", config(w=1, rule="majority"))
    trial("weighted", config(w=1))
    chosen = {"N0": "N0", "N1": "N1"}
    for method, mode in [("N2", "fixed"), ("N3", "gate"), ("N4", "rescue")]:
        candidates = []
        for k, t, w in [
            (10, 0.07, 0.2),
            (5, 0.07, 0.2),
            (20, 0.07, 0.2),
            (10, 0.03, 0.2),
            (10, 0.1, 0.2),
            (10, 0.2, 0.2),
        ] + [(10, 0.07, w) for w in [0.1, 0.3, 0.5, 0.7]]:
            candidates.append(trial(f"{method}_{k}_{t}_{w}", config(k, t, w, mode)))
        chosen[method] = max(candidates, key=scores.get)
    best = max([chosen[k] for k in ("N2", "N3", "N4")], key=scores.get)
    balanced = index("dev_m2", dev, bank[keep], "H1", keep)
    chosen["N5"] = trial("N5", params[best], balanced)
    four = get("H2")
    chosen["N6"] = trial("N6", params[best], index("dev_h2", dev, four, "H2"))
    csvout("hyperparameter_results.csv", trials)
    write(
        "selection.json",
        dict(
            selected=chosen,
            params={k: params[v] for k, v in chosen.items()},
            best_M1=best,
            seed=42,
        ),
    )
    totals = []
    per = []
    diff = []
    for name, key in chosen.items():
        (summary, labels_, details, conf), pred = runs[key]
        lo, hi = bootstrap(runs["N0"][0][3], conf)
        totals.append(dict(method=name, run=key, **summary, ci_low=lo, ci_high=hi))
        per.extend(dict(method=name, **r) for r in labels_)
        diff.extend(dict(method=name, **r) for r in details)
        lines(
            name + "_dev_bio.jsonl",
            [
                dict(pid=x["pid"], tags=[tags[k] for k in path])
                for x, path in zip(dev, pred)
            ],
        )
    csvout("ner_comparison.csv", totals)
    csvout("per_label_metrics.csv", per)
    lines("prediction_differences.jsonl", diff)
    # Selection frozen before any industrial retrieval.
    gnn = index("gen", gen)
    inn = index("industrial", ind)
    for name in ("N0", "N2", "N3", "N4"):
        pred, _ = decode_set(crf, gen, gnn, params[chosen[name]])
        results = exports(gen, pred)
        lines(
            name + "_uiuc.jsonl",
            [{k: r[k] for k in ("problem_id", "document", "spans")} for r in results],
        )
    split = check_split(json.loads((HOME / "phase12/frozen.json").read_text()))
    data = []
    for name, key in [
        ("I0", "N0"),
        ("I1", best),
        ("I1_fixed", chosen["N2"]),
        ("I1_gate", chosen["N3"]),
        ("I1_rescue", chosen["N4"]),
    ]:
        pred, _ = decode_set(crf, ind, inn, params[key])
        out = exports(ind, pred)
        lines(
            name + "_uiuc.jsonl",
            [{k: r[k] for k in ("problem_id", "document", "spans")} for r in out],
        )
        data += industrial(name, out, split)
    csvout("industrial_ner.csv", data)
    csvout("retrieval_statistics.csv", stats)
    lines(
        "retrieval_examples.jsonl",
        list(examples(dev, nn, meta, "dev"))
        + list(examples(ind, inn, meta, "industrial")),
    )
    p = vote(nn[0], nn[2], 10, 0.07)
    em = torch.cat([x["e"][1:-1] for x in dev])
    base = torch.tensor([z for x in dev for z in x["base"][1:-1]])
    gold = torch.tensor([z for x in dev for z in x["gold"][1:-1]])
    lines(
        "dev_diagnostics.jsonl",
        [
            dict(
                sim=float(sim),
                confidence=float(cf),
                error=int(b != g),
                agreement=float(ag),
                entropy=float(h),
                margin=float(m),
            )
            for sim, cf, b, g, ag, h, m in zip(
                s,
                em.exp().amax(1),
                base,
                gold,
                p.amax(1),
                entropy(p),
                -em.exp().topk(2).values.diff().flatten(),
            )
        ],
    )
    print("retrieval complete")


if __name__ == "__main__":
    main()
