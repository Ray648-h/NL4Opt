from phrase import *


def read(p):
    return list(map(json.loads, p.read_text().splitlines()))


def export(x, y):
    it = iter(y)
    z = [tags[next(it)] if t["text"].strip() else "O" for t in x["tokens"]]
    assert next(it, None) == None
    return bio_tags_to_spans(x["document"], x["tokens"], z)[0]


targets = "at least|at most|can not exceed|maximum|minimum|available|has|profit|cost|costs|return".split(
    "|"
)


def queries():
    test_paths()
    torch.set_num_threads(1)
    p = load("crf")
    prior = {v["surface"]: v for v in read(M / "prior.jsonl")}
    rows = []
    vec = []
    seq = []
    for x in load("gen") + load("industrial"):
        e = x["e"]
        y, s = paths(e, 50, p)
        assert torch.allclose(score(e, y, p), s, atol=0.001)
        assert y[0].tolist() == x["base"] == paths(e, 1, p)[0][0].tolist()
        word = [project(x, v) for v in y.tolist()]
        seq.append(dict(pid=x["pid"], y=y.tolist(), scores=s.tolist()))
        ix = {(a, b) for w in word for a, b, l in spans(w)}
        n = len(x["words"])
        prob = e[x["first"]].exp()
        for i in range(n):
            for j in range(i + 1, min(n, i + 5) + 1):
                t = phrase(x, i, j)
                c = prior.get(t)
                if (
                    t in targets
                    or (
                        c
                        and c["entity"] >= 2
                        and (c["entity"] >= c["total"] * 0.2 or c["entity"] >= 20)
                    )
                    or (
                        word[0][i] == 12
                        and (
                            prob[i, 12] < 0.92
                            and j - i <= 3
                            or 10 in word[0][max(i - 5, 0) : i]
                            and j - i <= 2
                        )
                    )
                ):
                    ix.add((i, j))
        idx = sorted(ix)
        vec.append(pool(x, idx))
        tok = [t for t in x["tokens"] if t["text"].strip()]
        for i, j in idx:
            a, b = tok[i]["start"], tok[j - 1]["end"]
            rows.append(
                dict(
                    pid=x["pid"],
                    i=i,
                    j=j,
                    surface=phrase(x, i, j),
                    start=a,
                    end=b,
                    text=x["document"][a:b],
                    base=[tags[t] for t in word[0][i:j]],
                )
            )
    dump(M / "queries.jsonl", rows)
    dump(T / "paths.jsonl", seq)
    np.save(M / "q.npy", torch.cat(vec).numpy())
    print(len(rows))


def retrieve():
    q = torch.from_numpy(np.load(M / "q.npy")).flatten(1)
    bank = torch.from_numpy(
        np.concatenate(
            [np.load(M / (n + "_memory.npy")) for n in ["span", "boundary", "context"]],
            1,
        )
    )
    for n, idx in [
        ("joint", [0, 3, 4]),
        ("span", [0]),
        ("context", [3, 4]),
        ("boundary", [0, 1, 2]),
    ]:

        def norm(x):
            return torch.nn.functional.normalize(
                x.reshape(-1, 5, 1024)[:, idx].flatten(1)
            )

        start = time.time()
        k = norm(bank).T
        a, b = zip(*[(x @ k).topk(20) for x in norm(q).split(256)])
        np.savez(
            M / (n + ".npz"),
            scores=torch.cat(a).numpy(),
            index=torch.cat(b).numpy(),
            seconds=time.time() - start,
        )
        print(n, time.time() - start)


if __name__ == "__main__":
    queries()
    torch.set_num_threads(5)
    retrieve()
