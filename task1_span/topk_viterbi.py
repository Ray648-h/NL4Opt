import torch, itertools


def params(s):
    c = len(s["transitions"])
    b = s["_constraint_mask"] == 0
    return tuple(
        x.masked_fill(m, -torch.inf)
        for x, m in zip(
            [s["start_transitions"], s["transitions"], s["end_transitions"]],
            [b[c, :c], b[:c, :c], b[:c, c + 1]],
        )
    )


def paths(e, k, p):
    a, t, z = p
    c = len(a)
    v = (a + e[0])[:, None]
    hist = []
    for x in e[1:]:
        u = (v[None, :, :] + t.T[:, :, None]).flatten(1)
        n = v.size(1)
        val, b = u.topk(min(k, u.size(1)))
        hist.append((b, n))
        v = val + x[:, None]
    scores, idx = (v + z[:, None]).flatten().topk(min(k, v.numel()))
    ok = scores.isfinite()
    idx = idx[ok]
    i, j = idx // v.size(1), idx % v.size(1)
    seq = [i]
    for b, n in reversed(hist):
        prev = b[i, j]
        i, j = prev // n, prev % n
        seq.append(i)
    return torch.stack(seq[::-1], 1), scores[ok]


def batch(e, mask, k, p):
    assert mask[:, 0].all() and not (mask[:, 1:] & ~mask[:, :-1]).any()
    return [paths(x[m], k, p) for x, m in zip(e, mask)]


def score(e, y, p):
    a, t, z = p
    return (
        a[y[:, 0]]
        + z[y[:, -1]]
        + t[y[:, :-1], y[:, 1:]].sum(1)
        + e[torch.arange(len(e)), y].sum(1)
    )


def test_paths():
    torch.manual_seed(42)
    p = torch.randn(3), torch.randn(3, 3), torch.randn(3)
    p[0][2] = -torch.inf
    p[1][0, 2] = -torch.inf
    for e in (torch.randn(2, 4, 3), torch.zeros(2, 4, 3)):
        if not e.any():
            p = tuple(torch.where(torch.isfinite(x), 0.0, x) for x in p)
        for x, (ys, s) in zip(
            e,
            batch(
                e, torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool), 10, p
            ),
        ):
            ref = []
            for y in itertools.product(range(3), repeat=ys.size(1)):
                val = (
                    p[0][y[0]]
                    + p[2][y[-1]]
                    + sum(x[i, j] for i, j in enumerate(y))
                    + sum(p[1][a, b] for a, b in zip(y, y[1:]))
                )
                if val.isfinite():
                    ref.append(float(val))
            assert torch.allclose(
                s, torch.tensor(sorted(ref, reverse=True)[:10]), atol=1e-5
            )
            assert len(set(map(tuple, ys.tolist()))) == len(s)
