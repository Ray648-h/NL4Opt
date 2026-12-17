import torch
import torch.nn.functional as F
import math


def search(q, bank, k=32, chunk=512):
    if not len(bank):
        return None
    bank = F.normalize(bank.float())
    pairs = [
        (F.normalize(x.float()) @ bank.T).topk(min(k, len(bank)))
        for x in q.split(chunk)
    ]
    return tuple(torch.cat(v) for v in zip(*pairs))


def vote(sim, labels, k, tau, rule="weighted", classes=13):
    if tau <= 0 or k < 1:
        raise ValueError("invalid k/tau")
    n = 1 if rule == "nearest" else k
    s = sim[:, :n]
    w = torch.softmax(s / tau if rule != "majority" else torch.zeros_like(s), 1)
    return torch.zeros(len(s), classes, device=s.device).scatter_add_(
        1, labels[:, :n].long(), w
    )


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(1) / math.log(p.size(1))


def fuse(e, p, sim, lam, kind="fixed", threshold=0.9, rescue=0.95):
    if lam == 0 or p is None or not p.numel() or kind == "off":
        return e
    if not 0 <= lam <= 1:
        raise ValueError("lambda range")
    m = e.float().softmax(1)
    a = torch.full_like(m[:, 0], float(lam))
    if kind in ("gate", "rescue"):
        a *= entropy(m) * (1 - entropy(p)) * torch.sigmoid((sim - threshold) / 0.025)
        a = torch.where(sim < threshold - 0.05, 0.0, a).clamp(0, lam)
        if kind == "rescue":
            choose = (m[:, 12] >= 0.95) & (p[:, :12].amax(1) >= 0.85) & (sim >= rescue)
            a = torch.where(choose, torch.full_like(a, lam), a)
    z = torch.lerp(m, p, a[:, None]).clamp_min(1e-12)
    return torch.where(a[:, None] > 0, (z / z.sum(1, keepdim=True)).log(), e)


def decode(crf, e, mask):
    """Batched equivalent of crf_compat top-1 for right padding."""
    c = e.size(-1)
    assert mask[:, 0].all() and not (mask[:, 1:] & ~mask[:, :-1]).any()
    ban = crf._constraint_mask == 0
    trans = crf.transitions.masked_fill(ban[:c, :c], -10000.0)
    score = e[:, 0] + crf.start_transitions.masked_fill(ban[c, :c], -10000.0)
    back = []
    for t in range(1, e.size(1)):
        val, idx = (score[:, :, None] + trans).max(1)
        score = torch.where(mask[:, t, None], val + e[:, t], score)
        back.append(idx)
    y = (score + crf.end_transitions.masked_fill(ban[:c, c + 1], -10000.0)).argmax(1)
    out = [y]
    for t in reversed(range(len(back))):
        y = torch.where(mask[:, t + 1], back[t].gather(1, y[:, None]).squeeze(1), y)
        out.append(y)
    return torch.stack(out[::-1], 1)


def eligible(split, ids, special):
    if split != "train":
        raise ValueError("non-training source")
    return [i for i, v in enumerate(ids) if i and i < len(ids) - 1 and v not in special]


def check_split(split):
    sets = [set(split[x]) for x in ("train", "dev", "test")]
    if sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError("source overlap")
    return {
        mode + "_" + p: k
        for k in ("train", "dev", "test")
        for p in split[k]
        for mode in ("LP", "MILP")
    }


def verify_hash(actual, expected):
    if actual != expected:
        raise ValueError("cache identity mismatch")
