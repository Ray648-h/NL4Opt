import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "task1/baseline"),
]
import torch
from core import *
from model.crf_compat import ConditionalRandomField, allowed_transitions
from utils.reader_utils import _assign_ner_tags


def test_core():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    bank = torch.tensor([[1.0, 0], [0, 1], [-1, 0]])
    q = bank[:1]
    s, i = search(q, bank)
    assert i.tolist() == [[0, 1, 2]] and s.tolist() == [[1.0, 0.0, -1.0]]
    assert torch.equal(i, search(q, bank)[1])
    assert search(q, bank[:0]) is None
    labs = torch.tensor([[1, 12, 12]])
    p = vote(s, labs, 3, 0.07)
    assert p.argmax() == 1 and vote(s, labs, 3, 0.07, "majority").argmax() == 12
    e = torch.randn(1, 13).log_softmax(1)
    for mode in ("fixed", "gate", "rescue"):
        z = fuse(e, p, s[:, 0], 0.7, mode)
        assert torch.isfinite(z).all() and torch.allclose(z.exp().sum(1), torch.ones(1))
    assert (
        fuse(e, p, None, 0) is e
        and fuse(e, None, None, 1) is e
        and fuse(e, p, None, 1, "off") is e
    )
    assert _assign_ner_tags("B-VAR", [3, 4]) == (["B-VAR", "I-VAR"], [True, False])
    o = torch.full((1, 13), -15.0)
    o[:, 12] = 0
    rare = torch.zeros_like(o)
    rare[:, 8] = 1
    assert fuse(o, rare, s[:, 0], 0.7, "rescue").argmax() == 8
    assert fuse(o, rare, s[:, 0], 0.7, "gate").argmax() == 12
    assert torch.equal(fuse(o, rare, s[:, 1], 0.7, "rescue"), o)
    assert eligible("train", [1, 0, 4, 6, 2, 1], {0, 1, 2}) == [2, 3]
    assert check_split(dict(train=["a"], dev=[], test=[]))["LP_a"] == "train"
    for fn in (
        lambda: eligible("dev", [], []),
        lambda: check_split(dict(train=["a"], dev=[], test=["a"])),
        lambda: verify_hash("abc", "def"),
    ):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError()
    crf = ConditionalRandomField(
        3, constraints=allowed_transitions("BIO", {0: "O", 1: "B-X", 2: "I-X"})
    )
    x = torch.randn(3, 8, 3)
    mask = torch.arange(8)[None, :] < torch.tensor([3, 8, 1])[:, None]
    y = decode(crf, x, mask)
    for j, (path, _) in enumerate(crf.viterbi_tags(x, mask)):
        assert path == y[j, : len(path)].tolist() and path[0] != 2
    print("unit checks passed")


if __name__ == "__main__":
    test_core()
