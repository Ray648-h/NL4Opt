"""Offline NER Dev sweeps. Reads only caches, writes nothing."""

import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from core import vote, fuse, decode, verify_hash

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task1/baseline"))
from model.crf_compat import ConditionalRandomField, allowed_transitions
from utils.reader_utils import extract_spans
from utils.metric import SpanF1


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("experiments/phase12"))
    ap.add_argument("--k", type=int, choices=range(1, 33), default=10)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--weight", type=float, default=0.2)
    ap.add_argument(
        "--mode", choices=["off", "fixed", "gate", "rescue"], default="fixed"
    )
    a = ap.parse_args()
    torch.set_num_threads(1)
    d = a.dir
    bank = d / "memory_bank"
    sha = json.loads((bank / "manifest.json").read_text())["checkpoint"]

    def load(name):
        z = torch.load(d / name, mmap=True, weights_only=True, map_location="cpu")
        verify_hash(z["hash"], sha)
        return z

    rows = load("dev.pt")["rows"]
    tags = list(json.loads((bank / "label_mapping.json").read_text()))
    crf = ConditionalRandomField(
        13, constraints=allowed_transitions("BIO", dict(enumerate(tags)))
    )
    crf.load_state_dict(load("crf.pt")["state"], strict=True)
    crf.eval()
    e = pad_sequence([r["e"] for r in rows], batch_first=True)
    i = torch.arange(e.size(1))[None, :]
    lengths = torch.tensor([len(r["ids"]) for r in rows])[:, None]
    interior = (i > 0) & (i < lengths - 1)
    if a.mode != "off" and a.weight:
        data = np.load(d / "dev_h1.npz")
        verify_hash(str(data["checkpoint"]), sha)
        s, l = [torch.from_numpy(data[k]) for k in ["similarity", "labels"]]
        p = vote(s, l, a.k, a.tau)
        lo, hi = torch.quantile(s[:, 0], torch.tensor([0.25, 0.75])).tolist()
        e[interior] = fuse(e[interior], p, s[:, 0], a.weight, a.mode, lo, hi)
    assert torch.isfinite(e).all()
    paths = decode(crf, e, i < lengths)
    assert torch.equal(paths, decode(crf, e, i < lengths))
    metric = SpanF1()
    for x, y in zip(rows, paths):
        pred = y[: len(x["ids"])].tolist()
        if a.mode == "off" or a.weight == 0:
            assert pred == x["base"]

        def spans(ids):
            return {
                k: v
                for k, v in extract_spans([tags[n] for n in ids]).items()
                if v != "O"
            }

        metric([spans(pred)], [spans(x["gold"])])
    print(a, metric.get_metric()["micro@F1"])


if __name__ == "__main__":
    main()
