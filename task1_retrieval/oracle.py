"""Diagnostic interventions. Never called by the predictive pipeline."""

from downstream import D, U, run, json


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def intervene(row, gold, label):
    assert row["document"] == gold["document"]
    keep = [s for s in row["spans"] if s["label"] != label]
    spans = keep.copy()
    skipped = []
    for s in gold["spans"]:
        if s["label"] != label:
            continue
        if any(t["start"] < s["end"] and s["start"] < t["end"] for t in spans):
            skipped.append(s)
        else:
            spans.append(s)
    spans.sort(key=lambda s: s["start"])
    assert [s for s in spans if s["label"] != label] == keep
    return dict(row, spans=spans), skipped


if __name__ == "__main__":
    gold = {r["problem_id"]: r for r in rows(U / "inputs/A3.jsonl")}
    base = rows(D / "N0_uiuc.jsonl")
    methods = []
    with (D / "oracle_conflicts.jsonl").open("w") as log:
        for i, label in enumerate(
            "VAR PARAM LIMIT CONST_DIR OBJ_DIR OBJ_NAME".split(), 1
        ):
            m = "O" + str(i)
            methods.append(m)
            with (D / (m + "_uiuc.jsonl")).open("w") as f:
                for r in base:
                    p = r["problem_id"]
                    x, skipped = intervene(r, gold[p], label)
                    print(json.dumps(x), file=f)
                    print(
                        json.dumps(dict(method=m, label=label, pid=p, skipped=skipped)),
                        file=log,
                    )
    run(methods)
