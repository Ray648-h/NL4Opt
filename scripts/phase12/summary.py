"""Build local paired comparisons and update handoff without overwriting historical runs."""

import csv, json, datetime, re, os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[2])
D = Path("experiments/phase12")
U = D.parent / "phase11/uiuc11"
G = Path("research_guide")


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return {x["problem_id"]: x for x in map(json.loads, p.read_text().splitlines())}


def table(path, data):
    if not data:
        return
    with path.open("w", newline="") as f:
        c = csv.DictWriter(f, fieldnames=list(data[0]))
        c.writeheader()
        c.writerows(data)


def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


splits = {
    p: k
    for k, v in read(D.parent / "phase11/splits/frozen.json").items()
    if k in ("train", "dev", "test")
    for p in v
}


def split(p):
    return splits[p.split("_", 1)[1]]


def inp(m):
    return rows(D / (m + "_uiuc.jsonl"))


base = inp("N0")
gold = rows(U / "inputs/A3.jsonl")
assert base == rows(U / "inputs/A4.jsonl") and inp("I0") == rows(
    U / "inputs/industrial.jsonl"
)
with (D / "industrial_annotation_review.jsonl").open("w") as f:
    for p, x in inp("I0").items():
        s = x["document"]
        assert all(s[a["start"] : a["end"]] == a["text"] for a in x["spans"])
        print(
            json.dumps(
                dict(
                    problem_id=p,
                    split=split(p),
                    document=s,
                    tokens=[
                        [a.group(), a.start(), a.end()]
                        for a in re.finditer(r"\w+|[^\w\s]", s)
                    ],
                    spans=[],
                    status="pending",
                    offset="[start,end)",
                    reviewer=None,
                )
            ),
            file=f,
        )


def spans(x):
    return {(a["start"], a["end"], a["label"]) for a in x["spans"]}


metrics = []
industrial = []
changes = []
for m in "N0 N2 N3 N4 I0 I1 I1_fixed O1 O2 O3 O4 O5 O6 O7".split():
    d = D / "e2e" / m
    if m == "O7":
        d = U / "remote/runs/A3/1797512576"
    elif not (d / "done.json").exists():
        continue
    r = read(d / "metrics.json")
    if m.startswith("I"):
        cases = read(d / "uiuc_cases.json")
        for k in ["all", "train", "dev", "test"]:
            v = [x for p, x in cases.items() if k == "all" or split(p) == k]
            industrial.append(
                dict(
                    method=m,
                    split=k,
                    n=len(v),
                    strict_xml=sum(x["syntax"] for x in v),
                    parser_returned=len(v),
                    nonempty_objective=sum(x["parsed"] for x in v),
                    any_constraint=sum(bool(x["parsed_constraints"]) for x in v),
                )
            )
        continue
    c = read(d / "official_cases.json")
    a = read(d / "uiuc_metrics.json")
    metrics.append(
        dict(
            method=m,
            official=r["accuracy"],
            native=a["accuracy"],
            objective=r["objectives"],
            constraints=r["constraints"],
            full=r["full"],
            parse=r["parse_rate"],
            strict=r["syntax_rate"],
            missing=sum(x["fn"] for x in c.values()),
            extra=sum(x["fp"] for x in c.values()),
            ms=r["seconds"] * 1000 / 99,
            source="Phase11 A3"
            if m == "O7"
            else read(d / "done.json").get("identical_to", m),
        )
    )
    if m == "N0":
        ref = c
    if m.startswith("N"):
        for p, y in inp(m).items():
            b, t, g = map(spans, [base[p], y, gold[p]])
            assert y["document"] == gold[p]["document"]
            row = dict(
                method=m,
                pid=p,
                changed=int(b != t),
                removed=str(sorted(b - t)),
                added=str(sorted(t - b)),
            )
            for l in "OBJ_NAME CONST_DIR VAR PARAM LIMIT OBJ_DIR".split():
                for name, u, v in [("TP", t & g, b & g), ("FP", t - g, b - g)]:
                    row[l + "_" + name] = sum(z[2] == l for z in u) - sum(
                        z[2] == l for z in v
                    )
            for key in ["objective", "matched", "fp", "fn", "full"]:
                row[key] = c[p][key] - ref[p][key]
            row["error_delta"] = row["fp"] + row["fn"]
            changes.append(row)
table(D / "downstream.csv", [x for x in metrics if x["method"].startswith("N")])
table(
    D / "oracle.csv",
    [
        dict(x, method="O0") if x["method"] == "N0" else x
        for x in metrics
        if x["method"] == "N0" or x["method"].startswith("O")
    ],
)
table(D / "industrial_uiuc.csv", industrial)
table(D / "propagation.csv", changes)
print(metrics, industrial)
registry = [
    x for x in read(G / "experiment_registry.json") if not x["id"].startswith("P12_")
]
for k in ["features", "retrieve", "downstream", "oracle"]:
    entries = [
        x.split()[1]
        for x in (D / "status.txt").read_text().splitlines()
        if x.startswith(k + " ")
    ]
    status = (
        ("SUCCEEDED" if entries[-1] == "0" else "FAILED") if entries else "UNCONFIRMED"
    )
    registry.append(
        dict(
            id="P12_" + k,
            status=status,
            command="bash scripts/phase12/run_phase12.sh " + k,
            output=str(D),
        )
    )
save(G / "experiment_registry.json", registry)
table(G / "experiment_registry.csv", registry)
progress = read(G / "progress.json")
progress.update(
    updated=datetime.datetime.now().astimezone().isoformat(), experiments=registry
)
save(G / "progress.json", progress)
block = "<!-- phase12 -->\n## Phase 12 检索增强 NER\n"
block += "分支 feature/retrieval-augmented-ner。99 题 Dev 选参，N0 88.47%，N2 88.50%，N3 88.54%。N3 导出的实体与 N0 相同。\n\n"
block += " / ".join(x["id"] + " " + x["status"] for x in registry[-4:]) + "\n\n"
block += (
    "统一 Declaration Accuracy（O 为诊断） "
    + "，".join("%s %.2f%%" % (x["method"], 100 * x["official"]) for x in metrics)
    + "\n\n"
)
block += "操作见 research_guide/PHASE12_RUNBOOK.md，结果在 experiments/phase12。下一步先核验工业 Train 的 5 对标注，再考虑少样本检索。冻结 Test 不调参。下文保留历史记录。\n<!-- /phase12 -->\n"
for p in [
    Path("START_HERE.md"),
    G / "CURRENT_STATUS.md",
    G / "NEXT_ACTIONS.md",
    G / "GEMINI_HANDOFF.md",
]:
    p.write_text(
        block
        + re.sub(r"(?s)^<!-- phase12 -->.*?<!-- /phase12 -->\n", "", p.read_text())
    )
