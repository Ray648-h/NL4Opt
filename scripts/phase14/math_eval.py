"""Post-inference only: no answer data enters an input, parser mapping or generation."""

import sys, csv, json, re, math
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[2]
old = root / "experiments/phase11"
D = root / "experiments/phase14"
out = D / "evaluation"
sys.path[:0] = [
    str(old / "uiuc11/uiuc-nlp"),
    str(old / "deps"),
    "/private/tmp/p14deps",
    str(root / "phase10/NL4Opt/industrial"),
]
import parsers
from linear11 import Linear


def read(path):
    return json.loads(path.read_text())


def lines(path):
    data = list(map(json.loads, path.read_text().splitlines()))
    index = {x["problem_id"]: x for x in data}
    assert len(index) == len(data)
    return index


def write(name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: "N/A" if v is None else v for k, v in row.items()})


def norm(s):
    return " ".join(s.casefold().split())


def number(v):
    if v is None or not math.isfinite(float(v)):
        raise ValueError("missing coefficient")
    return float(v)


def canonical(row):
    op, b, a = row
    return op, number(b), tuple(sorted((k, number(v)) for k, v in a.items() if v))


def ratios(tp, n, g):
    if n == 0:
        return (None, None, None)
    return tp / n, tp / g, 2 * tp / (g + n)


def compare(method, row, meta, native):
    pid = row["problem_id"]
    kind, p = pid.split("_", 1)
    text = row["raw_xml"]
    z = parsers.ModelOutputXMLParser(print_errors=False).parse(text, None)
    ref = Linear(**read(old / f"labels/{kind}/{p}.json")).validate()
    refsol = read(old / f"references/{kind}/{p}.json")
    assert ref.check(refsol["solution"])[0] <= 1e-6
    try:
        tree = ET.fromstring("<s>" + text + "</s>")
        strict = bool(len(tree)) and all(c.tag == "DECLARATION" for c in tree)
    except ET.ParseError:
        strict = False
    assert native["syntax"] == strict and native["parsed"] == bool(z.objective.terms)
    y = z.objective.direction.upper()
    labels = Counter(a["label"] for a in row["spans"])
    noise = [
        a["text"]
        for a in row["spans"]
        if a["label"] not in ("PARAM", "LIMIT")
        and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", a["text"])
    ]
    rec = dict(
        method=method,
        problem=p,
        kind=kind,
        strict=int(strict),
        nonempty=int(bool(z.objective.terms)),
        direction_correct=int(y == ref.sense),
        direction_known=int(y in ("MINIMIZE", "MAXIMIZE")),
        parsed_rows=len(z.constraints),
        gold_rows=len(ref.rows),
        noise=len(noise),
        empty=int(not labels),
        **{k: int(labels[k] > 0) for k in ("VAR", "OBJ_DIR", "CONST_DIR", "OBJ_NAME")},
        objective_equal=None,
        row_matches=None,
        precision=None,
        recall=None,
        f1=None,
        solver=None,
        feasible=None,
        abs_error=None,
        reason="",
        detail=dict(
            noise=noise,
            direction=y,
            variables=list(z.objective.terms),
            operators=[a.operator for a in z.constraints],
            ref_value=refsol["value"],
        ),
    )
    if not strict:
        rec["reason"] = row.get("error") or (
            "empty_generation" if not text.strip() else "invalid_xml"
        )
        return rec
    # Do not infer aliases from reference costs, variable order, or fuzzy parser matches.
    if method == "original":
        keys = {norm(k): k for k in ref.variables}
    else:
        assert meta["document"] == row["document"]
        keys = {norm(k): str(v) for k, v in meta["alias_to_id"].items()}

    def lookup(s):
        v = keys.get(norm(s))
        if v not in ref.variables:
            raise ValueError("unmapped_variable")
        return v

    if not z.objective.terms:
        rec["reason"] = "empty_objective"
        return rec
    try:
        raw = [x.text.strip() for x in tree.iter("VAR") if x.text]
        for name in raw:
            lookup(name)
        for tag in ["LIMIT", "PARAM"]:
            for x in tree.iter(tag):
                if not re.fullmatch(
                    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", (x.text or "").strip()
                ):
                    raise ValueError("nonliteral_number")
        objective = {lookup(k): number(t.value) for k, t in z.objective.terms.items()}
        if len(objective) != len(z.objective.terms) or set(objective) != set(
            ref.variables
        ):
            raise ValueError("incomplete_objective")
        if len(list(tree.iter("OBJ_DIR"))) != 1 or len(
            list(tree[0].iter("VAR"))
        ) != len(objective):
            raise ValueError("ambiguous_objective")
        rec["objective_equal"] = int(
            all(abs(v - ref.variables[k][3]) < 1e-6 for k, v in objective.items())
        )
        rec["detail"]["objective"] = objective
        if not z.constraints:
            raise ValueError("no_constraints")
        if len(z.constraints) != len(tree) - 1:
            raise ValueError("unparsed_constraint")
        rows = {}
        c = parsers.const
        for i, a in enumerate(z.constraints):
            if a.operator not in (c.LT, c.GT):
                raise ValueError("unknown_operator")
            op = "<=" if a.operator == c.LT else ">="
            if a.type == c.LINEAR_CONSTRAINT:
                terms = {lookup(k): number(t.value) for k, t in a.terms.items()}
            elif a.type in (c.LOWER_BOUND, c.UPPER_BOUND) and len(a.terms) == 1:
                terms = {lookup(k): 1 for k in a.terms}
            elif a.type == c.SUM_CONSTRAINT:
                terms = {k: 1 for k in objective}
            else:
                raise ValueError("unsupported_constraint")
            source = [lookup(t.text or "") for t in tree[i + 1].iter("VAR")]
            if not terms or set(source) != set(terms) or len(source) != len(terms):
                raise ValueError("ambiguous_constraint")
            rows[str(i)] = [op, number(a.limit), terms]
        rec["detail"]["rows"] = rows
        match = sum(
            (
                Counter(map(canonical, rows.values()))
                & Counter(map(canonical, ref.rows.values()))
            ).values()
        )
        rec.update(row_matches=match)
        rec["precision"], rec["recall"], rec["f1"] = ratios(
            match, len(rows), len(ref.rows)
        )
        if kind != "LP":
            raise ValueError("integer_domain_unsupported")
        if not rec["direction_known"]:
            raise ValueError("unknown_sense")
        # Explicitly predicted bounds required; no reference constraints are copied.
        if not all(
            any(
                op == ">=" and terms == {k: 1} and b >= 0
                for op, b, terms in rows.values()
            )
            for k in objective
        ):
            raise ValueError("missing_explicit_lower_bounds")
        pred = Linear(
            p,
            y,
            {k: ["CONTINUOUS", 0, None, v] for k, v in objective.items()},
            rows,
            {},
        )
        sol = pred.solve()
        rec["solver"] = sol["status"]
        if sol["status"] == "OPTIMAL":
            err, value = ref.check(sol["solution"])
            rec["feasible"] = int(err <= 1e-6)
            rec["abs_error"] = abs(value - refsol["value"])
    except ValueError as exc:
        rec["reason"] = str(exc)
    return rec


def aggregate(method, name, rows):
    aligned = [r for r in rows if r["row_matches"] is not None]
    tp = sum(r["row_matches"] for r in aligned)
    n = sum(r["parsed_rows"] for r in aligned)
    g = sum(r["gold_rows"] for r in aligned)
    return dict(
        method=method,
        group=name,
        n=len(rows),
        **{
            k: sum(x[k] for x in rows)
            for k in (
                "strict",
                "nonempty",
                "direction_correct",
                "direction_known",
                "noise",
                "empty",
                "VAR",
                "OBJ_DIR",
                "CONST_DIR",
                "OBJ_NAME",
                "parsed_rows",
                "gold_rows",
            )
        },
        objective_coverage=sum(x["objective_equal"] is not None for x in rows),
        constraint_coverage=len(aligned),
        compared_pred=n,
        compared_gold=g,
        **dict(zip(["precision", "recall", "f1"], ratios(tp, n, g))),
        solver_coverage=sum(x["feasible"] is not None for x in rows),
        reasons=json.dumps(Counter(x["reason"] for x in rows)),
    )


def main():
    frozen = read(old / "splits/frozen.json")["test"]
    assert len(frozen) == 5
    metadata = lines(D / "adapter.jsonl")
    recs = []
    summary = []
    for m in ["original", "adapter", "mixed", "mixed_rerank"]:
        d = D / "e2e" / m
        raw = lines(d / "predictions.jsonl")
        native = read(d / "uiuc_cases.json")
        rs = [
            compare(m, raw[k + "_" + p], metadata[k + "_" + p], native[k + "_" + p])
            for p in frozen
            for k in ["MILP", "LP"]
        ]
        recs.extend(rs)
        for group in ["all", "MILP", "LP"] + frozen:
            summary.append(
                aggregate(
                    m,
                    group,
                    [x for x in rs if group in ("all", x["kind"], x["problem"])],
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "math_cases.json").write_text(json.dumps(recs, indent=2))
    write(
        "math_cases.csv", [{k: v for k, v in x.items() if k != "detail"} for x in recs]
    )
    write("math_summary.csv", summary)
    for x in summary:
        if x["group"] == "all":
            print(x)


if __name__ == "__main__":
    main()
