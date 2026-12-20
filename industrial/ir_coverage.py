"""
Representation-coverage metric (plan metric 1) for the extended IR.

Re-runs the 223-instance format filter, but with the *new* IR's capability set:
the extended IR can now express integer/binary variables, indexed sets,
summations and equality constraints.  So those five reasons are no longer
blockers; the remaining blockers are only:

  * no_model_md                       (no formulation to transcribe)
  * model_md_is_reference_stub        (points at another file)
  * no_detected_decision_variables    (no machine-visible vars)

This is a *structural upper bound*: it does NOT detect nonlinearity / logical
constructs (products, abs/L1, Big-M aux vars) that even a linear-MILP IR cannot
express, and it does not mean the IR was actually authored for those instances.
It answers "how many instances does the new IR close the representation gap
for", reported as old (0) -> new (X).

Writes ``results/ir_coverage_report.md`` (additive; the original
``instance_manifest.*`` written by filter_instances.py is left untouched).
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ir import parse_instance
from filter_instances import classify

HERE = Path(__file__).resolve().parent
DATASET = HERE / "miplib_nl" / "dataset"
RESULTS = HERE / "results"
REPORT = RESULTS / "ir_coverage_report.md"

# The five blockers the extended IR now supports.
NEW_SUPPORTED = {
    "binary_variables",
    "integer_variables",
    "indexed_sets",
    "summations",
    "equality_constraints",
}


def classify_new(ir) -> tuple[bool, list[str]]:
    """(expressible_under_new_ir, remaining_reasons)."""
    _, reasons = classify(ir)
    remaining = [r for r in reasons if r not in NEW_SUPPORTED]
    f = ir.flags
    new_expressible = (
        len(remaining) == 0
        and f.get("has_model_md", False)
        and f.get("n_vars", 0) > 0
        and ir.objective is not None
    )
    return new_expressible, remaining


def main() -> None:
    rows = []
    for d in sorted(DATASET.iterdir()):
        if not d.is_dir() or not (d / "instance.json").exists():
            continue
        ir = parse_instance(d)
        old, _ = classify(ir)
        new, remaining = classify_new(ir)
        rows.append({
            "name": ir.name,
            "old_expressible": old,
            "new_expressible": new,
            "remaining": remaining,
        })

    n = len(rows)
    old_n = sum(1 for r in rows if r["old_expressible"])
    new_n = sum(1 for r in rows if r["new_expressible"])
    remaining_counts = Counter(r for row in rows for r in row["remaining"])

    lines = []
    lines.append("# Extended-IR representation coverage\n")
    lines.append(f"instances scanned: {n}\n")
    lines.append(f"- **old (NL4Opt declaration format) expressible**: {old_n}")
    lines.append(f"- **new (extended IR) expressible**: {new_n}")
    lines.append(f"- coverage delta: {old_n} -> {new_n}\n")
    lines.append("## Remaining blockers (instances still not expressible)\n")
    if remaining_counts:
        for reason, cnt in remaining_counts.most_common():
            lines.append(f"- `{reason}`: {cnt}")
    else:
        lines.append("- (none)\n")
    lines.append("\n## Notes\n")
    lines.append("- This is a *structural* upper bound from `model.md` flags; it does "
                 "NOT detect nonlinearity/logical constructs (products, abs/L1, "
                 "Big-M aux vars), so the true expressible count is at most this.")
    lines.append("- `new_expressible` does not mean an IR was authored — only that the "
                 "five original structural blockers (binary/integer/indexed/summation/"
                 "equality) no longer apply.")
    lines.append("")

    md = "\n".join(lines)
    print(md)
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(md + "\n", encoding="utf-8")
    print(f"wrote {REPORT.name}")


if __name__ == "__main__":
    main()
