"""Format-compatibility filter: classify each MIPLIB-NL instance against the
NL4Opt Task 2 declaration format.

The NL4Opt declaration format (see ``teamlong/parsers.py``) supports:

  * continuous variables only (no integer / binary),
  * a linear objective over *named* variables,
  * seven constraint templates (sum / upperbound / lowerbound / linear /
    ratio / xby / xy), i.e. no indexed sets, no summations, no equalities.

Every instance that cannot be expressed gets a *reason* (the MD plan asks that
these be recorded as "representation insufficiency", never silently skipped).

Outputs:
  * ``results/instance_manifest.csv``  -- one row per instance
  * ``results/instance_manifest.json`` -- full detail incl. reasons
  * a console summary (counts by verdict and by reason)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from build_ir import ProblemIR, parse_instance

REASONS = (
    "binary_variables",
    "integer_variables",
    "indexed_sets",
    "summations",
    "equality_constraints",
    "model_md_is_reference_stub",
    "no_detected_decision_variables",
    "no_model_md",
)


def classify(ir: ProblemIR) -> tuple[bool, list[str]]:
    """Return ``(expressible, reasons)`` for one instance."""
    f = ir.flags
    reasons: list[str] = []
    if not f.get("has_model_md"):
        reasons.append("no_model_md")
    if f.get("is_reference_stub"):
        reasons.append("model_md_is_reference_stub")
    if f.get("has_binary"):
        reasons.append("binary_variables")
    if f.get("has_integer"):
        reasons.append("integer_variables")
    if f.get("has_indexed_sets"):
        reasons.append("indexed_sets")
    if f.get("has_summation"):
        reasons.append("summations")
    if f.get("has_equality"):
        reasons.append("equality_constraints")
    if f.get("has_model_md") and f.get("n_vars", 0) == 0 and not f.get("is_reference_stub"):
        reasons.append("no_detected_decision_variables")

    expressible = (len(reasons) == 0
                   and f.get("n_vars", 0) > 0
                   and ir.objective is not None)
    return expressible, reasons


def run(dataset_root: Path, results_dir: Path) -> list[dict]:
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for d in sorted(dataset_root.iterdir()):
        if not d.is_dir() or not (d / "instance.json").exists():
            continue
        ir = parse_instance(d)
        expressible, reasons = classify(ir)
        rows.append({
            "name": ir.name,
            "has_model_md": ir.flags["has_model_md"],
            "n_vars": ir.flags["n_vars"],
            "n_constraints": ir.flags["n_constraints"],
            "has_integer": ir.flags["has_integer"],
            "has_binary": ir.flags["has_binary"],
            "has_indexed_sets": ir.flags["has_indexed_sets"],
            "has_summation": ir.flags["has_summation"],
            "has_equality": ir.flags["has_equality"],
            "objective_direction": (ir.objective.direction if ir.objective else None),
            "optimal_value": ir.optimal_value,
            "expressible": expressible,
            "reasons": reasons,
        })

    _write_manifest(rows, results_dir)
    _summary(rows)
    return rows


def _write_manifest(rows: list[dict], results_dir: Path) -> None:
    csv_path = results_dir / "instance_manifest.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["reasons"] = ";".join(row["reasons"])
            writer.writerow(row)

    json_path = results_dir / "instance_manifest.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"Wrote {csv_path} ({len(rows)} rows)")
    print(f"Wrote {json_path}")


def _summary(rows: list[dict]) -> None:
    expressible = [r for r in rows if r["expressible"]]
    reason_counts = Counter()
    for r in rows:
        for reason in r["reasons"]:
            reason_counts[reason] += 1

    print("\n" + "=" * 60)
    print(f"total instances:            {len(rows)}")
    print(f"expressible (NL4Opt fmt):   {len(expressible)}")
    print(f"not expressible:            {len(rows) - len(expressible)}")
    print("\nreasons (instances affected):")
    for reason in REASONS:
        print(f"  {reason:24s} {reason_counts.get(reason, 0)}")
    print("=" * 60)

    if expressible:
        print("\nexpressible instances:")
        for r in expressible:
            print(f"  {r['name']}  (vars={r['n_vars']}, cons={r['n_constraints']})")
    else:
        print("\nNo instance is directly expressible in the NL4Opt declaration format.")
        print("This is the expected 'representation insufficiency' result; see the report.")


if __name__ == "__main__":
    dataset_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("miplib_nl/dataset")
    results_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results")
    run(dataset_root, results_dir)
