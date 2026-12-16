#!/usr/bin/env python3
"""Materialize the Phase 10 declaration/trigger cardinality audit."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2e.alignment import read_generation_jsonl
from e2e.trigger_audit import audit_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = audit_dataset(read_generation_jsonl(args.generation))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "problem_count": report["problem_count"],
        "totals": report["totals"],
        "cardinality_mismatch_problem_count": report["cardinality_mismatch_problem_count"],
        "cardinality_delta_distribution": report["cardinality_delta_distribution"],
    }, indent=2))


if __name__ == "__main__":
    main()
