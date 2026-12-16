#!/usr/bin/env python3
"""Audit Task 1 CoNLL to Task 2 generation-data alignment."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2e.alignment import audit_alignment, read_conll_documents, read_generation_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conll", required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = audit_alignment(read_conll_documents(args.conll), read_generation_jsonl(args.generation))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("generation_count", "conll_count", "status_counts", "alignment_rate")}, indent=2))


if __name__ == "__main__":
    main()
