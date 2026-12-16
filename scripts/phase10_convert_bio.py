#!/usr/bin/env python3
"""Convert structured BIO predictions into Task 2 inference records."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2e.bio import bio_tags_to_spans
from e2e.task2_inputs import build_task2_records


def read_jsonl(path: str):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="JSONL with problem_id, document, tokens and bio_tags")
    parser.add_argument("--entities-output", required=True)
    parser.add_argument("--task2-output", required=True)
    parser.add_argument("--diagnostics-output", required=True)
    args = parser.parse_args()

    entity_rows, task2_rows, diagnostics = [], [], []
    for row in read_jsonl(args.predictions):
        spans, repairs = bio_tags_to_spans(row["document"], row["tokens"], row["bio_tags"])
        entity_row = dict(row)
        entity_row["entities"] = spans
        entity_row["prediction_status"] = "ok" if not repairs else "repaired"
        entity_row["bio_repairs"] = repairs
        entity_rows.append(entity_row)
        records, report = build_task2_records(entity_row)
        task2_rows.extend(records)
        report["bio_repair_count"] = len(repairs)
        diagnostics.append(report)

    for path, rows in ((args.entities_output, entity_rows), (args.task2_output, task2_rows), (args.diagnostics_output, diagnostics)):
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
