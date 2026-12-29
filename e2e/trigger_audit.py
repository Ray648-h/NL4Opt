"""Audit declaration/trigger cardinality in NL4Opt generation data."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Mapping, Sequence


TRIGGER_LABELS = ("OBJ_DIR", "CONST_DIR")


def audit_problem(problem_id: str, content: Mapping[str, Any]) -> Dict[str, Any]:
    """Describe what the official declaration-level ``zip`` retains or drops."""
    declarations = [content["obj_declaration"], *content["const_declarations"]]
    spans = content.get("spans", [])
    raw_triggers = [span for span in spans if span.get("label") in TRIGGER_LABELS]
    usable_triggers = [span for span in raw_triggers if "text" in span]
    missing_text = [span for span in raw_triggers if "text" not in span]
    paired = min(len(declarations), len(usable_triggers))

    return {
        "problem_id": str(problem_id),
        "declaration_count": len(declarations),
        "objective_count": 1,
        "constraint_count": len(content["const_declarations"]),
        "raw_obj_dir_count": sum(span.get("label") == "OBJ_DIR" for span in raw_triggers),
        "raw_const_dir_count": sum(span.get("label") == "CONST_DIR" for span in raw_triggers),
        "usable_trigger_count": len(usable_triggers),
        "missing_text_trigger_count": len(missing_text),
        "zip_pair_count": paired,
        "declarations_dropped_by_zip": len(declarations) - paired,
        "triggers_dropped_by_zip": len(usable_triggers) - paired,
        "cardinality_delta": len(usable_triggers) - len(declarations),
        "missing_text_triggers": missing_text,
    }


def audit_dataset(rows: Sequence[tuple[str, Mapping[str, Any]]]) -> Dict[str, Any]:
    problems = [audit_problem(problem_id, content) for problem_id, content in rows]
    totals = Counter()
    total_keys = (
        "declaration_count", "objective_count", "constraint_count",
        "raw_obj_dir_count", "raw_const_dir_count", "usable_trigger_count",
        "missing_text_trigger_count", "zip_pair_count",
        "declarations_dropped_by_zip", "triggers_dropped_by_zip",
    )
    for row in problems:
        for key in total_keys:
            totals[key] += row[key]

    mismatches = [row for row in problems if row["cardinality_delta"] != 0]
    return {
        "problem_count": len(problems),
        "totals": dict(totals),
        "cardinality_mismatch_problem_count": len(mismatches),
        "cardinality_delta_distribution": dict(
            sorted(Counter(str(row["cardinality_delta"]) for row in mismatches).items())
        ),
        "warning": (
            "Counts alone cannot prove semantic declaration-to-trigger alignment; "
            "the official loader pairs ordered lists with zip and silently truncates."
        ),
        "mismatch_problems": mismatches,
        "problems": problems,
    }
