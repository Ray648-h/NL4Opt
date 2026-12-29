"""Build label-free Task 2 records from Task 1 predicted entities."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Mapping, Sequence


def _normalize_variable(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def predicted_order_mapping(spans: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Assign stable first-occurrence indices without Gold variable metadata."""

    result: Dict[str, int] = {}
    normalized_to_index: Dict[str, int] = {}
    ordered = sorted((span for span in spans if span.get("label") == "VAR"), key=lambda x: (x["start"], x["end"]))
    for span in ordered:
        text = str(span["text"])
        normalized = _normalize_variable(text)
        if not normalized:
            continue
        index = normalized_to_index.setdefault(normalized, len(normalized_to_index))
        result.setdefault(text, index)
    return result


def build_task2_records(entity_prediction: Mapping[str, Any]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Create objective-first declaration prompts without reading Gold declarations."""

    problem_id = str(entity_prediction["problem_id"])
    document = str(entity_prediction["document"])
    spans = list(entity_prediction.get("entities", []))
    order_mapping = predicted_order_mapping(spans)
    objectives = sorted((s for s in spans if s.get("label") == "OBJ_DIR"), key=lambda x: (x["start"], x["end"]))
    constraints = sorted((s for s in spans if s.get("label") == "CONST_DIR"), key=lambda x: (x["start"], x["end"]))
    records: List[Dict[str, Any]] = []
    for span in [*objectives, *constraints]:
        label = str(span["label"])
        text = str(span["text"])
        start, end = int(span["start"]), int(span["end"])
        if document[start:end] != text:
            raise ValueError(f"trigger offset mismatch for {problem_id}: {start}:{end}")
        records.append(
            {
                "problem_id": problem_id,
                "declaration_id": f"{problem_id}:{label.lower()}:{start}:{end}",
                "document": document,
                "trigger_label": label,
                "trigger_text": text,
                "trigger_start": start,
                "trigger_end": end,
                "prompt": f"<{label}> {text.strip()} </{label}>",
                "order_mapping": order_mapping,
                "order_mapping_source": "task1_pred_first_occurrence",
                "spans": spans,
                "entity_source": "task1_pred",
            }
        )
    diagnostics = {
        "problem_id": problem_id,
        "objective_trigger_count": len(objectives),
        "constraint_trigger_count": len(constraints),
        "record_count": len(records),
        "predicted_variable_count": len(set(order_mapping.values())),
        "has_objective_trigger": bool(objectives),
        "has_constraint_trigger": bool(constraints),
    }
    return records, diagnostics
