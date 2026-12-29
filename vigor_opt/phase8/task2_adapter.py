from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from vigor_opt.schemas import Candidate, EntityMention
from .official_data import OfficialExample, spans_from_entities

TRIGGER_LABELS = ("OBJ_DIR", "CONST_DIR")


@dataclass
class CandidateEnvelopeResult:
    candidates: List[Candidate] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)
    empty_declarations: List[str] = field(default_factory=list)


def declaration_id(problem_id: str, label: str, start: int, end: int) -> str:
    return f"{problem_id}:{label.casefold()}:{start}:{end}"


def build_task2_inference_records(example: OfficialExample,
                                  predicted_entities: Sequence[EntityMention] | None = None) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Build label-free declaration prompts without decoder targets or gold declarations."""
    spans = (list(example.inference.get("spans", [])) if predicted_entities is None
             else spans_from_entities(predicted_entities))
    records = []
    counts = {"objective_triggers": 0, "constraint_triggers": 0, "total_triggers": 0,
              "missing_objective_trigger_text": 0, "missing_constraint_trigger_text": 0}
    for span in spans:
        label = span.get("label")
        if label not in TRIGGER_LABELS:
            continue
        if "text" not in span:
            counts["missing_objective_trigger_text" if label == "OBJ_DIR" else
                   "missing_constraint_trigger_text"] += 1
            continue
        did = declaration_id(example.problem_id, label, int(span["start"]), int(span["end"]))
        record = {
            "problem_id": example.problem_id,
            "declaration_id": did,
            "document": example.inference["document"],
            "trigger_label": label,
            "trigger_text": span["text"],
            "trigger_start": int(span["start"]),
            "trigger_end": int(span["end"]),
            "prompt": f"<{label}> {str(span['text']).strip()} </{label}>",
            "order_mapping": dict(example.inference.get("order_mapping", {})),
            "spans": spans,
        }
        if set(record).intersection({"obj_declaration", "const_declarations"}):
            raise AssertionError("gold leakage into Task 2 inference record")
        records.append(record)
        counts["objective_triggers" if label == "OBJ_DIR" else "constraint_triggers"] += 1
        counts["total_triggers"] += 1
    return records, counts


def adapt_candidate_envelope(raw: Mapping[str, Any]) -> CandidateEnvelopeResult:
    if raw.get("schema_version") != "vigor-candidates-v1":
        raise ValueError("schema_version must be vigor-candidates-v1")
    problem_id = str(raw.get("problem_id", ""))
    if not problem_id:
        raise ValueError("problem_id is required")
    result = CandidateEnvelopeResult()
    declarations = raw.get("declarations")
    if not isinstance(declarations, list):
        raise ValueError("declarations must be a list")
    for declaration in declarations:
        did = str(declaration.get("declaration_id", ""))
        if not did:
            result.issues.append("declaration missing declaration_id")
            continue
        candidates = declaration.get("candidates", [])
        if not isinstance(candidates, list):
            result.issues.append(f"{did}: candidates must be a list")
            continue
        if not candidates:
            result.empty_declarations.append(did)
            continue
        for fallback_rank, item in enumerate(candidates):
            external_rank = item.get("rank", fallback_rank)
            if not isinstance(external_rank, int) or external_rank < 0:
                result.issues.append(f"{did}: invalid rank {external_rank!r}")
                continue
            raw_xml = item.get("raw_xml")
            if raw_xml is None:
                raw_xml = ""
                result.issues.append(f"{did}: XML generation failed for rank {external_rank}")
            result.candidates.append(Candidate(
                problem_id=problem_id,
                declaration_id=f"{did}:candidate:{external_rank}",
                trigger_label=str(declaration.get("trigger_label", "")),
                trigger_text=str(declaration.get("trigger_text", "")),
                rank=external_rank + 1,  # external v1 is zero-based; VIGOR internal rank is one-based.
                raw_xml=str(raw_xml), mean_logprob=item.get("mean_logprob"),
                token_count=int(item.get("token_count", 0)),
            ))
    return result
