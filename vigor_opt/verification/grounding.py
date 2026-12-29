from __future__ import annotations

from typing import Any, Dict, List, Tuple

from vigor_opt.graph.canonicalize import resolve_variable
from vigor_opt.schemas import EvidenceGraph, ProblemInput
from .schema_validator import parse_number


def _text_match(value: str, label: str, graph: EvidenceGraph) -> bool:
    folded = " ".join(value.casefold().split())
    return any(e.node_type == "ENTITY" and e.label == label and
               " ".join(e.text.casefold().split()) == folded for e in graph.nodes)


def validate_grounding(parsed: Dict[str, Any], problem: ProblemInput,
                       graph: EvidenceGraph) -> Tuple[bool, bool, List[str], Dict[str, float]]:
    fields = parsed["fields"]
    issues: List[str] = []
    hard = False
    resolved: List[str] = []
    for value in fields["VAR"]:
        var_id, _ = resolve_variable(value, problem)
        if var_id is None:
            issues.append(f"unresolved VAR: {value}")
            hard = True
        else:
            resolved.append(var_id)
    parsed["canonical_var_ids"] = resolved
    entity_checks = []
    for label in ("PARAM", "LIMIT", "OBJ_NAME", "OBJ_DIR", "CONST_DIR"):
        for value in fields[label]:
            exact = _text_match(value, label, graph)
            if label in {"PARAM", "LIMIT"} and not exact:
                number = parse_number(value)
                exact = number is not None and any(
                    e.node_type == "ENTITY" and e.label == label and parse_number(e.text) == number
                    for e in graph.nodes
                )
            entity_checks.append(exact)
            if not exact:
                issues.append(f"no Task 1 evidence for {label}: {value}")
    relation_scores: List[float] = []
    conflicts = 0
    mention_by_var: Dict[str, List[str]] = {}
    for node in graph.nodes:
        if node.label == "VAR" and node.canonical_var_id:
            mention_by_var.setdefault(node.canonical_var_id, []).append(node.node_id)
    param_nodes = {n.text.casefold(): n.node_id for n in graph.nodes if n.label == "PARAM"}
    pair_details = []
    for var_text, param_text in parsed.get("var_param_pairs", []):
        if param_text is None:
            continue
        var_id, _ = resolve_variable(var_text, problem)
        param_id = param_nodes.get(param_text.casefold())
        candidates = [e for e in graph.edges if e.relation == "candidate_coefficient_for" and
                      e.source_id in mention_by_var.get(var_id or "", []) and e.target_id == param_id]
        score = max((e.score for e in candidates), default=0.0)
        relation_scores.append(score)
        competitor = max((e.score for e in graph.edges if e.relation == "candidate_coefficient_for" and
                          e.target_id == param_id and e.source_id not in mention_by_var.get(var_id or "", [])), default=0.0)
        conflict = competitor >= 0.55 and competitor > score
        conflicts += int(conflict)
        if conflict:
            issues.append(f"VAR-PARAM relation conflict: {var_text} -> {param_text}")
        elif score < 0.55:
            issues.append(f"unknown VAR-PARAM support: {var_text} -> {param_text}")
        pair_details.append((score, competitor))
    var_score = len(resolved) / max(1, len(fields["VAR"]))
    entity_score = sum(entity_checks) / max(1, len(entity_checks))
    relation_score = sum(relation_scores) / max(1, len(relation_scores))
    ambiguity = conflicts / max(1, len(relation_scores))
    return not hard, hard, issues, {
        "variable_grounding": var_score, "entity_grounding": entity_score,
        "relation_support": relation_score, "ambiguity": ambiguity,
    }
