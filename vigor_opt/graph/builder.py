from __future__ import annotations

from collections import defaultdict
from typing import List

from vigor_opt.schemas import EvidenceEdge, EvidenceGraph, EvidenceNode, ProblemInput
from .canonicalize import canonical_variables, resolve_variable
from .evidence import coefficient_score, strength
from .segmentation import containing_segment, segment_document

ENTITY_LABELS = {"VAR", "PARAM", "LIMIT", "CONST_DIR", "OBJ_NAME", "OBJ_DIR"}


def build_evidence_graph(problem: ProblemInput) -> EvidenceGraph:
    variables = canonical_variables(problem)
    nodes: List[EvidenceNode] = []
    for variable in variables:
        candidates = [variable.canonical_name, *variable.aliases]
        match_text, start = variable.canonical_name, -1
        for candidate in candidates:
            start = problem.document.casefold().find(candidate.casefold())
            if start >= 0:
                match_text = problem.document[start:start + len(candidate)]
                break
        nodes.append(EvidenceNode(variable.variable_id, "CANONICAL_VAR", match_text, "VAR",
                                  max(0, start), max(0, start) + (len(match_text) if start >= 0 else 0),
                                  variable.variable_id, 1.0))
    edges: List[EvidenceEdge] = []
    unresolved: List[str] = []
    segments = segment_document(problem.document)
    entity_nodes: List[EvidenceNode] = []
    for entity in problem.entities:
        if entity.label not in ENTITY_LABELS:
            continue
        canonical_id = entity.canonical_var_id
        provenance = "provided_canonical_var_id"
        if entity.label == "VAR" and canonical_id is None:
            canonical_id, provenance = resolve_variable(entity.text, problem)
        node = EvidenceNode(entity.mention_id, "ENTITY", entity.text, entity.label,
                            entity.char_start, entity.char_end, canonical_id, entity.confidence)
        nodes.append(node)
        entity_nodes.append(node)
        if entity.label == "VAR":
            if canonical_id:
                edges.append(EvidenceEdge(node.node_id, canonical_id, "alias_of", 1.0, provenance,
                                          problem.document[node.char_start:node.char_end], {"match": provenance}))
            else:
                unresolved.append(node.node_id)

    by_clause = defaultdict(list)
    for node in entity_nodes:
        segment = containing_segment(node.char_start, node.char_end, segments)
        if segment:
            by_clause[segment.segment_id].append(node)
    for segment in segments:
        members = by_clause[segment.segment_id]
        for i, left in enumerate(members):
            for right in members[i + 1:]:
                edges.append(EvidenceEdge(left.node_id, right.node_id, "co_occurs_in_clause", 1.0,
                                          "deterministic_segmentation", segment.text,
                                          {"clause_id": segment.segment_id}))
        vars_ = [n for n in members if n.label == "VAR"]
        params = [n for n in members if n.label == "PARAM"]
        for var in vars_:
            for param in params:
                between = sum(1 for other in vars_ if other.node_id != var.node_id and
                              min(var.char_end, param.char_end) <= other.char_start <= max(var.char_start, param.char_start))
                score, features = coefficient_score(var, param, segment, between)
                features["strength"] = strength(score)
                edges.append(EvidenceEdge(var.node_id, param.node_id, "candidate_coefficient_for", score,
                                          "interpretable_heuristic_v1", segment.text, features))
        directions = [n for n in members if n.label in {"CONST_DIR", "OBJ_DIR"}]
        for direction in directions:
            relation = "objective_scope_candidate" if direction.label == "OBJ_DIR" else "constraint_scope_candidate"
            edges.append(EvidenceEdge(direction.node_id, segment.segment_id, relation, 1.0,
                                      "deterministic_segmentation", segment.text, {"clause_id": segment.segment_id}))
            edges.append(EvidenceEdge(direction.node_id, segment.segment_id, "direction_of_clause", 1.0,
                                      "task1_entity_and_segmentation", segment.text, {}))
    return EvidenceGraph(problem.problem_id, nodes, edges, variables, unresolved, {
        "score_semantics": "heuristic confidence, not calibrated probability",
        "segments": [s.__dict__ for s in segments],
        "thresholds": {"strong": 0.75, "medium": 0.55},
        "canonical_node_provenance": "first exact document occurrence; order_mapping when no surface form occurs",
    })
