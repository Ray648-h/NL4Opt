from __future__ import annotations

from typing import Mapping, Optional

from vigor_opt.schemas import Candidate, EvidenceGraph, ProblemInput, ValidationResult
from .direction import DEFAULT_LEXICON, validate_direction
from .grounding import validate_grounding
from .schema_validator import validate_schema
from .xml_parser import CandidateXMLParseError, parse_candidate_xml


def validate_candidate(candidate: Candidate, problem: ProblemInput, graph: EvidenceGraph,
                       lexicon: Optional[Mapping[str, str]] = None) -> ValidationResult:
    try:
        parsed = parse_candidate_xml(candidate.raw_xml)
    except CandidateXMLParseError as exc:
        return ValidationResult(False, False, False, 0.0, True, [str(exc)], None,
                                {"grounding": 0.0, "relation": 0.0, "direction": 0.0, "ambiguity": 1.0})
    schema_valid, schema_hard, schema_issues, parsed = validate_schema(parsed, candidate.trigger_label)
    grounding_valid, grounding_hard, grounding_issues, parts = validate_grounding(parsed, problem, graph)
    direction_score, direction_issues = validate_direction(parsed, lexicon or DEFAULT_LEXICON)
    grounding = (parts["variable_grounding"] + parts["entity_grounding"]) / 2
    evidence = max(0.0, min(1.0, 0.55 * grounding + 0.35 * parts["relation_support"] + 0.10 * direction_score))
    return ValidationResult(True, schema_valid, grounding_valid, evidence,
                            schema_hard or grounding_hard,
                            schema_issues + grounding_issues + direction_issues, parsed, {
                                "grounding": grounding, "relation": parts["relation_support"],
                                "direction": direction_score, "ambiguity": parts["ambiguity"],
                            })
