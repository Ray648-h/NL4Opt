from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from vigor_opt.io import write_jsonl
from vigor_opt.phase8.task2_adapter import TRIGGER_LABELS
from vigor_opt.verification.xml_parser import CandidateXMLParseError, parse_candidate_xml


@dataclass(frozen=True)
class AggregationIssue:
    code: str
    message: str
    fatal: bool
    problem_id: str | None = None
    declaration_id: str | None = None
    record_index: int | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AggregationResult:
    envelopes: List[Dict[str, Any]] = field(default_factory=list)
    issues: List[AggregationIssue] = field(default_factory=list)
    rejected_problem_ids: List[str] = field(default_factory=list)
    # The v1 envelope schema deliberately has no order_mapping field. Preserve it
    # losslessly beside the envelopes for the official scorer and inference audit.
    order_mappings: Dict[str, Dict[str, int]] = field(default_factory=dict)
    input_problem_count: int = 0
    input_declaration_count: int = 0
    prediction_count: int = 0

    def metrics(self) -> Dict[str, Any]:
        valid_declarations = sum(len(row["declarations"]) for row in self.envelopes)
        fatal = sum(issue.fatal for issue in self.issues)
        by_code: Dict[str, int] = defaultdict(int)
        for issue in self.issues:
            by_code[issue.code] += 1
        return {
            "schema_version": "vigor-phase9-aggregation-metrics-v1",
            "input_problems": self.input_problem_count,
            "input_declarations": self.input_declaration_count,
            "prediction_records": self.prediction_count,
            "valid_envelopes": len(self.envelopes),
            "valid_declarations": valid_declarations,
            "rejected_problems": len(self.rejected_problem_ids),
            "fatal_issues": fatal,
            "issues_by_code": dict(sorted(by_code.items())),
            "order_mapping_problems": len(self.order_mappings),
        }


def _issue(issues: List[AggregationIssue], code: str, message: str, *, fatal: bool = True,
           problem_id: str | None = None, declaration_id: str | None = None,
           record_index: int | None = None) -> None:
    issues.append(AggregationIssue(code, message, fatal, problem_id, declaration_id, record_index))


def _candidate_from_prediction(row: Mapping[str, Any], index: int, issues: List[AggregationIssue],
                               problem_id: str, declaration_id: str) -> Dict[str, Any] | None:
    rank = row.get("rank", 0)
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
        _issue(issues, "invalid_rank", f"rank must be a non-negative integer, got {rank!r}",
               fatal=False, problem_id=problem_id, declaration_id=declaration_id, record_index=index)
        return None
    raw_xml = row.get("raw_xml")
    if not isinstance(raw_xml, str) or not raw_xml.strip():
        _issue(issues, "empty_xml", "prediction XML is empty",
               fatal=False, problem_id=problem_id, declaration_id=declaration_id, record_index=index)
        return None
    try:
        parse_candidate_xml(raw_xml)
    except CandidateXMLParseError as exc:
        _issue(issues, "invalid_xml", str(exc), fatal=False, problem_id=problem_id,
               declaration_id=declaration_id, record_index=index)
        return None
    mean_logprob = row.get("mean_logprob")
    if mean_logprob is not None and (not isinstance(mean_logprob, (int, float)) or
                                     isinstance(mean_logprob, bool) or not math.isfinite(mean_logprob)):
        _issue(issues, "invalid_mean_logprob", "mean_logprob must be finite or null",
               fatal=False, problem_id=problem_id, declaration_id=declaration_id, record_index=index)
        return None
    token_count = row.get("token_count", 0)
    if not isinstance(token_count, int) or isinstance(token_count, bool) or token_count < 0:
        _issue(issues, "invalid_token_count", "token_count must be a non-negative integer",
               fatal=False, problem_id=problem_id, declaration_id=declaration_id, record_index=index)
        return None
    return {"rank": rank, "raw_xml": raw_xml, "mean_logprob": mean_logprob,
            "token_count": token_count}


def aggregate_declaration_predictions(
    prediction_records: Sequence[Mapping[str, Any]],
    input_records: Sequence[Mapping[str, Any]],
) -> AggregationResult:
    """Aggregate flat declaration predictions into strict v1 problem envelopes.

    A problem is rejected as a whole when its identity, trigger coverage, mapping,
    candidate uniqueness, or XML validity is uncertain. Valid problems are still
    returned, while every rejection is represented by a structured issue.
    """
    result = AggregationResult(input_problem_count=len({str(x.get("problem_id")) for x in input_records
                                                        if x.get("problem_id")}),
                               input_declaration_count=len(input_records),
                               prediction_count=len(prediction_records))
    registry: Dict[Tuple[str, str], Dict[str, Any]] = {}
    declarations_by_problem: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    declaration_owners: Dict[str, set[str]] = defaultdict(set)
    fatal_problems: set[str] = set()

    for index, raw in enumerate(input_records):
        problem_id = str(raw.get("problem_id", ""))
        declaration_id = str(raw.get("declaration_id", ""))
        if not problem_id or not declaration_id:
            _issue(result.issues, "missing_identity", "input record requires problem_id and declaration_id",
                   problem_id=problem_id or None, declaration_id=declaration_id or None, record_index=index)
            if problem_id:
                fatal_problems.add(problem_id)
            continue
        key = (problem_id, declaration_id)
        if key in registry:
            _issue(result.issues, "duplicate_declaration_id", "duplicate input declaration_id within problem",
                   problem_id=problem_id, declaration_id=declaration_id, record_index=index)
            fatal_problems.add(problem_id)
            continue
        label = raw.get("trigger_label")
        if label not in TRIGGER_LABELS:
            _issue(result.issues, "unknown_trigger_label", f"unsupported trigger_label {label!r}",
                   problem_id=problem_id, declaration_id=declaration_id, record_index=index)
            fatal_problems.add(problem_id)
        for span_field in ("trigger_start", "trigger_end"):
            span_value = raw.get(span_field)
            if not isinstance(span_value, int) or isinstance(span_value, bool) or span_value < 0:
                _issue(result.issues, "invalid_trigger_span",
                       f"{span_field} must be a non-negative integer",
                       problem_id=problem_id, declaration_id=declaration_id, record_index=index)
                fatal_problems.add(problem_id)
        mapping = raw.get("order_mapping")
        if not isinstance(mapping, Mapping):
            _issue(result.issues, "missing_order_mapping", "input record has no order_mapping",
                   problem_id=problem_id, declaration_id=declaration_id, record_index=index)
            fatal_problems.add(problem_id)
        else:
            try:
                normalized_mapping = {str(k): int(v) for k, v in mapping.items()}
            except (TypeError, ValueError):
                _issue(result.issues, "invalid_order_mapping",
                       "order_mapping values must be integers", problem_id=problem_id,
                       declaration_id=declaration_id, record_index=index)
                fatal_problems.add(problem_id)
                normalized_mapping = {}
            previous = result.order_mappings.get(problem_id)
            if previous is not None and previous != normalized_mapping:
                _issue(result.issues, "order_mapping_conflict", "declarations disagree on order_mapping",
                       problem_id=problem_id, declaration_id=declaration_id, record_index=index)
                fatal_problems.add(problem_id)
            result.order_mappings[problem_id] = normalized_mapping
        normalized = {
            "problem_id": problem_id,
            "declaration_id": declaration_id,
            "trigger_label": label,
            "trigger_text": str(raw.get("trigger_text", "")),
            "trigger_start": raw.get("trigger_start"),
            "trigger_end": raw.get("trigger_end"),
        }
        registry[key] = normalized
        declarations_by_problem[problem_id].append(normalized)
        declaration_owners[declaration_id].add(problem_id)

    for declaration_id, owners in declaration_owners.items():
        if len(owners) > 1:
            for problem_id in owners:
                _issue(result.issues, "cross_problem_id_conflict",
                       f"declaration_id is shared by problems {sorted(owners)}",
                       problem_id=problem_id, declaration_id=declaration_id)
                fatal_problems.add(problem_id)

    for problem_id, declarations in declarations_by_problem.items():
        labels = {row["trigger_label"] for row in declarations}
        if "OBJ_DIR" not in labels:
            _issue(result.issues, "missing_objective", "problem has no objective trigger", problem_id=problem_id)
            fatal_problems.add(problem_id)
        if "CONST_DIR" not in labels:
            _issue(result.issues, "missing_constraint", "problem has no constraint trigger", problem_id=problem_id)
            fatal_problems.add(problem_id)

    candidates: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    seen_candidate_ranks: set[Tuple[str, str, int]] = set()
    for index, row in enumerate(prediction_records):
        problem_id = str(row.get("problem_id", ""))
        declaration_id = str(row.get("declaration_id", ""))
        key = (problem_id, declaration_id)
        if key not in registry:
            owners = declaration_owners.get(declaration_id, set())
            code = "cross_problem_id_conflict" if owners and problem_id not in owners else "unmatched_prediction"
            _issue(result.issues, code, "prediction cannot be matched to an input declaration",
                   problem_id=problem_id or None, declaration_id=declaration_id or None, record_index=index)
            if problem_id:
                fatal_problems.add(problem_id)
            fatal_problems.update(owners)
            continue
        expected = registry[key]
        if "order_mapping" in row:
            prediction_mapping = row["order_mapping"]
            try:
                normalized_prediction_mapping = ({str(k): int(v) for k, v in prediction_mapping.items()}
                                                 if isinstance(prediction_mapping, Mapping) else None)
            except (TypeError, ValueError):
                normalized_prediction_mapping = None
            if normalized_prediction_mapping != result.order_mappings.get(problem_id):
                _issue(result.issues, "order_mapping_conflict", "prediction order_mapping disagrees with input",
                       problem_id=problem_id, declaration_id=declaration_id, record_index=index)
                fatal_problems.add(problem_id)
        for field in ("trigger_label", "trigger_text", "trigger_start", "trigger_end"):
            if field in row and row[field] != expected[field]:
                _issue(result.issues, "metadata_mismatch", f"prediction {field} disagrees with input",
                       problem_id=problem_id, declaration_id=declaration_id, record_index=index)
                fatal_problems.add(problem_id)
        candidate = _candidate_from_prediction(row, index, result.issues, problem_id, declaration_id)
        if candidate is None:
            continue
        rank_key = (problem_id, declaration_id, candidate["rank"])
        if rank_key in seen_candidate_ranks:
            _issue(result.issues, "duplicate_declaration_id",
                   "duplicate prediction for declaration_id and rank",
                   problem_id=problem_id, declaration_id=declaration_id, record_index=index)
            fatal_problems.add(problem_id)
            continue
        seen_candidate_ranks.add(rank_key)
        candidates[key].append(candidate)

    for (problem_id, declaration_id) in registry:
        if not candidates[(problem_id, declaration_id)]:
            _issue(result.issues, "missing_prediction", "declaration has no valid prediction",
                   problem_id=problem_id, declaration_id=declaration_id)
            fatal_problems.add(problem_id)

    for problem_id, declarations in declarations_by_problem.items():
        if problem_id in fatal_problems:
            continue
        envelope_declarations = []
        for declaration in declarations:
            did = declaration["declaration_id"]
            item = {k: declaration[k] for k in ("declaration_id", "trigger_label", "trigger_text")}
            for optional in ("trigger_start", "trigger_end"):
                value = declaration[optional]
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    item[optional] = value
            item["candidates"] = sorted(candidates[(problem_id, did)], key=lambda x: x["rank"])
            envelope_declarations.append(item)
        result.envelopes.append({"schema_version": "vigor-candidates-v1",
                                 "problem_id": problem_id,
                                 "declarations": envelope_declarations})

    result.rejected_problem_ids = sorted(fatal_problems)
    return result


def write_aggregation_outputs(result: AggregationResult, envelope_path: str | Path,
                              metrics_path: str | Path, errors_path: str | Path) -> None:
    write_jsonl(envelope_path, result.envelopes)
    metrics_target = Path(metrics_path)
    metrics_target.parent.mkdir(parents=True, exist_ok=True)
    metrics_target.write_text(json.dumps(result.metrics(), indent=2, ensure_ascii=False), encoding="utf-8")
    write_jsonl(errors_path, (issue.to_dict() for issue in result.issues))
