from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional


def _span(start: int, end: int, name: str) -> None:
    if start < 0 or end < start:
        raise ValueError(f"invalid {name} span [{start}, {end})")


@dataclass
class EntityMention:
    mention_id: str
    text: str
    label: str
    char_start: int
    char_end: int
    token_start: int
    token_end: int
    confidence: Optional[float] = None
    source: str = "task1_pred"
    canonical_var_id: Optional[str] = None

    def __post_init__(self) -> None:
        _span(self.char_start, self.char_end, "character")
        _span(self.token_start, self.token_end, "token")
        if self.source not in {"task1_pred", "gold"}:
            raise ValueError("source must be task1_pred or gold")
        if self.confidence is not None and not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")


@dataclass
class CanonicalVariable:
    variable_id: str
    canonical_name: str
    index: int
    aliases: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.variable_id != f"var_{self.index}":
            raise ValueError("variable_id must agree with index")


@dataclass
class ProblemInput:
    problem_id: str
    document: str
    tokens: List[str]
    vars: List[str]
    var_mentions: List[str]
    var_mention_to_first_var: Dict[str, str]
    first_var_to_mentions: Dict[str, List[str]]
    order_mapping: Dict[str, int]
    entities: List[EntityMention]

    # Deliberately excludes gold declaration fields. This is the inference whitelist.
    ALLOWED_FIELDS = frozenset({
        "problem_id", "document", "tokens", "vars", "var_mentions",
        "var_mention_to_first_var", "first_var_to_mentions", "order_mapping", "entities",
    })
    FORBIDDEN_FIELDS = frozenset({"obj_declaration", "const_declarations"})

    def __post_init__(self) -> None:
        # Official order_mapping contains aliases that legitimately share an index.
        indices = sorted(set(self.order_mapping.values()))
        if indices and indices != list(range(len(indices))):
            raise ValueError("order_mapping indices must be contiguous from zero")
        if any(e.char_end > len(self.document) for e in self.entities):
            raise ValueError("entity character span exceeds document")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, strict: bool = True) -> "ProblemInput":
        forbidden = cls.FORBIDDEN_FIELDS.intersection(raw)
        if forbidden:
            raise ValueError(f"gold declaration fields forbidden at inference: {sorted(forbidden)}")
        unknown = set(raw) - cls.ALLOWED_FIELDS
        if strict and unknown:
            raise ValueError(f"unknown ProblemInput fields: {sorted(unknown)}")
        data = {key: raw.get(key) for key in cls.ALLOWED_FIELDS}
        data["tokens"] = list(data["tokens"] or [])
        data["vars"] = list(data["vars"] or [])
        data["var_mentions"] = list(data["var_mentions"] or [])
        data["var_mention_to_first_var"] = dict(data["var_mention_to_first_var"] or {})
        data["first_var_to_mentions"] = {
            str(k): list(v) for k, v in (data["first_var_to_mentions"] or {}).items()
        }
        data["order_mapping"] = {str(k): int(v) for k, v in (data["order_mapping"] or {}).items()}
        data["entities"] = [e if isinstance(e, EntityMention) else EntityMention(**e) for e in (data["entities"] or [])]
        return cls(**data)


@dataclass
class EvidenceNode:
    node_id: str
    node_type: str
    text: str
    label: str
    char_start: int
    char_end: int
    canonical_var_id: Optional[str] = None
    confidence: Optional[float] = None

    def __post_init__(self) -> None:
        _span(self.char_start, self.char_end, "character")


@dataclass
class EvidenceEdge:
    source_id: str
    target_id: str
    relation: str
    score: float
    provenance: str
    evidence_text: str
    features: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 <= self.score <= 1:
            raise ValueError("edge score must be in [0,1]")
        if not self.provenance:
            raise ValueError("edge provenance is required")


@dataclass
class EvidenceGraph:
    problem_id: str
    nodes: List[EvidenceNode]
    edges: List[EvidenceEdge]
    variables: List[CanonicalVariable]
    unresolved_mentions: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EvidenceGraph":
        return cls(
            problem_id=raw["problem_id"],
            nodes=[EvidenceNode(**n) for n in raw.get("nodes", [])],
            edges=[EvidenceEdge(**e) for e in raw.get("edges", [])],
            variables=[CanonicalVariable(**v) for v in raw.get("variables", [])],
            unresolved_mentions=list(raw.get("unresolved_mentions", [])),
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass
class Candidate:
    problem_id: str
    declaration_id: str
    trigger_label: str
    trigger_text: str
    rank: int
    raw_xml: str
    mean_logprob: Optional[float] = None
    token_count: int = 0

    def __post_init__(self) -> None:
        if self.rank < 1 or self.token_count < 0:
            raise ValueError("rank must be >=1 and token_count >=0")


@dataclass
class ValidationResult:
    parse_valid: bool
    schema_valid: bool
    grounding_valid: bool
    evidence_score: float
    hard_fail: bool
    issues: List[str]
    parsed_declaration: Optional[Dict[str, Any]] = None
    components: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 <= self.evidence_score <= 1:
            raise ValueError("evidence_score must be in [0,1]")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def to_dict(value: Any) -> Dict[str, Any]:
    return asdict(value)
