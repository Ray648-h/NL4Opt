from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence

from vigor_opt.schemas import EntityMention, ProblemInput

INFERENCE_FIELDS = frozenset({
    "document", "vars", "var_mentions", "var_mention_to_first_var",
    "first_var_to_mentions", "order_mapping", "tokens", "spans",
})
GOLD_FIELDS = frozenset({"obj_declaration", "const_declarations"})


@dataclass(frozen=True)
class OfficialExample:
    problem_id: str
    split: str
    inference: Dict[str, Any]
    ground_truth: Dict[str, Any]

    def to_problem_input(self, spans: Sequence[Mapping[str, Any]] | None = None,
                         source: str = "gold") -> ProblemInput:
        selected_spans = list(self.inference.get("spans", [])) if spans is None else list(spans)
        entities = []
        for index, span in enumerate(selected_spans):
            # Official spaCy token_end is inclusive; VIGOR internal token_end is exclusive.
            char_start, char_end = int(span["start"]), int(span["end"])
            text = str(span.get("text", self.inference["document"][char_start:char_end]))
            entities.append(EntityMention(
                mention_id=f"{self.problem_id}:span:{index}",
                text=text, label=str(span["label"]),
                char_start=char_start, char_end=char_end,
                token_start=int(span["token_start"]), token_end=int(span["token_end"]) + 1,
                confidence=span.get("confidence"), source=source,
                canonical_var_id=span.get("canonical_var_id"),
            ))
        tokens = [t["text"] if isinstance(t, Mapping) else str(t) for t in self.inference.get("tokens", [])]
        return ProblemInput(
            problem_id=self.problem_id,
            document=self.inference["document"],
            tokens=tokens,
            vars=list(self.inference.get("vars", [])),
            var_mentions=list(self.inference.get("var_mentions", [])),
            var_mention_to_first_var=dict(self.inference.get("var_mention_to_first_var", {})),
            first_var_to_mentions={k: list(v) for k, v in self.inference.get("first_var_to_mentions", {}).items()},
            order_mapping={k: int(v) for k, v in self.inference.get("order_mapping", {}).items()},
            entities=entities,
        )


def iter_official_examples(path: str | Path, split: str) -> Iterator[OfficialExample]:
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if len(row) != 1:
                raise ValueError(f"{path}:{line_number}: expected one problem per row")
            problem_id, content = next(iter(row.items()))
            missing = {"document", "order_mapping", "spans"} - set(content)
            if missing:
                raise ValueError(f"{path}:{line_number}: missing {sorted(missing)}")
            inference = {key: content[key] for key in INFERENCE_FIELDS if key in content}
            ground_truth = {key: content[key] for key in GOLD_FIELDS if key in content}
            if set(inference).intersection(GOLD_FIELDS):
                raise AssertionError("gold leakage into inference channel")
            yield OfficialExample(str(problem_id), split, inference, ground_truth)


def spans_from_entities(entities: Sequence[EntityMention]) -> List[Dict[str, Any]]:
    """Convert VIGOR exclusive token spans back to official inclusive spaCy spans."""
    result = []
    for entity in entities:
        item = {
            "text": entity.text, "start": entity.char_start, "end": entity.char_end,
            "token_start": entity.token_start, "token_end": entity.token_end - 1,
            "type": "span", "label": entity.label,
        }
        if entity.confidence is not None:
            item["confidence"] = entity.confidence
        result.append(item)
    return result
