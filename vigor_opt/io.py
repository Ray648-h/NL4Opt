from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping

from vigor_opt.schemas import Candidate, EntityMention, ProblemInput


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def load_problems(problem_path: str | Path, entity_path: str | Path | None = None) -> List[ProblemInput]:
    entity_map: Dict[str, List[Dict[str, Any]]] = {}
    if entity_path:
        for row in read_jsonl(entity_path):
            entity_map[row["problem_id"]] = row.get("entities", [])
    problems = []
    for raw in read_jsonl(problem_path):
        forbidden = ProblemInput.FORBIDDEN_FIELDS.intersection(raw)
        if forbidden:
            raise ValueError(f"gold declaration fields forbidden at inference: {sorted(forbidden)}")
        selected = {key: raw.get(key) for key in ProblemInput.ALLOWED_FIELDS}
        selected["entities"] = entity_map.get(raw["problem_id"], raw.get("entities", []))
        problems.append(ProblemInput.from_dict(selected))
    return problems


def load_candidates(path: str | Path) -> List[Candidate]:
    return [Candidate(**row) for row in read_jsonl(path)]
