"""Auditable alignment between Task 1 CoNLL documents and generation JSONL."""

from __future__ import annotations

import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


ZERO_WIDTH = str.maketrans("", "", "\u200b\u200c\u200d\ufeff")


def normalize_token(value: str) -> str:
    return unicodedata.normalize("NFKC", value).translate(ZERO_WIDTH)


def read_conll_documents(path: str | Path) -> List[List[str]]:
    documents: List[List[str]] = []
    current: List[str] = []
    with open(path, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line.strip() or line.startswith("-DOCSTART-"):
                if current:
                    documents.append(current)
                    current = []
                continue
            current.append(line.split("\t", 1)[0])
    if current:
        documents.append(current)
    return documents


def read_generation_jsonl(path: str | Path) -> List[tuple[str, Dict[str, Any]]]:
    rows: List[tuple[str, Dict[str, Any]]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            if len(raw) != 1:
                raise ValueError("each generation JSONL row must contain one problem")
            problem_id, content = next(iter(raw.items()))
            rows.append((str(problem_id), content))
    return rows


def token_key(tokens: Sequence[str]) -> tuple[str, ...]:
    # Generation JSON contains a small number of explicit whitespace tokens.
    # The official CoNLL reader drops them because a whitespace-only field cannot
    # be represented as its first column. They are therefore excluded from the
    # cross-task identity key, matching the published MLPgroup adapter.
    return tuple(normalize_token(token) for token in tokens if normalize_token(token).strip())


def audit_alignment(
    conll_documents: Sequence[Sequence[str]],
    generation_rows: Sequence[tuple[str, Mapping[str, Any]]],
) -> Dict[str, Any]:
    candidates: Dict[tuple[str, ...], List[int]] = defaultdict(list)
    for index, tokens in enumerate(conll_documents):
        candidates[token_key(tokens)].append(index)

    mappings: List[Dict[str, Any]] = []
    matched_conll: set[int] = set()
    for problem_id, content in generation_rows:
        generation_tokens = [token["text"] for token in content["tokens"]]
        matches = candidates.get(token_key(generation_tokens), [])
        status = "matched" if len(matches) == 1 else ("missing" if not matches else "ambiguous")
        conll_index = matches[0] if len(matches) == 1 else None
        if conll_index is not None:
            matched_conll.add(conll_index)
        mappings.append(
            {
                "problem_id": problem_id,
                "status": status,
                "conll_index": conll_index,
                "candidate_indices": matches,
                "token_count": len(generation_tokens),
            }
        )

    status_counts = defaultdict(int)
    for row in mappings:
        status_counts[row["status"]] += 1
    return {
        "generation_count": len(generation_rows),
        "conll_count": len(conll_documents),
        "status_counts": dict(sorted(status_counts.items())),
        "alignment_rate": status_counts["matched"] / max(1, len(generation_rows)),
        "unmatched_conll_indices": sorted(set(range(len(conll_documents))) - matched_conll),
        "mappings": mappings,
    }
