from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from vigor_opt.schemas import CanonicalVariable, ProblemInput


def normalize_name(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def canonical_variables(problem: ProblemInput) -> List[CanonicalVariable]:
    by_index = []
    for index in sorted(set(problem.order_mapping.values())):
        canonical = next((name for name in problem.vars if problem.order_mapping.get(name) == index), None)
        if canonical is None:
            canonical = next(name for name, mapped_index in problem.order_mapping.items() if mapped_index == index)
        by_index.append((canonical, index))
    result = []
    for name, index in by_index:
        aliases = list(problem.first_var_to_mentions.get(name, []))
        aliases.extend(k for k, v in problem.var_mention_to_first_var.items() if v == name)
        aliases.extend(k for k, v in problem.order_mapping.items() if v == index and k != name)
        result.append(CanonicalVariable(f"var_{index}", name, index, list(dict.fromkeys(aliases))))
    return result


def resolve_variable(text: str, problem: ProblemInput) -> Tuple[Optional[str], str]:
    if text in problem.order_mapping:
        return f"var_{problem.order_mapping[text]}", "exact_order_mapping"
    first = problem.var_mention_to_first_var.get(text)
    if first in problem.order_mapping:
        return f"var_{problem.order_mapping[first]}", "var_mention_to_first_var"
    for root, mentions in problem.first_var_to_mentions.items():
        if text in mentions and root in problem.order_mapping:
            return f"var_{problem.order_mapping[root]}", "first_var_to_mentions"
    norm = normalize_name(text)
    matches: Dict[str, str] = {}
    for var in canonical_variables(problem):
        for alias in [var.canonical_name, *var.aliases]:
            if normalize_name(alias) == norm:
                matches[var.variable_id] = alias
    if len(matches) == 1:
        return next(iter(matches)), "unique_normalized"
    return None, "unresolved"
