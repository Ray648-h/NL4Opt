from __future__ import annotations

from typing import Dict, Tuple

from vigor_opt.schemas import EvidenceNode
from .segmentation import Segment

RELATION_CUES = {"earn", "earns", "cost", "costs", "produce", "produces", "consume", "consumes",
                 "use", "uses", "require", "requires", "need", "needs", "take", "takes",
                 "generate", "generates", "yield", "yields", "per", "each", "for every"}


def coefficient_score(var: EvidenceNode, param: EvidenceNode, clause: Segment | None,
                      competing_variables: int) -> Tuple[float, Dict[str, float | bool]]:
    same_clause = bool(clause and clause.char_start <= var.char_start and param.char_end <= clause.char_end)
    same_sentence = same_clause  # clause boundaries are a conservative sentence proxy.
    text = clause.text.casefold() if clause else ""
    cue = any(cue in text for cue in RELATION_CUES)
    distance = abs((var.char_start + var.char_end) / 2 - (param.char_start + param.char_end) / 2)
    distance_score = max(0.0, 1.0 - distance / max(1, len(text) if text else 100))
    no_intervening = competing_variables == 0
    score = (0.20 * same_sentence + 0.20 * same_clause + 0.25 * cue +
             0.20 * distance_score + 0.15 * no_intervening)
    penalty = min(0.25, 0.10 * competing_variables)
    score = max(0.0, min(1.0, score - penalty))
    return score, {
        "same_sentence": same_sentence, "same_clause": same_clause, "relation_verb_cue": cue,
        "distance_score": round(distance_score, 6), "no_intervening_variable": no_intervening,
        "competing_variable_penalty": penalty,
    }


def strength(score: float, strong: float = 0.75, medium: float = 0.55) -> str:
    return "strong" if score >= strong else "medium" if score >= medium else "weak"
