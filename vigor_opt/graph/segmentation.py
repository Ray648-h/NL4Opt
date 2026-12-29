from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Segment:
    segment_id: str
    text: str
    char_start: int
    char_end: int
    sentence_index: int


def segment_document(document: str) -> List[Segment]:
    """Deterministic punctuation segmentation preserving left-closed/right-open offsets."""
    segments: List[Segment] = []
    start = 0
    sentence = 0
    for i, char in enumerate(document):
        if char not in ".;:!?\n":
            continue
        end = i + 1
        left = start
        while left < end and document[left].isspace():
            left += 1
        if left < end:
            segments.append(Segment(f"clause_{len(segments)}", document[left:end], left, end, sentence))
        if char in ".!?\n":
            sentence += 1
        start = end
    left = start
    while left < len(document) and document[left].isspace():
        left += 1
    if left < len(document):
        segments.append(Segment(f"clause_{len(segments)}", document[left:], left, len(document), sentence))
    return segments


def containing_segment(start: int, end: int, segments: List[Segment]) -> Segment | None:
    return next((s for s in segments if s.char_start <= start and end <= s.char_end), None)
