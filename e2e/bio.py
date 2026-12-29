"""Convert token-level BIO predictions to official NL4Opt span records."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple


ENTITY_LABELS = {"VAR", "PARAM", "LIMIT", "OBJ_DIR", "CONST_DIR", "OBJ_NAME"}


def _parse_tag(tag: str) -> Tuple[str, str | None]:
    if tag == "O":
        return "O", None
    if "-" not in tag:
        raise ValueError(f"invalid BIO tag: {tag!r}")
    prefix, label = tag.split("-", 1)
    if prefix not in {"B", "I"} or label not in ENTITY_LABELS:
        raise ValueError(f"invalid BIO tag: {tag!r}")
    return prefix, label


def _validate_tokens(document: str, tokens: Sequence[Mapping[str, Any]]) -> None:
    expected_ids = list(range(len(tokens)))
    observed_ids = [int(token["id"]) for token in tokens]
    if observed_ids != expected_ids:
        raise ValueError("token ids must be contiguous and zero based")
    for token in tokens:
        start, end = int(token["start"]), int(token["end"])
        if not 0 <= start <= end <= len(document):
            raise ValueError(f"invalid token offsets: {start}:{end}")
        if document[start:end] != token["text"]:
            raise ValueError(
                f"token offset mismatch at id={token['id']}: "
                f"{document[start:end]!r} != {token['text']!r}"
            )


def bio_tags_to_spans(
    document: str,
    tokens: Sequence[Mapping[str, Any]],
    bio_tags: Sequence[str],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return official half-open character spans and deterministic BIO repairs.

    An ``I-X`` tag that cannot continue the previous entity is treated as ``B-X``.
    The repair is recorded rather than silently changing the sequence.
    """

    _validate_tokens(document, tokens)
    if len(tokens) != len(bio_tags):
        raise ValueError(f"token/tag length mismatch: {len(tokens)} != {len(bio_tags)}")

    spans: List[Dict[str, Any]] = []
    repairs: List[Dict[str, Any]] = []
    active_label: str | None = None
    active_start: int | None = None

    def close(end_token_exclusive: int) -> None:
        nonlocal active_label, active_start
        if active_label is None or active_start is None:
            return
        first = tokens[active_start]
        last = tokens[end_token_exclusive - 1]
        char_start, char_end = int(first["start"]), int(last["end"])
        text = document[char_start:char_end]
        spans.append(
            {
                "text": text,
                "start": char_start,
                "token_start": active_start,
                "token_end": end_token_exclusive - 1,
                "end": char_end,
                "type": "span",
                "label": active_label,
                "confidence": None,
                "source": "task1_pred",
            }
        )
        active_label, active_start = None, None

    for index, raw_tag in enumerate(bio_tags):
        prefix, label = _parse_tag(raw_tag)
        if prefix == "O":
            close(index)
            continue
        if prefix == "B":
            close(index)
            active_label, active_start = label, index
            continue
        if active_label != label:
            close(index)
            repairs.append(
                {
                    "token_id": index,
                    "original_tag": raw_tag,
                    "repaired_tag": f"B-{label}",
                    "reason": "I tag cannot continue the previous entity",
                }
            )
            active_label, active_start = label, index

    close(len(tokens))
    for span in spans:
        if document[span["start"] : span["end"]] != span["text"]:
            raise AssertionError("constructed span failed round-trip validation")
    return spans, repairs
