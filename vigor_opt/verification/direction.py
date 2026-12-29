from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

DEFAULT_LEXICON = {
    "at most": "LESS_OR_EQUAL", "no more than": "LESS_OR_EQUAL", "maximum": "LESS_OR_EQUAL",
    "at least": "GREATER_OR_EQUAL", "no less than": "GREATER_OR_EQUAL", "minimum": "GREATER_OR_EQUAL",
    "maximize": "MAXIMIZE", "maximise": "MAXIMIZE", "minimize": "MINIMIZE", "minimise": "MINIMIZE",
}


def save_lexicon(lexicon: Mapping[str, str], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(dict(lexicon), indent=2, ensure_ascii=False), encoding="utf-8")


def load_lexicon(path: str | Path | None = None) -> Dict[str, str]:
    if path is None:
        return dict(DEFAULT_LEXICON)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_direction(parsed: Dict[str, Any], lexicon: Mapping[str, str]) -> Tuple[float, List[str]]:
    fields = parsed["fields"]
    phrases = fields["CONST_DIR"] + fields["OBJ_DIR"]
    expected = []
    for phrase in phrases:
        folded = phrase.casefold()
        expected.extend(value for cue, value in lexicon.items() if cue.casefold() in folded)
    actual = fields["OPERATOR"] + [x.upper() for x in fields["OBJ_DIR"] if x.upper() in {"MAXIMIZE", "MINIMIZE"}]
    if not expected:
        return 0.5, ["direction unknown"] if phrases else []
    if any(item in actual for item in expected):
        return 1.0, []
    return 0.0, [f"direction conflict: expected {expected}, got {actual}"]
