from __future__ import annotations

import re
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

TYPE_MARKERS = {
    "[SUM_CONSTRAINT]": "sum", "[UPPER_BOUND]": "upperbound",
    "[LOWER_BOUND]": "lowerbound", "[LINEAR_CONSTRAINT]": "linear",
    "[RATIO_CONSTRAINT]": "ratio", "[XBY_CONSTRAINT]": "xby",
    "[XY_CONSTRAINT]": "xy",
}
VALID_TYPES = {"objective", *TYPE_MARKERS.values()}
VALID_OPERATORS = {"LESS_OR_EQUAL", "GREATER_OR_EQUAL"}

NUMBER_WORDS = {"half": 0.5, "third": 1 / 3, "one third": 1 / 3,
                "one fourth": 0.25, "twice": 2.0, "thrice": 3.0}


def parse_number(text: str) -> Optional[float]:
    value = " ".join(text.strip().casefold().split())
    if value in NUMBER_WORDS:
        return NUMBER_WORDS[value]
    percent = value.endswith("%")
    cleaned = re.sub(r"^[\$£€¥]\s*", "", value).replace(",", "")
    if percent:
        cleaned = cleaned[:-1].strip()
    try:
        number = float(Fraction(cleaned)) if "/" in cleaned else float(cleaned)
    except (ValueError, ZeroDivisionError):
        return None
    return number / 100 if percent else number


def declaration_type(parsed: Dict[str, Any], trigger_label: str = "") -> Optional[str]:
    fields = parsed["fields"]
    if fields["OBJ_DIR"] or fields["OBJ_NAME"] or trigger_label.casefold() == "objective":
        return "objective"
    values = fields["CONST_TYPE"]
    for value in values:
        marker = value.strip().upper()
        if marker in TYPE_MARKERS:
            return TYPE_MARKERS[marker]
        normalized = marker.casefold().replace("_", "").replace(" ", "")
        if normalized in VALID_TYPES:
            return normalized
    trigger = trigger_label.casefold().replace("_", "").replace(" ", "")
    return trigger if trigger in VALID_TYPES else None


def _pairs_in_order(parsed: Dict[str, Any]) -> List[Tuple[str, Optional[str]]]:
    pairs: List[Tuple[str, Optional[str]]] = []
    for item in parsed["ordered_fields"]:
        if item["tag"] == "VAR":
            pairs.append((item["text"], None))
        elif item["tag"] == "PARAM" and pairs and pairs[-1][1] is None:
            pairs[-1] = (pairs[-1][0], item["text"])
    return pairs


def validate_schema(parsed: Dict[str, Any], trigger_label: str = "") -> Tuple[bool, bool, List[str], Dict[str, Any]]:
    fields = parsed["fields"]
    kind = declaration_type(parsed, trigger_label)
    issues: List[str] = []
    hard = False
    if kind is None:
        return False, True, ["unknown declaration type"], {**parsed, "declaration_type": None}
    required = {
        "objective": ["OBJ_DIR", "OBJ_NAME", "VAR", "PARAM"],
        "sum": ["CONST_DIR", "OPERATOR", "LIMIT", "CONST_TYPE"],
        "upperbound": ["CONST_DIR", "OPERATOR", "LIMIT", "VAR"],
        "lowerbound": ["CONST_DIR", "OPERATOR", "LIMIT", "VAR"],
        "linear": ["CONST_DIR", "OPERATOR", "LIMIT", "VAR", "PARAM"],
        "ratio": ["CONST_DIR", "OPERATOR", "LIMIT", "VAR"],
        "xby": ["CONST_DIR", "OPERATOR", "VAR"],
        "xy": ["CONST_DIR", "OPERATOR", "VAR"],
    }[kind]
    for tag in required:
        if not fields[tag]:
            issues.append(f"missing required field {tag}")
            hard = True
    if fields["OPERATOR"] and any(op not in VALID_OPERATORS for op in fields["OPERATOR"]):
        issues.append("illegal OPERATOR")
        hard = True
    counts = {tag: len(fields[tag]) for tag in fields}
    expected_vars = {"upperbound": 1, "lowerbound": 1, "ratio": 1, "xby": 2, "xy": 2}
    if kind in expected_vars and counts["VAR"] != expected_vars[kind]:
        issues.append(f"{kind} requires exactly {expected_vars[kind]} VAR")
        hard = True
    pairs = _pairs_in_order(parsed)
    if kind in {"objective", "linear"} and (not pairs or any(param is None for _, param in pairs)):
        issues.append(f"{kind} requires ordered VAR-PARAM terms")
        hard = True
    if kind == "xby" and (len(pairs) != 2 or pairs[0][1] is None or pairs[1][1] is not None):
        issues.append("xby requires PARAM for first VAR only")
        hard = True
    numeric = {}
    for tag in ("PARAM", "LIMIT"):
        numeric[tag] = [parse_number(value) for value in fields[tag]]
        if any(value is None for value in numeric[tag]):
            issues.append(f"unparseable required numeric {tag}")
            hard = True
    enriched = {**parsed, "declaration_type": kind, "var_param_pairs": pairs, "numeric": numeric}
    return not hard, hard, issues, enriched
