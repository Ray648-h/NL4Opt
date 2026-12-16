"""V1 variable-domain extension: render + parse the (extended) NL4Opt
declaration XML without the heavy parser stack (bs4 / lxml / word2number).

This is a *stdlib-only* mirror of ``teamlong/parsers.py`` semantics, kept here
so the industrial samples can be validated on any machine.  It only handles the
subset of the format the samples use: linear objectives, linear / sum /
upperbound / lowerbound constraints, and the new variable-domain declarations.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

from industrial_adapter import GT, LT, VAR_TYPE_TOKENS, LinearProblem, _num

# constraint-type token -> short name (inverse of parsing_utils/constants.TYPE_DICT)
_TYPE_TOKEN_TO_NAME = {
    "[SUM_CONSTRAINT]": "sum",
    "[UPPER_BOUND]": "upperbound",
    "[LOWER_BOUND]": "lowerbound",
    "[LINEAR_CONSTRAINT]": "linear",
    "[RATIO_CONSTRAINT]": "ratio",
    "[XBY_CONSTRAINT]": "xby",
    "[XY_CONSTRAINT]": "xy",
}
_NAME_TO_TYPE_TOKEN = {v: k for k, v in _TYPE_TOKEN_TO_NAME.items()}


def _tag(token: str, value: str) -> str:
    return f"<{token}> {str(value).strip()} </{token}>"


def render_xml(problem: LinearProblem) -> str:
    """Render a :class:`LinearProblem` as a single declaration sequence.

    Layout mirrors ``teamlong/utils.format_typed_mention`` so the round-trip
    through ``teamlong/parsers.ModelOutputXMLParser`` is faithful.
    """
    parts: list[str] = []

    # objective declaration
    o = problem.objective
    parts.append("<DECLARATION>")
    parts.append(_tag("OBJ_DIR", o.direction))
    parts.append(_tag("OBJ_NAME", o.name))
    parts.append(" [is] ")
    for v in problem.variables:
        parts.append(_tag("VAR", v) + " [TIMES] " + _tag("PARAM", _num(o.terms.get(v, 1.0))))
    parts.append("</DECLARATION>")

    # constraint declarations
    for c in problem.constraints:
        parts.append("<DECLARATION>")
        parts.append(_tag("CONST_DIR", c.direction))
        parts.append(_tag("OPERATOR", c.operator))
        parts.append(_tag("LIMIT", _num(c.limit)))
        parts.append(_tag("CONST_TYPE", _NAME_TO_TYPE_TOKEN[c.type]))
        if c.type == "linear":
            parts.append(" [is] ")
            for v in problem.variables:
                parts.append(_tag("VAR", v) + " [TIMES] " + _tag("PARAM", _num(c.terms.get(v, 0.0))))
        elif c.type in ("upperbound", "lowerbound", "ratio"):
            parts.append(" [for] ")
            parts.append(_tag("VAR", c.var))
        # 'sum' has no var/param children
        parts.append("</DECLARATION>")

    # variable-domain declarations (the V1 extension)
    for v in problem.variables:
        parts.append("<DECLARATION>")
        parts.append(_tag("VAR", v))
        parts.append(_tag("VAR_TYPE", VAR_TYPE_TOKENS[problem.var_types.get(v, "continuous")]))
        parts.append("</DECLARATION>")

    return "".join(parts)


def _child_text(decl: ET.Element, tag: str) -> str:
    el = decl.find(tag)
    return (el.text or "").strip() if el is not None else ""


def _norm_var_type(x: str) -> str:
    return x.replace("[", "").replace("]", "").strip().lower()


def parse_xml(xml_str: str, variables: list[str]) -> dict[str, Any]:
    """Parse a rendered declaration sequence into a canonical dict.

    The canonical dict has the same shape as the JSONL content produced by
    ``industrial_adapter.spec_to_jsonl``, so the two paths can be compared.
    """
    root = ET.fromstring("<s>" + xml_str + "</s>")
    declarations = list(root.iter("DECLARATION"))

    objective: dict[str, Any] | None = None
    constraints: list[dict[str, Any]] = []
    var_types: dict[str, str] = {}

    for decl in declarations:
        if decl.find("OBJ_DIR") is not None:
            terms: dict[str, str] = {}
            current_var = None
            for child in decl:
                if child.tag == "VAR":
                    current_var = (child.text or "").strip()
                elif child.tag == "PARAM" and current_var is not None:
                    terms[current_var] = (child.text or "").strip()
                    current_var = None
            objective = {
                "type": "objective",
                "name": _child_text(decl, "OBJ_NAME"),
                "direction": _child_text(decl, "OBJ_DIR"),
                "terms": terms,
            }
        elif decl.find("CONST_DIR") is not None:
            ctype = _TYPE_TOKEN_TO_NAME.get(_child_text(decl, "CONST_TYPE"), "linear")
            terms: dict[str, str] = {}
            current_var = None
            for child in decl:
                if child.tag == "VAR":
                    current_var = (child.text or "").strip()
                elif child.tag == "PARAM" and current_var is not None:
                    terms[current_var] = (child.text or "").strip()
                    current_var = None
            constraint: dict[str, Any] = {
                "type": ctype,
                "operator": _child_text(decl, "OPERATOR"),
                "limit": _child_text(decl, "LIMIT"),
                "direction": _child_text(decl, "CONST_DIR"),
                "terms": terms,
            }
            constraints.append(constraint)
        elif decl.find("VAR_TYPE") is not None:
            var_types[_child_text(decl, "VAR")] = _norm_var_type(_child_text(decl, "VAR_TYPE"))

    return {
        "variables": variables,
        "objective": objective,
        "constraints": constraints,
        "var_types": var_types,
    }


def parse_jsonl_content(content: dict) -> dict[str, Any]:
    """Extract the canonical form from a JSONL content dict (the path the
    training/eval pipeline actually uses)."""
    obj = content["obj_declaration"]
    return {
        "variables": content["vars"],
        "objective": {
            "type": "objective",
            "name": obj["name"],
            "direction": obj["direction"],
            "terms": obj["terms"],
        },
        "constraints": [
            {
                "type": c["type"],
                "operator": c["operator"],
                "limit": str(c["limit"]),
                "direction": c.get("direction", ""),
                "terms": c.get("terms", {}),
            }
            for c in content["const_declarations"]
        ],
        "var_types": content.get("var_types", {}),
    }
