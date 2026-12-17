"""Unified intermediate representation (IR) for optimization problems.

Parses a MIPLIB-NL instance (`instance.json` + optional `model.md`) into a
:class:`ProblemIR` that the filter and adapter then consume.

Parsing is deliberately *heuristic*: ``model.md`` is semi-structured markdown,
not a machine format, so variable kinds / constraint structure are detected by
keyword and regex rather than guaranteed.  Every detected feature is stored as
a flag so the downstream filter can state *why* an instance is (or is not)
expressible in the NL4Opt declaration format, instead of silently guessing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# --------------------------------------------------------------------------- #
# IR dataclasses
# --------------------------------------------------------------------------- #


@dataclass
class Variable:
    name: str
    kind: str = "unknown"          # continuous | integer | binary | unknown
    index: Optional[str] = None    # index-set expression, e.g. "j \\in P"
    raw: str = ""                  # source bullet, for auditing


@dataclass
class Constraint:
    name: str = ""
    kind: str = "unsupported"      # sum | upperbound | lowerbound | linear | equality | unsupported
    operator: Optional[str] = None  # <= | >= | =
    index: Optional[str] = None    # quantifier, e.g. "∀ i ∈ F"
    raw: str = ""


@dataclass
class Objective:
    direction: str = "minimize"    # minimize | maximize
    expr: str = ""


@dataclass
class ProblemIR:
    name: str
    nl_description: str = ""       # abstract_problem with {params} substituted
    parameters: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    optimal_value: Any = None
    has_model_md: bool = False

    sets: list[str] = field(default_factory=list)
    variables: list[Variable] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    objective: Optional[Objective] = None

    # Document-wide feature flags, interpreted by the filter.  Keys:
    #   has_integer, has_binary, has_indexed_sets, has_summation,
    #   has_equality, has_model_md, n_vars, n_constraints
    flags: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Detection patterns
# --------------------------------------------------------------------------- #
#
# model.md files come in (at least) two styles:
#   1. LaTeX:    ``$x_j \\in \\{0,1\\}$``, ``\\sum_{j \\in P}``, ``\\le``
#   2. Escaped-unicode: ``b[n] \\u2208 {0,1}``, ``x[seg] \\u2265 0``
# The regexes below accept both, plus common English spellings.

_BINARY = re.compile(
    r"\\?\{\s*0\s*,\s*1\s*\\?\}|0-1|0–1|0—1|0--1|0\.\.1|0/1|\bbinary\b|\bboolean\b",
    re.IGNORECASE,
)
_INTEGER = re.compile(
    r"\binteger\b|\bintegral\b|\\mathbb\{Z\}|\\mathbb\s*Z|\\mathbb\{Z\}_|"
    r"Z_\{\\ge|Z_\{\\geq|Z_\{\\geq|\\in\s*\\mathbb\{Z\}|\\in\s*\u2124|\u2124",
    re.IGNORECASE,
)
_CONTINUOUS = re.compile(
    r"\bcontinuous\b|\\mathbb\{R\}|\\mathbb\s*R|\u211d", re.IGNORECASE
)
_SUMMATION = re.compile(r"\\sum|∑|\u2211")
_QUANTIFIER = re.compile(r"\\forall|for\s+all|for\s+every", re.IGNORECASE)
_SUBSCRIPT = re.compile(r"_\{[^}]+\}|\[[A-Za-z][A-Za-z0-9_]*\]")
_STUB = re.compile(r"identical in structure to|see\s+[`']?[\w.-]+\.md", re.IGNORECASE)

# A standalone ``=`` that is not one of the inequality operators.
_INEQ_MARKERS = re.compile(r"\\le|\\leq|\\ge|\\geq|\\lt|\\gt|<=|>=|\\neq|\\ne|==|=>|=<")


def _detect_kind(text: str) -> str:
    if _BINARY.search(text):
        return "binary"
    if _INTEGER.search(text):
        return "integer"
    if _CONTINUOUS.search(text):
        return "continuous"
    return "unknown"


def _has_equality(text: str) -> bool:
    # Remove inequality operators, then look for a bare '='.
    scrubbed = _INEQ_MARKERS.sub(" ", text)
    return "=" in scrubbed


# --------------------------------------------------------------------------- #
# instance.json parsing
# --------------------------------------------------------------------------- #


def _substitute(abstract: str, parameters: dict) -> str:
    """Fill ``{key}`` placeholders in the NL description with parameter values."""
    if not abstract or not parameters:
        return abstract or ""

    def _repl(m: re.Match) -> str:
        key = m.group(1)
        return str(parameters.get(key, m.group(0)))

    return re.sub(r"\{(\w+)\}", _repl, abstract)


def parse_instance_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "nl_description": _substitute(data.get("abstract_problem", ""), data.get("parameters", {})),
        "parameters": data.get("parameters", {}),
        "files": data.get("files", {}),
        "optimal_value": data.get("optimal_value"),
    }


# --------------------------------------------------------------------------- #
# model.md parsing
# --------------------------------------------------------------------------- #


def _section(text: str, *names: str) -> str:
    """Return the body of the first markdown section whose heading matches a name."""
    lines = text.splitlines()
    # Case/space-insensitive signature; drop trailing parentheticals like
    # "## Decision variables (0–1)" -> "decision variables".
    wanted = {re.sub(r"\s+", " ", n).strip().lower() for n in names}
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = re.sub(r"^#+\s*", "", stripped)
            heading = re.sub(r"\s+", " ", heading).strip().lower()
            heading = re.sub(r"\s*\(.*\)\s*$", "", heading).strip()
            if heading in wanted:
                body = []
                for nxt in lines[i + 1:]:
                    if nxt.strip().startswith("#"):
                        break
                    body.append(nxt)
                return "\n".join(body)
    return ""


def _extract_variables(model_text: str) -> list[Variable]:
    body = _section(model_text, "decision variables", "decision variable", "variables")
    variables: list[Variable] = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or not re.match(r"^[-*•]", line):
            continue
        kind = _detect_kind(line)
        # Best-effort name: first math token before ':' / '=' / '\in'.
        name = "?"
        m = re.search(r"([A-Za-z][A-Za-z0-9_]*)(?:_\{[^}]+\})?", line)
        if m:
            name = m.group(1)
        idx = None
        m_idx = re.search(r"\\in\s*(.+?)(?:$|,|\.)", line)
        if m_idx:
            idx = m_idx.group(1).strip()
        variables.append(Variable(name=name, kind=kind, index=idx, raw=line))
    return variables


def _extract_constraints(model_text: str) -> list[Constraint]:
    body = _section(model_text, "constraints", "constraint")
    constraints: list[Constraint] = []
    # Split on numbered/heading constraint lines as best-effort grouping.
    chunks = re.split(r"\n(?=\d+\.\s|\*\*|###|##)", body)
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        op = None
        for candidate, sym in ((r"\\le", "<="), (r"\\leq", "<="), (r"\\ge", ">="), (r"\\geq", ">=")):
            if re.search(candidate, chunk):
                op = sym
                break
        if op is None and _has_equality(chunk):
            op = "="
        # Classify into an NL4Opt template (best-effort; equality has none).
        kind = "unsupported"
        if op == "=":
            kind = "equality"
        elif op is not None:
            vars_in_chunk = _SUBSCRIPT.findall(chunk) or re.findall(r"[A-Za-z][A-Za-z0-9_]*", chunk)
            kind = "linear" if len(set(vars_in_chunk)) > 1 else "upperbound" if op == "<=" else "lowerbound"
        index = None
        m = _QUANTIFIER.search(chunk)
        if m:
            index = m.group(0)
        constraints.append(Constraint(kind=kind, operator=op, index=index, raw=chunk[:400]))
    return constraints


def _extract_objective(model_text: str) -> Optional[Objective]:
    body = _section(model_text, "objective", "objective function", "objective function minimize", "objective function maximize")
    direction = "minimize"
    if re.search(r"maximize|maximum|\\max\b", body, re.IGNORECASE):
        direction = "maximize"
    # Fall back to scanning whole doc for a direction keyword.
    if not body or not re.search(r"min|max", body, re.IGNORECASE):
        if re.search(r"\\max\b|maximize", model_text, re.IGNORECASE):
            direction = "maximize"
        elif re.search(r"\\min\b|minimize", model_text, re.IGNORECASE):
            direction = "minimize"
    return Objective(direction=direction, expr=body.strip()[:400])


def _extract_sets(model_text: str) -> list[str]:
    body = _section(model_text, "sets", "sets and indices")
    sets = [ln.strip() for ln in body.splitlines() if ln.strip().startswith(("-", "*", "•"))]
    return sets


# --------------------------------------------------------------------------- #
# Top-level parse
# --------------------------------------------------------------------------- #


def parse_instance(instance_dir: Path) -> ProblemIR:
    name = instance_dir.name
    instance_json = instance_dir / "instance.json"
    model_md = instance_dir / "model.md"

    ir = ProblemIR(name=name)
    if instance_json.exists():
        meta = parse_instance_json(instance_json)
        ir.nl_description = meta["nl_description"]
        ir.parameters = meta["parameters"]
        ir.files = meta["files"]
        ir.optimal_value = meta["optimal_value"]

    model_text = ""
    if model_md.exists():
        ir.has_model_md = True
        model_text = model_md.read_text(encoding="utf-8", errors="replace")
        ir.sets = _extract_sets(model_text)
        ir.variables = _extract_variables(model_text)
        ir.constraints = _extract_constraints(model_text)
        ir.objective = _extract_objective(model_text)

    flags = {
        "has_model_md": ir.has_model_md,
        "has_integer": bool(_INTEGER.search(model_text)),
        "has_binary": bool(_BINARY.search(model_text)),
        "has_indexed_sets": bool(ir.sets) or bool(_QUANTIFIER.search(model_text)) or bool(_SUBSCRIPT.search(model_text)),
        "has_summation": bool(_SUMMATION.search(model_text)),
        "has_equality": _has_equality(_section(model_text, "constraints", "constraint") or model_text),
        "n_vars": len(ir.variables),
        "n_constraints": len(ir.constraints),
        "var_kinds": sorted({v.kind for v in ir.variables}),
        "is_reference_stub": bool(_STUB.search(model_text)),
    }
    ir.flags = flags
    return ir


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("miplib_nl/dataset")
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / "instance.json").exists():
            ir = parse_instance(d)
            print(f"{ir.name:24s} flags={ir.flags} vars={len(ir.variables)} cons={len(ir.constraints)}")
