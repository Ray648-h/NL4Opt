"""Adapter: convert an expressible optimization problem into NL4Opt-compatible
JSONL (the input format consumed by ``teamlong/test_mix.py`` and friends).

Two entry points:

  * :func:`spec_to_jsonl`  -- converts a small, explicit *linear-problem spec*
    (numeric terms) into one JSONL line.  This is the real conversion logic.

  * :func:`build_demo_problem` -- a synthetic, clearly-marked continuous-LP
    problem used to *demonstrate/verify* the conversion, because (per the
    filter) no real MIPLIB-NL instance is directly expressible in the NL4Opt
    declaration format.

The NL4Opt declaration schema (see ``teamlong/data.py`` /
``teamlong/parsers.py``):

  * ``obj_declaration``: ``{"type": "objective", "name": str,
    "direction": "maximum"|"minimum", "terms": {var: coeff_str}}``
  * ``const_declarations[i]``: ``{"type": "sum"|"upperbound"|"lowerbound"|
    "linear"|"ratio"|"xby"|"xy", "limit": str, "direction": phrase,
    "operator": "LESS_OR_EQUAL"|"GREATER_OR_EQUAL", ...}``
  * ``spans``: NER annotation of the ``document`` (VAR/PARAM/OBJ_DIR/
    OBJ_NAME/CONST_DIR/LIMIT), used by the span model and prompt triggers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# NL4Opt canonical tokens (mirrors teamlong/parsing_utils/constants.py)
LT = "LESS_OR_EQUAL"
GT = "GREATER_OR_EQUAL"

# V1 variable-domain extension (mirrors teamlong/constants.py additions):
# integer / binary / continuous variables become explicit declarations.
VAR_TYPE_TOKENS = {"integer": "[INTEGER]", "binary": "[BINARY]", "continuous": "[CONTINUOUS]"}


@dataclass
class LinObjective:
    direction: str                # "maximum" | "minimum"
    name: str                     # e.g. "profit"
    terms: dict[str, float] = field(default_factory=dict)


@dataclass
class LinConstraint:
    type: str                     # sum | upperbound | lowerbound | linear | ratio | xby | xy
    operator: str                 # LT | GT
    limit: float
    direction: str = ""           # NL phrase, e.g. "at most" / "at least"
    var: Optional[str] = None     # for upperbound/lowerbound/ratio
    terms: dict[str, float] = field(default_factory=dict)  # for sum/linear


@dataclass
class LinearProblem:
    name: str
    document: str
    variables: list[str]                # canonical variable names, in order
    objective: LinObjective
    constraints: list[LinConstraint]
    mentions: dict[str, list[str]] = field(default_factory=dict)  # var -> surface mentions
    var_types: dict[str, str] = field(default_factory=dict)       # var -> integer|binary|continuous


# --------------------------------------------------------------------------- #
# Spans
# --------------------------------------------------------------------------- #


def annotate(document: str, mentions: list[tuple[str, str]]) -> list[dict]:
    """Locate each ``(label, surface_text)`` in ``document`` and emit spans.

    Best-effort: takes the first occurrence of each surface string.  For a
    controlled document (e.g. the demo) this is exact; for real business
    narratives the spans must be reviewed by hand.
    """
    spans: list[dict] = []
    used: set[tuple[int, int]] = set()
    for label, text in mentions:
        start = document.find(text)
        if start == -1:
            continue
        end = start + len(text)
        if any(start < ue and end > us for us, ue in used):
            continue  # skip overlapping mentions
        used.add((start, end))
        spans.append({"label": label, "start": start, "end": end, "text": text})
    spans.sort(key=lambda s: (s["start"], s["end"]))
    return spans


# --------------------------------------------------------------------------- #
# Spec -> NL4Opt JSONL
# --------------------------------------------------------------------------- #


def _num(v: float) -> str:
    """Render a coefficient the way NL4Opt ground truth does (plain string)."""
    if float(v).is_integer():
        return str(int(v))
    return f"{v:g}"


def spec_to_jsonl(problem: LinearProblem) -> dict:
    doc_id = problem.name
    order_mapping = {v: i for i, v in enumerate(problem.variables)}

    obj = problem.objective
    obj_declaration = {
        "type": "objective",
        "name": obj.name,
        "direction": obj.direction,
        "terms": {v: _num(obj.terms.get(v, 1.0)) for v in problem.variables},
    }

    const_declarations = []
    for c in problem.constraints:
        decl: dict[str, Any] = {
            "type": c.type,
            "limit": _num(c.limit),
            "direction": c.direction or ("at most" if c.operator == LT else "at least"),
            "operator": c.operator,
        }
        if c.type in ("upperbound", "lowerbound", "ratio"):
            decl["var"] = c.var
        elif c.type == "linear":
            decl["terms"] = {v: _num(c.terms.get(v, 0.0)) for v in problem.variables}
        # 'sum' carries no var/terms: it sums every variable with coefficient 1.
        const_declarations.append(decl)

    # V1 extension: variable-domain declarations (integer / binary / continuous).
    var_declarations = []
    for v in problem.variables:
        vtype = problem.var_types.get(v, "continuous")
        var_declarations.append({"type": "vardecl", "var": v, "var_type": VAR_TYPE_TOKENS[vtype]})

    # Variable-mention bookkeeping (required keys asserted by data.py tests).
    var_mentions: list[str] = []
    var_mention_to_first_var: dict[str, str] = {}
    first_var_to_mentions: dict[str, list[str]] = {}
    for v in problem.variables:
        surfaces = problem.mentions.get(v, [v])
        for s in surfaces:
            var_mentions.append(s)
            var_mention_to_first_var[s] = v
        first_var_to_mentions[v] = list(surfaces)

    # Spans: direction/objective-name/variable/parameter/limit mentions.
    # (Best-effort via surface search; the demo document uses unique numbers so
    # coefficients and limits do not collide.)
    span_mentions: list[tuple[str, str]] = []
    span_mentions.append(("OBJ_DIR", obj.direction))
    span_mentions.append(("OBJ_NAME", obj.name))
    for v in problem.variables:
        for s in problem.mentions.get(v, [v]):
            span_mentions.append(("VAR", s))
        span_mentions.append(("PARAM", _num(obj.terms.get(v, 1.0))))
    for c in problem.constraints:
        span_mentions.append(("CONST_DIR", c.direction or ("at most" if c.operator == LT else "at least")))
        span_mentions.append(("LIMIT", _num(c.limit)))
        if c.type == "linear":
            for v in problem.variables:
                span_mentions.append(("PARAM", _num(c.terms.get(v, 0.0))))
    spans = annotate(problem.document, span_mentions)

    content = {
        "document": problem.document,
        "order_mapping": order_mapping,
        "vars": problem.variables,
        "var_mentions": var_mentions,
        "params": {},
        "var_mention_to_first_var": var_mention_to_first_var,
        "first_var_to_mentions": first_var_to_mentions,
        "obj_declaration": obj_declaration,
        "const_declarations": const_declarations,
        "var_types": {v: problem.var_types.get(v, "continuous") for v in problem.variables},
        "var_declarations": var_declarations,
        "spans": spans,
    }
    return {doc_id: content}


def write_jsonl(entries: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"Wrote {path} ({len(entries)} lines)")


# --------------------------------------------------------------------------- #
# Synthetic demo problem (clearly NOT from MIPLIB-NL)
# --------------------------------------------------------------------------- #


def build_demo_problem() -> LinearProblem:
    return LinearProblem(
        name="demo_production",
        document=(
            "Find the maximum total profit from producing Product A and "
            "Product B. Each unit of Product A earns 3 dollars and each unit "
            "of Product B earns 4 dollars. The combined production cannot "
            "exceed 10 units. Production of Product A is capped at 7 units, "
            "and at least 2 units of Product B must be produced. Machine time "
            "costs 5 hours per Product A and 6 hours per Product B, with a "
            "total budget of at most 40 hours."
        ),
        variables=["Product A", "Product B"],
        objective=LinObjective(
            direction="maximum", name="profit", terms={"Product A": 3.0, "Product B": 4.0}
        ),
        constraints=[
            LinConstraint(type="sum", operator=LT, limit=10.0, direction="cannot exceed"),
            LinConstraint(type="upperbound", operator=LT, limit=7.0, direction="capped at", var="Product A"),
            LinConstraint(type="lowerbound", operator=GT, limit=2.0, direction="at least", var="Product B"),
            LinConstraint(type="linear", operator=LT, limit=40.0, direction="at most",
                          terms={"Product A": 5.0, "Product B": 6.0}),
        ],
        mentions={"Product A": ["Product A"], "Product B": ["Product B"]},
    )


# --------------------------------------------------------------------------- #
# Best-effort: ProblemIR -> LinearProblem (empty for real MILP instances)
# --------------------------------------------------------------------------- #


def problem_ir_to_jsonl(ir, problem_input=None) -> Optional[dict]:
    """Convert a parsed :class:`ProblemIR` if it is expressible; else ``None``.

    Explicit LinearProblem objects use V1. Expanded Linear objects require
    a separately prepared business input and use the IndustrialLinear schema.
    Unresolved symbolic LaTeX remains unsupported.
    """
    if isinstance(ir, LinearProblem):
        return spec_to_jsonl(ir)
    if problem_input is not None:
        from linear11 import Linear
        if isinstance(ir, Linear) and ir.source == problem_input["problem_id"]:
            return {ir.source: dict(document=problem_input["document"],
                                    schema="IndustrialLinear", target=ir.validate().xml())}
        raise ValueError("expected matching expanded IndustrialLinear IR")
    return None


def run(results_dir: Path) -> None:
    demo = build_demo_problem()
    entry = spec_to_jsonl(demo)
    write_jsonl([entry], results_dir / "industrial_demo.jsonl")
    print("Demo (synthetic, not MIPLIB-NL) ->", list(entry[demo.name]["obj_declaration"].keys()))
    print("const_declarations types ->", [c["type"] for c in entry[demo.name]["const_declarations"]])


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))
