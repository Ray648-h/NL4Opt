"""
Extended IR schema + loader + validator (MIPLIB-NL 扩展中间表示).

The IR is a declarative JSON describing a *linear MILP* — integer/binary vars,
index sets, summations, equality constraints.  Numeric coefficients are NOT
typed by hand: they resolve from ``instance.json.parameters`` and ``data/*.csv``
at compile time (see ir_compiler.py).

Top-level shape:

    {
      "name": "30n20b8",
      "instance": "miplib_nl/dataset/30n20b8",   # base dir (relative to industrial/)
      "sets":     {...},      # name -> SetSpec
      "params":   {...},      # name -> ParamSpec
      "variables":  [...],    # VarSpec list
      "objective":  {...},    # ObjectiveSpec
      "constraints": [...]    # ConstraintSpec list
    }

SetSpec kinds:
    {"type": "range",   "start": <num|{"param":p}>, "end": <num|{"param":p}>}
    {"type": "values",  "values": [ ... ]}
    {"type": "table_pairs", "table": <file_key>, "from": <col>, "to": <col>}

ParamSpec kinds:
    {"type": "param",  "name": <instance.json.parameters key>}            # scalar
    {"type": "table",  "table": <file_key>, "key": [cols], "value": <col>,
                       "as_list": false}
    {"type": "table",  "table": <file_key>, "key": [cols],
                       "value": {"cols": {"1":"duration_1", ...}}}        # col-per-key

This module ONLY loads and validates structure; it never touches the dataset
files (those are read by ir_compiler.py at compile time).
"""
import ast
import json

TOP_KEYS = {"name", "instance", "sets", "params", "variables", "objective", "constraints"}
SET_TYPES = {"range", "values", "table_pairs"}
PARAM_TYPES = {"param", "table", "csv_scalar"}
VAR_TYPES = {"continuous", "integer", "binary"}
SENSES = {"<=", ">=", "="}


def load_ir(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _expr_is_parseable(expr):
    """Best-effort syntax check so a typo'd expression fails at load, not mid-solve."""
    if isinstance(expr, (int, float)):
        return True
    if not isinstance(expr, str):
        return False
    try:
        ast.parse(expr.strip(), mode="eval")
        return True
    except SyntaxError:
        return False


def validate(ir):
    """Return a list of human-readable error strings ([] => valid)."""
    errs = []
    if not isinstance(ir, dict):
        return ["IR must be a JSON object"]

    for k in ir:
        if k not in TOP_KEYS:
            errs.append(f"unknown top-level key: {k!r}")
    for req in ("name", "instance", "sets", "params", "variables", "objective", "constraints"):
        if req not in ir:
            errs.append(f"missing required key: {req!r}")

    set_names = set(ir.get("sets", {}))
    param_names = set(ir.get("params", {}))
    var_names = set()

    # ---- sets ----
    for sname, spec in ir.get("sets", {}).items():
        if not isinstance(spec, dict) or spec.get("type") not in SET_TYPES:
            errs.append(f"set {sname!r}: bad type (want {sorted(SET_TYPES)})")
            continue
        t = spec["type"]
        if t == "range":
            if "start" not in spec or "end" not in spec:
                errs.append(f"set {sname!r} (range): needs start/end")
        elif t == "values":
            if not isinstance(spec.get("values"), list):
                errs.append(f"set {sname!r} (values): needs a list 'values'")
        elif t == "table_pairs":
            for k in ("table", "from", "to"):
                if k not in spec:
                    errs.append(f"set {sname!r} (table_pairs): needs {k!r}")

    # ---- params ----
    for pname, spec in ir.get("params", {}).items():
        if not isinstance(spec, dict) or spec.get("type") not in PARAM_TYPES:
            errs.append(f"param {pname!r}: bad type (want {sorted(PARAM_TYPES)})")
            continue
        if spec["type"] == "param":
            if "name" not in spec:
                errs.append(f"param {pname!r} (param): needs 'name'")
        elif spec["type"] == "table":
            if "table" not in spec:
                errs.append(f"param {pname!r} (table): needs 'table'")
            if "key" not in spec:
                errs.append(f"param {pname!r} (table): needs 'key'")
            if "value" not in spec:
                errs.append(f"param {pname!r} (table): needs 'value'")

    # ---- variables ----
    for vspec in ir.get("variables", []):
        if not isinstance(vspec, dict):
            errs.append("variable entry must be an object")
            continue
        name = vspec.get("name")
        if not name:
            errs.append("variable missing 'name'")
            continue
        var_names.add(name)
        if vspec.get("type") not in VAR_TYPES:
            errs.append(f"var {name!r}: bad type {vspec.get('type')!r}")
        indices = vspec.get("indices", [])
        index_sets = vspec.get("sets", {})
        for idx in indices:
            if idx not in index_sets:
                errs.append(f"var {name!r}: index {idx!r} missing from 'sets'")
            elif index_sets[idx] not in set_names:
                errs.append(f"var {name!r}: index {idx!r} -> undefined set "
                            f"{index_sets[idx]!r}")
        where = vspec.get("where", [])
        if isinstance(where, str):
            where = [where]
        for w in where:
            if not _expr_is_parseable(w):
                errs.append(f"var {name!r}: unparseable where filter {w!r}")

    # ---- objective ----
    obj = ir.get("objective", {})
    if not isinstance(obj, dict):
        errs.append("objective must be an object")
    else:
        if obj.get("direction") not in ("minimize", "maximize"):
            errs.append(f"objective: bad direction {obj.get('direction')!r}")
        if not isinstance(obj.get("expr"), list):
            errs.append("objective: 'expr' must be a list of terms")

    # ---- constraints ----
    for c in ir.get("constraints", []):
        if not isinstance(c, dict):
            errs.append("constraint entry must be an object")
            continue
        if c.get("sense") not in SENSES:
            errs.append(f"constraint {c.get('name', '?')!r}: bad sense {c.get('sense')!r}")
        forall = c.get("forall", [])
        for bind in forall:
            if not isinstance(bind, dict) or "vars" not in bind or "set" not in bind:
                errs.append(f"constraint {c.get('name', '?')!r}: bad forall binding {bind!r}")
            elif bind["set"] not in set_names:
                errs.append(f"constraint {c.get('name', '?')!r}: forall set "
                            f"{bind['set']!r} undefined")

    # ---- cross-references inside expressions (checked loosely here) ----
    # (Undefined names inside expressions raise a clear error at compile time.)

    return errs
