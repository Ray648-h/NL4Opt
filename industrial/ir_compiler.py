"""
Compile an extended-IR JSON (+ the instance's ``instance.json`` / ``data/*.csv``)
into a concrete linear-MILP spec consumable by ``scipy.optimize.milp``.

The IR is a small declarative algebraic-modelling language (see ir_schema.py).
This module does the numeric expansion:

  - resolve sets (range / values / table_pairs) and params (scalar / table);
  - expand indexed variables over their sets, applying ``where`` filters ->
    a concrete column list with integrality + bounds;
  - evaluate the objective and constraints into ``c``, ``A_ub/b_ub``,
    ``A_eq/b_eq`` (sparse), unrolling ``forall`` + implicit sums.

Expressions are parsed with the stdlib ``ast`` module and evaluated against an
index environment + the resolved params — no ``eval()`` of arbitrary code.

``MilpSpec`` carries everything ``ir_solve.py`` needs plus a ``name -> columns``
map for fidelity reporting.
"""
import ast
import csv
import itertools
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint

from ir_schema import load_ir, validate


# --------------------------------------------------------------------------- #
# Expression evaluator (safe: walks the AST, allows only a known node subset)
# --------------------------------------------------------------------------- #
_BINOPS = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
    ast.Mod: lambda a, b: a % b, ast.Pow: lambda a, b: a ** b,
    ast.FloorDiv: lambda a, b: a // b,
}
_CMPOPS = {
    ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
}
_UNARYOPS = {ast.USub: lambda a: -a, ast.UAdd: lambda a: +a, ast.Not: lambda a: not a}
_BOOLOPS = {ast.And: lambda a, b: a and b, ast.Or: lambda a, b: a or b}
_CALLS = {
    "max": max, "min": min, "abs": abs, "int": int, "float": float, "round": round,
}


class EvalError(Exception):
    pass


@lru_cache(maxsize=20000)
def _parse(expr: str) -> ast.Expression:
    return ast.parse(expr.strip(), mode="eval")


def _names_in(expr: str) -> set:
    """Set of bare Name ids appearing in an expression string."""
    if not isinstance(expr, str):
        return set()
    tree = _parse(expr)
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


class ExprEval:
    """Evaluate an arithmetic/boolean expression over an index environment.

    ``env`` maps index symbols to values; ``params`` maps param names to either
    a scalar or a dict keyed by index tuple.
    """

    def __init__(self, env: Dict[str, Any], params: Dict[str, Any]):
        self.env = env
        self.params = params

    def eval(self, expr: Any) -> Any:
        if isinstance(expr, (int, float, bool)):
            return expr
        if expr is None:
            return None
        tree = _parse(str(expr).strip())
        try:
            return self._visit(tree.body)
        except EvalError:
            raise
        except Exception as e:  # arithmetic on bad data, etc.
            raise EvalError(f"failed evaluating {expr!r}: {e}") from e

    def _visit(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool)):
            return node.value
        if isinstance(node, ast.Name):
            return self._name(node.id)
        if isinstance(node, ast.Subscript):
            return self._subscript(node)
        if isinstance(node, ast.BinOp):
            op = _BINOPS.get(type(node.op))
            if op is None:
                raise EvalError(f"unsupported binary op {ast.dump(node)}")
            return op(self._visit(node.left), self._visit(node.right))
        if isinstance(node, ast.UnaryOp):
            op = _UNARYOPS.get(type(node.op))
            if op is None:
                raise EvalError(f"unsupported unary op {ast.dump(node)}")
            return op(self._visit(node.operand))
        if isinstance(node, ast.Compare):
            left = self._visit(node.left)
            for op_node, comp in zip(node.ops, node.comparators):
                op = _CMPOPS.get(type(op_node))
                if op is None:
                    raise EvalError(f"unsupported comparison {ast.dump(node)}")
                if not op(left, self._visit(comp)):
                    return False
                left = self._visit(comp)
            return True
        if isinstance(node, ast.BoolOp):
            op = _BOOLOPS.get(type(node.op))
            if op is None:
                raise EvalError(f"unsupported boolean op {ast.dump(node)}")
            acc = self._visit(node.values[0])
            for v in node.values[1:]:
                acc = op(acc, self._visit(v))
            return acc
        if isinstance(node, ast.Tuple):
            return tuple(self._visit(e) for e in node.elts)
        if isinstance(node, ast.List):
            return [self._visit(e) for e in node.elts]
        if isinstance(node, ast.Call):
            fn = _CALLS.get(getattr(node.func, "id", None))
            if fn is None:
                raise EvalError(f"unsupported function call {ast.dump(node.func)}")
            args = [self._visit(a) for a in node.args]
            if len(args) == 1 and isinstance(args[0], (tuple, list)):
                return fn(*args[0])
            return fn(*args)
        raise EvalError(f"unsupported expression node {type(node).__name__} "
                        f"in {ast.dump(node)}")

    def _name(self, name):
        if name in self.env:
            return self.env[name]
        if name in self.params:
            p = self.params[name]
            if isinstance(p, dict):
                raise EvalError(f"param {name!r} is a table; subscript it, e.g. {name}[...]")
            return p
        raise EvalError(f"undefined name {name!r} in expression")

    def _subscript(self, node):
        if not isinstance(node.value, ast.Name):
            raise EvalError(f"only param names can be subscripted, got "
                            f"{ast.dump(node.value)}")
        name = node.value.id
        if name not in self.params:
            raise EvalError(f"undefined param {name!r} in expression")
        p = self.params[name]
        if not isinstance(p, dict):
            raise EvalError(f"param {name!r} is scalar; cannot subscript")
        idx = self._visit(node.slice)
        if not isinstance(idx, tuple):
            idx = (idx,)
        key = tuple(_coerce_int(x) for x in idx)
        if key not in p:
            raise EvalError(f"param {name}{key!r} not present in table")
        return p[key]


def _coerce_int(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)) and float(x).is_integer():
        return int(x)
    if isinstance(x, str):
        try:
            return int(x)
        except ValueError:
            return x
    return x


# --------------------------------------------------------------------------- #
# Data resolution (CSV / params)
# --------------------------------------------------------------------------- #
def _coerce(s: str) -> Any:
    s = s.strip()
    if s == "":
        return None
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def _read_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return [{k: _coerce(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _load_instance(instance_dir: str) -> dict:
    with open(os.path.join(instance_dir, "instance.json"), "r", encoding="utf-8") as f:
        return json.load(f)


class Compiler:
    def __init__(self, ir: dict, instance_dir: str):
        self.ir = ir
        self.instance_dir = instance_dir
        self.inst = _load_instance(instance_dir)
        self.parameters = self.inst.get("parameters", {})
        files = self.inst.get("files", {})
        self.files = {f["key"]: f for f in files} if isinstance(files, list) else files

        self.scalars: Dict[str, float] = {}
        self.params: Dict[str, Any] = {}
        self.sets: Dict[str, list] = {}

        self.var_index_names: Dict[str, List[str]] = {}
        self.var_sets: Dict[str, Dict[str, str]] = {}
        self.var_col_map: Dict[str, Dict[tuple, int]] = {}
        self.exist: Dict[str, set] = {}
        self.var_order: List[Tuple[str, tuple]] = []
        self.integrality: List[int] = []
        self.bounds: List[Tuple[float, float]] = []

    # ---------------- resolution ----------------
    def resolve_params(self):
        for name, spec in self.ir.get("params", {}).items():
            if spec["type"] == "param":
                self.scalars[name] = self.parameters[spec["name"]]
                self.params[name] = self.scalars[name]
            elif spec["type"] == "table":
                self.params[name] = self._load_table(spec)
            elif spec["type"] == "csv_scalar":
                rows = _read_csv(self._file_path(spec["table"]))
                if not rows:
                    raise EvalError(f"csv_scalar {name!r}: empty table {spec['table']!r}")
                self.scalars[name] = rows[0][spec["column"]]
                self.params[name] = self.scalars[name]

    def _file_path(self, key: str) -> str:
        return os.path.join(self.instance_dir, self.files[key]["path"])

    def _num(self, x: Any) -> float:
        """Resolve a number, a ``{"param": name}`` reference (instance.json name),
        a ``{"type": "param", "name": ...}`` IR-param reference, or an arithmetic
        expression over resolved params (e.g. ``"TL - 1"``) to a float."""
        if isinstance(x, dict):
            if "param" in x:               # {"param": "n"} -> instance.json scalar
                return self.parameters[x["param"]]
            if x.get("type") == "param":   # {"type":"param","name":"TL"} -> IR alias
                return self.scalars[x["name"]]
        if isinstance(x, str):
            return ExprEval({}, self.params).eval(x)
        return x

    def _load_table(self, spec: dict) -> dict:
        rows = _read_csv(self._file_path(spec["table"]))
        key_cols = spec["key"]
        val = spec["value"]
        as_list = spec.get("as_list", False)
        out: Dict[tuple, Any] = {}
        if isinstance(val, dict) and "cols" in val:
            cols = val["cols"]  # {colsel: colname}
            for row in rows:
                k = tuple(_coerce_int(row[c]) for c in key_cols)
                for colsel, colname in cols.items():
                    v = row.get(colname)
                    if v is None:
                        continue
                    out[k + (_coerce_int(colsel),)] = v
            return out
        if isinstance(val, dict) and "prefix" in val:
            prefix = val["prefix"]
            for row in rows:
                k = tuple(_coerce_int(row[c]) for c in key_cols)
                for colname, v in row.items():
                    if not (isinstance(colname, str) and colname.startswith(prefix)):
                        continue
                    try:
                        idx = int(colname[len(prefix):])
                    except ValueError:
                        continue
                    if v is None:
                        continue
                    out[k + (idx,)] = v
            return out
        for row in rows:
            k = tuple(_coerce_int(row[c]) for c in key_cols)
            v = row.get(val)
            if v is None:
                continue
            if as_list:
                out.setdefault(k, []).append(v)
            else:
                out[k] = v
        return out

    def resolve_sets(self):
        for name, spec in self.ir.get("sets", {}).items():
            t = spec["type"]
            if t == "range":
                start = int(self._num(spec["start"]))
                end = int(self._num(spec["end"]))
                self.sets[name] = list(range(start, end + 1))
            elif t == "values":
                self.sets[name] = list(spec["values"])
            elif t == "table_pairs":
                rows = _read_csv(self._file_path(spec["table"]))
                self.sets[name] = [
                    (_coerce_int(row[spec["from"]]), _coerce_int(row[spec["to"]]))
                    for row in rows
                ]

    # ---------------- variables ----------------
    def _var_bounds(self, vtype: str, spec: Optional[list]):
        if vtype == "binary":
            return (0.0, 1.0)
        if spec is not None:
            lb, ub = spec
            return (
                -np.inf if lb is None else float(self._num(lb)),
                np.inf if ub is None else float(self._num(ub)),
            )
        # non-negativity is the default assumption for the (physical) shortlist models
        return (0.0, np.inf)

    def build_variables(self):
        for vspec in self.ir["variables"]:
            name = vspec["name"]
            vtype = vspec["type"]
            indices = vspec.get("indices", [])
            index_sets = vspec.get("sets", {})
            where = vspec.get("where", [])
            if isinstance(where, str):
                where = [where]
            bspec = vspec.get("bounds")

            self.var_index_names[name] = list(indices)
            self.var_sets[name] = dict(index_sets)
            self.var_col_map[name] = {}
            self.exist[name] = set()

            if not indices:
                col = len(self.var_order)
                self.var_order.append((name, ()))
                self.var_col_map[name][()] = col
                self.exist[name].add(())
                self.integrality.append(1 if vtype in ("integer", "binary") else 0)
                self.bounds.append(self._var_bounds(vtype, bspec))
                continue

            domains = [self.sets[index_sets[i]] for i in indices]
            for idx_tuple in itertools.product(*domains):
                env = dict(zip(indices, idx_tuple))
                if not self._filters_ok(where, env):
                    continue
                col = len(self.var_order)
                self.var_order.append((name, idx_tuple))
                self.var_col_map[name][idx_tuple] = col
                self.exist[name].add(idx_tuple)
                self.integrality.append(1 if vtype in ("integer", "binary") else 0)
                self.bounds.append(self._var_bounds(vtype, bspec))

    def _filters_ok(self, where: List[str], env: dict) -> bool:
        for w in where:
            try:
                if not bool(ExprEval(env, self.params).eval(w)):
                    return False
            except EvalError:
                return False
        return True

    # ---------------- terms ----------------
    def _add_term(self, vec: np.ndarray, term: dict, forall_env: dict, sign: float):
        name = term["var"]
        idx_names = self.var_index_names[name]
        idx_sets = self.var_sets[name]
        at = term.get("at")
        over = term.get("over")
        coeff_expr = term.get("coeff", 1)
        where_expr = term.get("where")
        term_sign = term.get("sign", 1)

        # Determine the free (summed-over) symbols and their domains.
        if over is not None:
            if at is None:
                raise EvalError(f"term on {name!r}: 'over' requires 'at'")
            free = list(over.keys())
            domains = [self.sets[over[s]] for s in free]
            target_exprs = list(at)
        elif at is not None:
            free: List[str] = []
            for e in at:
                for nm in _names_in(e):
                    if nm not in forall_env and nm not in free:
                        free.append(nm)
            for s in free:
                if s not in idx_sets:
                    raise EvalError(f"free symbol {s!r} is not an index of var {name!r}; "
                                    f"add an 'over' mapping to name its domain")
            domains = [self.sets[idx_sets[s]] for s in free]
            target_exprs = list(at)
        else:
            free = [i for i in idx_names if i not in forall_env]
            target_exprs = None
            if not any(i in forall_env for i in idx_names):
                # fast path: identity over ALL of the variable's indices
                for target in self.exist[name]:
                    env = dict(forall_env)
                    env.update(zip(idx_names, target))
                    self._coeff_add(vec, name, env, target, coeff_expr,
                                    where_expr, sign, term_sign)
                return
            domains = [self.sets[idx_sets[s]] for s in free]

        for combo in itertools.product(*domains):
            env = dict(forall_env)
            env.update(zip(free, combo))
            if target_exprs is not None:
                try:
                    target = tuple(_coerce_int(ExprEval(env, self.params).eval(e))
                                   for e in target_exprs)
                except EvalError:
                    continue
            else:
                target = tuple(_coerce_int(env[i]) for i in idx_names)
            if target not in self.exist[name]:
                continue
            self._coeff_add(vec, name, env, target, coeff_expr, where_expr, sign, term_sign)

    def _coeff_add(self, vec, name, env, target, coeff_expr, where_expr, sign, term_sign):
        if where_expr is not None:
            try:
                if not bool(ExprEval(env, self.params).eval(where_expr)):
                    return
            except EvalError:
                return
        try:
            c = coeff_expr if isinstance(coeff_expr, (int, float)) else \
                ExprEval(env, self.params).eval(coeff_expr)
        except EvalError:
            raise  # an existing tuple must have its coefficient data present
        col = self.var_col_map[name][target]
        vec[col] += sign * term_sign * c

    # ---------------- objective / constraints ----------------
    def build_objective(self) -> Tuple[np.ndarray, str]:
        obj = self.ir["objective"]
        direction = obj["direction"]
        c = np.zeros(len(self.var_order), dtype=float)
        for term in obj.get("expr", []):
            self._add_term(c, term, {}, +1.0)
        return c, direction

    @staticmethod
    def _forall_iterations(forall: List[dict], sets: Dict[str, list]) -> List[dict]:
        if not forall:
            return [{}]
        lists = []
        for bind in forall:
            vars_ = bind["vars"]
            vals = sets[bind["set"]]
            if len(vars_) == 1:
                lists.append([{vars_[0]: v} for v in vals])
            else:
                lists.append([dict(zip(vars_, tup)) for tup in vals])
        out = []
        for combo in itertools.product(*lists):
            env = {}
            for d in combo:
                env.update(d)
            out.append(env)
        return out

    def build_constraints(self):
        n = len(self.var_order)
        A_ub_rows, b_ub = [], []
        A_eq_rows, b_eq = [], []
        for cspec in self.ir["constraints"]:
            sense = cspec["sense"]
            rhs_expr = cspec.get("rhs", 0)
            for env in self._forall_iterations(cspec.get("forall", []), self.sets):
                row = np.zeros(n, dtype=float)
                for term in cspec["expr"]:
                    self._add_term(row, term, env, +1.0)
                rhs = rhs_expr if isinstance(rhs_expr, (int, float)) else \
                    ExprEval(env, self.params).eval(rhs_expr)
                if sense == "<=":
                    A_ub_rows.append(row)
                    b_ub.append(rhs)
                elif sense == ">=":
                    A_ub_rows.append(-row)
                    b_ub.append(-rhs)
                else:
                    A_eq_rows.append(row)
                    b_eq.append(rhs)
        return A_ub_rows, b_ub, A_eq_rows, b_eq

    # ---------------- top-level compile ----------------
    def compile(self) -> "MilpSpec":
        self.resolve_params()
        self.resolve_sets()
        self.build_variables()
        c, direction = self.build_objective()
        A_ub_rows, b_ub, A_eq_rows, b_eq = self.build_constraints()

        n = len(self.var_order)
        A_ub = sparse.csr_matrix(np.vstack(A_ub_rows)) if A_ub_rows else \
            sparse.csr_matrix((0, n))
        A_eq = sparse.csr_matrix(np.vstack(A_eq_rows)) if A_eq_rows else \
            sparse.csr_matrix((0, n))
        b_ub = np.array(b_ub, dtype=float) if b_ub else np.zeros(0)
        b_eq = np.array(b_eq, dtype=float) if b_eq else np.zeros(0)

        lb = np.array([b[0] for b in self.bounds], dtype=float)
        ub = np.array([b[1] for b in self.bounds], dtype=float)

        constraints = []
        if A_ub.shape[0]:
            constraints.append(LinearConstraint(A_ub, -np.inf, b_ub))
        if A_eq.shape[0]:
            constraints.append(LinearConstraint(A_eq, b_eq, b_eq))

        return MilpSpec(
            name=self.ir["name"],
            instance=self.ir["instance"],
            c=c,
            direction=direction,
            integrality=np.array(self.integrality, dtype=int),
            bounds=Bounds(lb, ub),
            constraints=constraints,
            var_order=list(self.var_order),
            var_names=sorted({nm for nm, _ in self.var_order}),
            n_vars=n,
            n_constraints=len(b_ub) + len(b_eq),
            n_eq=len(b_eq),
            n_ub=len(b_ub),
            optimal_value=self.inst.get("optimal_value"),
        )


@dataclass
class MilpSpec:
    name: str
    instance: str
    c: np.ndarray
    direction: str
    integrality: np.ndarray
    bounds: Bounds
    constraints: List[LinearConstraint]
    var_order: List[Tuple[str, tuple]]
    var_names: List[str]
    n_vars: int
    n_constraints: int
    n_eq: int
    n_ub: int
    optimal_value: Any


def compile_ir(ir: dict, instance_dir: str) -> MilpSpec:
    return Compiler(ir, instance_dir).compile()


def compile_ir_file(ir_path: str, industrial_dir: str) -> MilpSpec:
    ir = load_ir(ir_path)
    errs = validate(ir)
    if errs:
        raise ValueError(f"IR {ir_path} failed validation:\n  " + "\n  ".join(errs))
    instance_dir = os.path.join(industrial_dir, ir["instance"])
    return compile_ir(ir, instance_dir)
