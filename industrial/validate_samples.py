"""Semantic validation for the V1 samples (checklist item 8, deterministic part).

For each hand-constructed sample this script checks three things:

  1. **Round-trip** -- ``render_xml`` -> ``parse_xml`` recovers the same
     objective / constraints / variable domains as the JSONL content the
     training pipeline consumes (so the extended declaration is self-consistent).
  2. **MILP optimum** -- brute-force solve honouring the integer/binary domains
     matches the hand-computed reference.
  3. **Integrality gap** -- for the integer sample, the continuous LP relaxation
     (scipy) differs from the integer optimum, i.e. the domain declaration
     actually changes the answer.

The model-generation half of item 8 (parse model output, compare to reference)
is covered by the same canonical form and is exercised in the zero/few-shot
scripts once a GPU checkpoint is available.
"""

from __future__ import annotations

import itertools
from pathlib import Path

from industrial_adapter import spec_to_jsonl
from declaration_xml import parse_xml, parse_jsonl_content, render_xml
from build_samples import build_samples

# hand-computed references: name -> (optimum, direction, integrality_gap_expected)
REFERENCE = {
    "genip016_procurement_2": (24.0, "maximum", True),
    "fast0507_crewcover_3": (2.0, "minimum", False),
}


def _to_float(x: str) -> float:
    return float(x)


def solve_milp(canonical: dict, int_bound: int = 20) -> tuple[float, dict]:
    """Brute-force solve over integer/binary domains (samples are tiny)."""
    variables = canonical["variables"]
    var_types = canonical["var_types"]
    objective = canonical["objective"]
    maximize = objective["direction"] == "maximum"
    c = {v: _to_float(objective["terms"].get(v, "0")) for v in variables}

    # build A x <= b
    rows = []
    for con in canonical["constraints"]:
        row = {v: _to_float(con["terms"].get(v, "0")) for v in variables}
        limit = _to_float(con["limit"])
        if con["operator"] == "GREATER_OR_EQUAL":
            row = {v: -row[v] for v in variables}
            limit = -limit
        rows.append((row, limit))

    domains = []
    for v in variables:
        vt = var_types.get(v, "continuous")
        if vt == "binary":
            domains.append([0, 1])
        elif vt == "integer":
            domains.append(list(range(int_bound + 1)))
        else:
            raise ValueError(f"continuous variable {v!r} not supported by brute force")

    best = None
    best_x = None
    for xs in itertools.product(*domains):
        x = dict(zip(variables, xs))
        if all(sum(row[v] * x[v] for v in variables) <= limit for row, limit in rows):
            val = sum(c[v] * x[v] for v in variables)
            if best is None or (maximize and val > best) or (not maximize and val < best):
                best = val
                best_x = dict(x)
    return best, best_x


def _lp_relaxation(canonical: dict) -> float:
    """Continuous LP optimum via scipy.optimize.linprog (minimization form)."""
    import numpy as np
    from scipy.optimize import linprog

    variables = canonical["variables"]
    objective = canonical["objective"]
    maximize = objective["direction"] == "maximum"
    c = np.array([_to_float(objective["terms"].get(v, "0")) for v in variables])

    A_ub, b_ub = [], []
    for con in canonical["constraints"]:
        row = [_to_float(con["terms"].get(v, "0")) for v in variables]
        limit = _to_float(con["limit"])
        if con["operator"] == "GREATER_OR_EQUAL":
            row = [-x for x in row]
            limit = -limit
        A_ub.append(row)
        b_ub.append(limit)

    if maximize:
        c = -c
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * len(variables), method="highs")
    if not res.success:
        raise RuntimeError(f"linprog failed: {res.message}")
    return float(-res.fun if maximize else res.fun)


def _canonical_equal(a: dict, b: dict) -> bool:
    if a["variables"] != b["variables"]:
        return False
    if a["var_types"] != b["var_types"]:
        return False
    if (a["objective"]["direction"], a["objective"]["name"]) != (
        b["objective"]["direction"], b["objective"]["name"],
    ):
        return False
    # compare terms numerically (JSONL uses numbers, XML uses strings)
    for k in a["variables"]:
        if _to_float(a["objective"]["terms"][k]) != _to_float(b["objective"]["terms"][k]):
            return False
    if len(a["constraints"]) != len(b["constraints"]):
        return False
    for ca, cb in zip(a["constraints"], b["constraints"]):
        if (ca["type"], ca["operator"]) != (cb["type"], cb["operator"]):
            return False
        if _to_float(ca["limit"]) != _to_float(cb["limit"]):
            return False
        for k in a["variables"]:
            if _to_float(ca["terms"].get(k, "0")) != _to_float(cb["terms"].get(k, "0")):
                return False
    return True


def run() -> int:
    failures = 0
    for problem in build_samples():
        name = problem.name
        ref_opt, direction, expect_gap = REFERENCE[name]

        # canonical form from the JSONL path (what the pipeline consumes)
        content = spec_to_jsonl(problem)[name]
        from_jsonl = parse_jsonl_content(content)
        # canonical form from the rendered-XML path (what the model must emit)
        from_xml = parse_xml(render_xml(problem), problem.variables)

        # 1) round-trip consistency
        ok_roundtrip = _canonical_equal(from_jsonl, from_xml)
        print(f"[{name}] round-trip JSONL<->XML: {'OK' if ok_roundtrip else 'MISMATCH'}")
        if not ok_roundtrip:
            failures += 1
            print("  jsonl:", from_jsonl)
            print("  xml  :", from_xml)

        # 2) MILP optimum
        opt, x = solve_milp(from_jsonl)
        ok_opt = opt is not None and abs(opt - ref_opt) < 1e-9
        print(f"[{name}] MILP optimum {opt} at {x} (ref {ref_opt}): "
              f"{'OK' if ok_opt else 'MISMATCH'}")
        if not ok_opt:
            failures += 1

        # 3) integrality gap
        lp = _lp_relaxation(from_jsonl)
        has_gap = abs(lp - opt) > 1e-6
        ok_gap = has_gap == expect_gap
        print(f"[{name}] LP relaxation {lp:.4f} vs MILP {opt} "
              f"(gap {'present' if has_gap else 'absent'}, expected "
              f"{'present' if expect_gap else 'absent'}): {'OK' if ok_gap else 'UNEXPECTED'}")
        if not ok_gap:
            failures += 1

        # 4) extension fields present in the JSONL the model will learn from
        assert set(content["var_types"]) == set(problem.variables)
        assert {d["type"] for d in content["var_declarations"]} == {"vardecl"}
        print(f"[{name}] var_declarations: {len(content['var_declarations'])} domains "
              f"{content['var_types']}")
        print()

    print("=" * 60)
    print("PASS" if failures == 0 else f"FAIL ({failures} checks failed)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run())
