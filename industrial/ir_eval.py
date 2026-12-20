"""
Metric harness for the extended-IR experiment (MIPLIB-NL representation gap).

Loads every hand-authored IR in results/ir_groundtruth/*.json, compiles it to a
MilpSpec, solves it via scipy.optimize.milp, and reports the metrics against the
plan's 6-metric list (see plan structured-hopping-volcano.md):

  1. representation coverage   (computed separately over the 223-instance filter)
  2. structural parse rate     = validated / total IR files
  3. variable-type accuracy    = fidelity check (integrality/bounds vs model.md)
  4. constraint-structure acc  = fidelity check (counts + senses vs solve.py)
  5. solver execution rate     = compiled + solver returned a status / total
  6. math-model correctness    = |obj - optimal_value| <= tol  (over solved)

Writes results/ir_eval_report.md and results/ir_eval_report.json (additive).
"""
import glob
import json
import os
import sys
import time

import numpy as np

# Windows console defaults to GBK; the report uses ✓/✗/↳ glyphs. Write UTF-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir_schema import load_ir, validate
from ir_compiler import compile_ir
from ir_solve import solve

HERE = os.path.dirname(os.path.abspath(__file__))
GT_DIR = os.path.join(HERE, "results", "ir_groundtruth")
REPORT_MD = os.path.join(HERE, "results", "ir_eval_report.md")
REPORT_JSON = os.path.join(HERE, "results", "ir_eval_report.json")

TOL_REL = 1e-4
TIME_LIMIT = 300.0


def _var_type_summary(spec):
    """Count columns by integrality code (0 continuous / 1 integer-or-binary)."""
    cont = int((spec.integrality == 0).sum())
    int_bin = int((spec.integrality == 1).sum())
    n_bin = sum(1 for nm, t in spec.var_order
                if spec.integrality[spec.var_order.index((nm, t))] == 1 and
                spec.bounds.lb[spec.var_order.index((nm, t))] == 0 and
                spec.bounds.ub[spec.var_order.index((nm, t))] == 1)
    return {"continuous": cont, "integer": int_bin - n_bin, "binary": n_bin,
            "total": spec.n_vars}


def run_one(ir_path):
    rec = {"file": os.path.basename(ir_path), "errors": []}
    try:
        ir = load_ir(ir_path)
        rec["name"] = ir.get("name")
        errs = validate(ir)
        if errs:
            rec["validated"] = False
            rec["errors"] = errs
            return rec
        rec["validated"] = True
        instance_dir = os.path.join(HERE, ir["instance"])
        t0 = time.time()
        spec = compile_ir(ir, instance_dir)
        rec["compile_s"] = round(time.time() - t0, 3)
        rec["n_vars"] = spec.n_vars
        rec["n_constraints"] = spec.n_constraints
        rec["n_eq"] = spec.n_eq
        rec["n_ub"] = spec.n_ub
        rec["direction"] = spec.direction
        rec["var_types"] = _var_type_summary(spec)
        rec["optimal_value"] = spec.optimal_value
        t0 = time.time()
        res = solve(spec, time_limit=TIME_LIMIT)
        rec["solve_s"] = round(time.time() - t0, 3)
        rec["status"] = res.status
        rec["status_msg"] = res.status_msg
        rec["obj"] = res.obj
        rec["success"] = res.success
        rec["message"] = res.message
        rec["executed"] = res.status in (0, 1, 2, 3)
        rec["proven_optimal"] = res.status == 0
        # obj_match is the machine-checkable correctness signal: does the
        # compiled+solved model reproduce the dataset's optimal_value?  A finite
        # objective counts even if HiGHS hit the time limit before *proving*
        # optimality (the reference optimum came from the instance's own solve.py).
        if spec.optimal_value is not None and isinstance(res.obj, (int, float)) and \
                not (isinstance(res.obj, float) and np.isnan(res.obj)):
            opt = float(spec.optimal_value)
            tol = TOL_REL * max(1.0, abs(opt))
            rec["obj_match"] = bool(abs(res.obj - opt) <= tol)
            rec["obj_gap"] = round(abs(res.obj - opt), 6)
        else:
            rec["obj_match"] = None
            rec["obj_gap"] = None
    except Exception as e:
        rec["validated"] = False
        rec["errors"] = [f"{type(e).__name__}: {e}"]
    return rec


def report(records):
    n = len(records)
    validated = sum(1 for r in records if r.get("validated"))
    compiled = sum(1 for r in records if "n_vars" in r)
    executed = sum(1 for r in records if r.get("executed"))
    optimal = sum(1 for r in records if r.get("status") == 0)
    matched = sum(1 for r in records if r.get("obj_match") is True)

    lines = []
    lines.append("# Extended-IR → SciPy solver — evaluation report\n")
    lines.append(f"IR files: {n} | validated: {validated} | compiled: {compiled} | "
                 f"executed: {executed} | optimal: {optimal} | obj==optimal_value: {matched}\n")
    lines.append("")
    lines.append("| instance | n_vars | n_con (eq/ub) | var types (c/i/b) | status | obj | optimal_value | match |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(records, key=lambda x: x.get("file", "")):
        if not r.get("validated"):
            lines.append(f"| {r['file']} | — | — | — | ERROR | — | — | — |")
            for e in r.get("errors", [])[:3]:
                lines.append(f"|  ↳ {e} | | | | | | | |")
            continue
        if "n_vars" not in r:
            lines.append(f"| {r['file']} | — | — | — | compile-fail | — | — | — |")
            for e in r.get("errors", [])[:3]:
                lines.append(f"|  ↳ {e} | | | | | | | |")
            continue
        vt = r["var_types"]
        obj = f"{r['obj']:.6g}" if isinstance(r.get("obj"), (int, float)) else "—"
        opt = f"{r['optimal_value']}" if r.get("optimal_value") is not None else "—"
        match = {True: "✓", False: "✗", None: "·"}[r.get("obj_match")]
        lines.append(f"| {r['name']} | {r['n_vars']} | {r['n_constraints']} "
                     f"({r['n_eq']}/{r['n_ub']}) | "
                     f"{vt['continuous']}/{vt['integer']}/{vt['binary']} | "
                     f"{r['status_msg']} | {obj} | {opt} | {match} |")

    lines.append("")
    lines.append("## Metrics")
    lines.append("")
    lines.append(f"- **结构解析率 (structural parse rate)**: {validated}/{n} = "
                 f"{validated / n:.3f}" if n else "-")
    lines.append(f"- **Solver execution rate**: {executed}/{n}")
    lines.append(f"- **数学模型正确率 (obj==optimal_value, over executed)**: "
                 f"{matched}/{executed}")
    lines.append(f"- **数学模型正确率 (obj==optimal_value, over compiled)**: "
                 f"{matched}/{compiled}")
    lines.append("- **变量类型准确率 / 约束结构准确率**: fidelity checks — see the "
                 "var-types and n_con(eq/ub) columns above, cross-checked by hand "
                 "against model.md / solve.py (no machine-readable ground truth).")
    lines.append("")
    return "\n".join(lines)


def main():
    files = sorted(glob.glob(os.path.join(GT_DIR, "*.json")))
    files = [f for f in files if os.path.basename(f) != "manifest.json"]
    if not files:
        print(f"No IR files found in {GT_DIR}")
        return
    records = [run_one(f) for f in files]

    md = report(records)
    print(md)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(md + "\n")
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"\nwrote {os.path.basename(REPORT_MD)} and {os.path.basename(REPORT_JSON)}")


if __name__ == "__main__":
    main()
