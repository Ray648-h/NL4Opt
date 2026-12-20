"""
Targeted longer-time re-solve for instances whose 300s run was solver-limited.

Reuses the exact same IRs + compiler + solver as ir_eval.py, but with a longer
time_limit, to check whether the suboptimal results were purely a HiGHS search
limitation (the IRs themselves already passed structure/type fidelity).

Prints one line per instance as it finishes (flushed), so a background run can
be monitored. Additive; does not touch ir_eval_report.*.
"""
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir_schema import load_ir, validate
from ir_compiler import compile_ir
from ir_solve import solve

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(HERE, "results", "ir_groundtruth")

INSTANCES = ["30n20b8", "gen-ip016", "ex9"]
TIME_LIMIT = 900.0


def main():
    out_path = os.path.join(HERE, "results", "ir_retry_report.txt")
    with open(out_path, "w", encoding="utf-8") as outf:
        for name in INSTANCES:
            p = os.path.join(GT, name + ".json")
            ir = load_ir(p)
            errs = validate(ir)
            if errs:
                line = f"{name}: VALIDATE ERR {errs}"
                print(line, flush=True)
                outf.write(line + "\n"); outf.flush()
                continue
            instance_dir = os.path.join(HERE, ir["instance"])
            t0 = time.time()
            spec = compile_ir(ir, instance_dir)
            tc = time.time() - t0
            t0 = time.time()
            res = solve(spec, time_limit=TIME_LIMIT)
            ts = time.time() - t0
            opt = spec.optimal_value
            match = ""
            if opt is not None and isinstance(res.obj, (int, float)):
                tol = 1e-4 * max(1.0, abs(float(opt)))
                match = "✓" if abs(res.obj - float(opt)) <= tol else "✗"
            line = (f"{name}: n_vars={spec.n_vars} n_con={spec.n_constraints} "
                    f"compile={tc:.1f}s solve={ts:.1f}s status={res.status_msg} "
                    f"obj={res.obj!r} optimal={opt} {match}")
            print(line, flush=True)
            outf.write(line + "\n"); outf.flush()
    print(f"wrote {os.path.basename(out_path)}")


if __name__ == "__main__":
    main()
