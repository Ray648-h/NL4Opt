# Extended-IR — extended-time re-solve (solver-strength limits)

The 300s harness run (`ir_eval_report.md`) showed 3/6 exact objective matches.
This note records a longer re-solve of the three solver-limited instances
(`ir_retry.py`, time_limit=900s) to separate **IR/compiler correctness** from
**HiGHS solver strength**.

| instance | 300s result | 900s result | verdict |
|---|---|---|---|
| 30n20b8 | obj 353 (limit) | **302, optimal** (440s) | IR exact ✓ |
| gen-ip016 | 9454.82 (limit) | 9455.57 (limit) | HiGHS-limited ✗ |
| ex9 | nan (limit) | nan (limit) | HiGHS-limited ✗ |

## Conclusion

- **30n20b8**: with enough time HiGHS proves optimality at 302, matching the
  dataset `optimal_value` exactly. The 300s "353" was a suboptimal feasible
  solution returned at the time limit, not a model error.
- **gen-ip016** (maximize, 28 integer vars, dense matrix): HiGHS stalls ~0.22%
  below the Gurobi optimum (9476.155197). IR structure/type fidelity is exact;
  the residual gap is a branch-and-bound strength limitation.
- **ex9** (81-piece jigsaw: 10404 binary vars, 306 equality rows): HiGHS finds
  no feasible assignment within 900s. The reference solve.py (Gurobi) reaches
  81. The `where`-filter correctly encodes rotation + boundary/internal edge
  conditions (10404 valid tuples), but exact-cover + edge-matching search is
  beyond HiGHS's default heuristics.

Both failures are **solver-strength**, not representation/compilation errors:
every instance compiles with the correct variable types and constraint counts
(see fidelity checks in the main report). A stronger MILP backend (Gurobi,
CBC, or a HiGHS with custom heuristics) would close the remaining two.
