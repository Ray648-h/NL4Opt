# Extended-IR → SciPy solver — evaluation report

IR files: 6 | validated: 6 | compiled: 6 | executed: 6 | optimal: 2 | obj==optimal_value: 3


| instance | n_vars | n_con (eq/ub) | var types (c/i/b) | status | obj | optimal_value | match |
|---|---|---|---|---|---|---|---|
| 30n20b8 | 9831 | 514 (30/484) | 0/2/9829 | limit (iteration/time) | 353 | 302 | ✗ |
| ej | 3 | 1 (1/0) | 0/3/0 | limit (iteration/time) | 25508 | 25508 | ✓ |
| ex9 | 10404 | 306 (306/0) | 0/0/10404 | limit (iteration/time) | nan | 81 | · |
| f2gap201600 | 1600 | 20 (0/20) | 0/0/1600 | optimal | 76453 | 76453 | ✓ |
| flugpl | 18 | 18 (6/12) | 7/11/0 | optimal | 1.2015e+06 | 1201500.0 | ✓ |
| gen-ip016 | 28 | 24 (0/24) | 0/28/0 | limit (iteration/time) | 9454.82 | 9476.155197 | ✗ |

## Metrics

- **结构解析率 (structural parse rate)**: 6/6 = 1.000
- **Solver execution rate**: 6/6
- **数学模型正确率 (obj==optimal_value, over executed)**: 3/6
- **数学模型正确率 (obj==optimal_value, over compiled)**: 3/6
- **变量类型准确率 / 约束结构准确率**: fidelity checks — see the var-types and n_con(eq/ub) columns above, cross-checked by hand against model.md / solve.py (no machine-readable ground truth).

