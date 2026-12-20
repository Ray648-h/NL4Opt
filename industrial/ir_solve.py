"""
Solve a compiled MilpSpec via scipy.optimize.milp (HiGHS-backed, zero-install).

Status mapping (scipy.optimize.milp):
    0 optimal; 1 iteration/time limit; 2 infeasible; 3 unbounded; 4 other.
We surface both the raw code and a human-readable string, and return the
objective value in the *model's* direction (negated back for maximize).
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import milp

from ir_compiler import MilpSpec

_STATUS_MSG = {
    0: "optimal",
    1: "limit (iteration/time)",
    2: "infeasible",
    3: "unbounded",
    4: "other (numerical/pre-solve error)",
}


@dataclass
class SolveResult:
    status: int
    status_msg: str
    obj: float
    success: bool
    message: str


def solve(spec: MilpSpec, time_limit: float = 300.0,
          mip_rel_gap: float = 1e-8) -> SolveResult:
    c = spec.c
    if spec.direction == "maximize":
        c = -c  # milp minimizes; negate and flip back on the result

    res = milp(
        c,
        integrality=spec.integrality,
        bounds=spec.bounds,
        constraints=spec.constraints,
        options={"time_limit": time_limit, "mip_rel_gap": mip_rel_gap, "disp": False},
    )

    obj = float(res.fun) if res.fun is not None else np.nan
    if spec.direction == "maximize":
        obj = -obj
    status = int(getattr(res, "status", -1))
    return SolveResult(
        status=status,
        status_msg=_STATUS_MSG.get(status, f"unknown({status})"),
        obj=obj,
        success=bool(getattr(res, "success", False)),
        message=str(getattr(res, "message", "")),
    )
