"""Restricted indexed linear IR. No expression evaluation."""

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

DOMAINS = ("BINARY", "INTEGER", "CONTINUOUS")
OPS = ("=", "<=", ">=")


@dataclass
class Linear:
    source: str
    sense: str
    # Each item has domain, lower, upper (None for +inf), objective coefficient.
    variables: dict[str, list]
    # Each row has comparator, RHS and sparse coefficient map.
    rows: dict[str, list]
    provenance: dict

    def validate(self):
        def finite(v):
            return type(v) in (int, float) and math.isfinite(v)

        if not self.variables or self.sense not in ("MAXIMIZE", "MINIMIZE"):
            raise ValueError("unsupported objective")
        for name, (kind, lo, hi, c) in self.variables.items():
            if not name or kind not in DOMAINS or not finite(lo) or not finite(c):
                raise ValueError("invalid variable")
            if hi is not None and (not finite(hi) or hi < lo):
                raise ValueError("invalid bounds")
            if kind == "BINARY" and (lo, hi) != (0, 1):
                raise ValueError("binary bounds")
        for op, rhs, terms in self.rows.values():
            if (
                op not in OPS
                or not finite(rhs)
                or terms.keys() - self.variables.keys()
                or not all(map(finite, terms.values()))
            ):
                raise ValueError("unsupported constraint")
        return self

    def symbolic(self):
        self.validate()
        return dict(
            source=self.source,
            provenance=self.provenance,
            I=list(self.variables),
            J=list(self.rows),
            domain_bounds={i: v[:3] for i, v in self.variables.items()},
            c={i: v[3] for i, v in self.variables.items()},
            A={j: r[2] for j, r in self.rows.items()},
            b={j: r[1] for j, r in self.rows.items()},
            op={j: r[0] for j, r in self.rows.items()},
            sense=self.sense,
            objective="sum(i in I,c[i]*x[i])",
            family="forall j in J: sum(i in I,A[j,i]*x[i]) op[j] b[j]",
        )

    @classmethod
    def expand(cls, s):
        obj = cls(
            s["source"],
            s["sense"],
            {i: [*s["domain_bounds"][i], s["c"][i]] for i in s["I"]},
            {j: [s["op"][j], s["b"][j], s["A"][j]] for j in s["J"]},
            s["provenance"],
        )
        if obj.symbolic() != s:
            raise ValueError("unsupported or inconsistent symbolic IR")
        return obj

    def xml(self):
        root = ET.Element("IndustrialLinear")
        for k, v in asdict(self.validate()).items():
            ET.SubElement(root, k).text = json.dumps(v, allow_nan=False)
        return ET.tostring(root, encoding="unicode")

    @classmethod
    def parse(cls, text):
        root = ET.fromstring(text)
        if root.tag != "IndustrialLinear" or len(set(x.tag for x in root)) != len(root):
            raise ValueError("unsupported XML")
        return cls(**{x.tag: json.loads(x.text) for x in root}).validate()

    def check(self, x):
        if x.keys() != self.variables.keys() or not all(map(math.isfinite, x.values())):
            raise ValueError("invalid assignment")
        errors = [0.0]
        for i, (k, l, u, c) in self.variables.items():
            errors.extend(
                [
                    l - x[i],
                    x[i] - u if u is not None else 0,
                    abs(x[i] - round(x[i])) if k != "CONTINUOUS" else 0,
                ]
            )
        for op, b, a in self.rows.values():
            d = math.fsum(x[i] * v for i, v in a.items()) - b
            errors.append({"=": abs(d), "<=": d, ">=": -d}[op])
        return max(errors), math.fsum(x[i] * v[3] for i, v in self.variables.items())

    def solve(self, seconds=10, target=None):
        self.validate()
        col = {k: i for i, k in enumerate(self.variables)}
        kind, lo, hi, c = zip(*self.variables.values())
        rr, cc, vv, lb, ub = [], [], [], [], []
        for j, (op, b, a) in enumerate(self.rows.values()):
            lb.append(-np.inf if op == "<=" else b)
            ub.append(np.inf if op == ">=" else b)
            for k, v in a.items():
                rr.append(j)
                cc.append(col[k])
                vv.append(v)
        A = coo_matrix((vv, (rr, cc)), shape=(len(lb), len(c))).tocsc()
        sign = 1 if self.sense == "MINIMIZE" else -1
        res = milp(
            sign * np.array(c),
            integrality=[int(k != "CONTINUOUS") for k in kind],
            bounds=Bounds(lo, [np.inf if x is None else x for x in hi]),
            constraints=LinearConstraint(A, lb, ub),
            options=dict(time_limit=seconds, mip_rel_gap=0.0),
        )
        out = dict(
            status=["OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "UNBOUNDED", "ERROR"][
                res.status
            ],
            shape=A.shape,
            nnz=A.nnz,
            target=target,
            message=res.message,
        )
        if res.x is not None:
            x = dict(zip(col, res.x.tolist()))
            error, value = self.check(x)
            out.update(
                solution=x,
                violation=error,
                feasible=error <= 1e-6,
                value=value,
                gap=None if target is None else value - target,
            )
            if error > 1e-6:
                out["status"] = "ERROR"
        return out
