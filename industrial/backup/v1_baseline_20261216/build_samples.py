"""Hand-constructed V1 compatibility samples (checklist item 5).

Two small, hand-reduced fragments of real MIPLIB-NL instances, chosen so they
are *fully expressible* in the extended declaration format (continuous format +
integer/binary variable-domain declarations):

  * ``genip016_procurement_2``  -- integer.  Reduced from ``gen-ip016``
    ("Investment Portfolio Optimization", max return under risk-vector caps,
    integer units).  2 integer variables, 2 linear <= constraints.

  * ``fast0507_crewcover_3``    -- binary.  Reduced from ``fast0507``
    (crew-package set covering, min cost, cover every task).  3 binary
    variables, 2 linear >= coverage constraints.

Both carry a verifiable optimum (see ``validate_samples.py``).  The integer
sample is deliberately built so the continuous LP relaxation (24.1) differs
from the integer optimum (24), proving the domain declaration is load-bearing.
"""

from __future__ import annotations

from pathlib import Path

from industrial_adapter import (
    GT,
    LT,
    LinConstraint,
    LinObjective,
    LinearProblem,
    spec_to_jsonl,
    write_jsonl,
)
from declaration_xml import render_xml


def build_samples() -> list[LinearProblem]:
    return [
        # ---- integer sample (gen-ip016, reduced) ------------------------- #
        LinearProblem(
            name="genip016_procurement_2",
            document=(
                "Find the maximum processing yield from acquiring two node "
                "classes. Each unit of Alpha yields 5 units of processing power, "
                "and each unit of Beta yields 7 units of processing power. The "
                "thermal load cannot exceed 10 units, with Alpha drawing 2 units "
                "each and Beta drawing 3 units each. The rack footprint must not "
                "go above 11 units, with Alpha using 4 units each and Beta using "
                "1 unit each. Each quantity must be a whole number."
            ),
            variables=["Alpha", "Beta"],
            objective=LinObjective(
                direction="maximum", name="processing yield",
                terms={"Alpha": 5.0, "Beta": 7.0},
            ),
            constraints=[
                LinConstraint(type="linear", operator=LT, limit=10.0,
                              direction="cannot exceed",
                              terms={"Alpha": 2.0, "Beta": 3.0}),
                LinConstraint(type="linear", operator=LT, limit=11.0,
                              direction="must not go above",
                              terms={"Alpha": 4.0, "Beta": 1.0}),
            ],
            mentions={"Alpha": ["Alpha"], "Beta": ["Beta"]},
            var_types={"Alpha": "integer", "Beta": "integer"},
        ),
        # ---- binary sample (fast0507, reduced) --------------------------- #
        LinearProblem(
            name="fast0507_crewcover_3",
            document=(
                "Select a subset of crew packages to cover every train task at "
                "the minimum total cost. Package A costs 1 unit, Package B costs "
                "2 units, and Package C costs 1 unit. The first task requires at "
                "least 1 package from Package A and Package B. The second task "
                "requires a minimum of 1 package from Package B and Package C."
            ),
            variables=["Package A", "Package B", "Package C"],
            objective=LinObjective(
                direction="minimum", name="total cost",
                terms={"Package A": 1.0, "Package B": 2.0, "Package C": 1.0},
            ),
            constraints=[
                LinConstraint(type="linear", operator=GT, limit=1.0,
                              direction="at least",
                              terms={"Package A": 1.0, "Package B": 1.0}),
                LinConstraint(type="linear", operator=GT, limit=1.0,
                              direction="a minimum of",
                              terms={"Package B": 1.0, "Package C": 1.0}),
            ],
            mentions={"Package A": ["Package A"], "Package B": ["Package B"],
                      "Package C": ["Package C"]},
            var_types={"Package A": "binary", "Package B": "binary",
                       "Package C": "binary"},
        ),
    ]


def run(results_dir: Path) -> list[LinearProblem]:
    samples = build_samples()
    results_dir.mkdir(parents=True, exist_ok=True)

    entries = [spec_to_jsonl(s) for s in samples]
    write_jsonl(entries, results_dir / "samples.jsonl")

    for s in samples:
        xml_path = results_dir / f"{s.name}.xml"
        xml_path.write_text(render_xml(s), encoding="utf-8")
        print(f"Wrote {xml_path}")

    return samples


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))
