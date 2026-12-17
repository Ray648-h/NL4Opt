"""Item 8 (model-output semantic validation): analyse the WSL zero-shot output.

Reads the ``results_pred_*.json`` files produced by
``teamlong/evaluate_decode_mix.py`` (zero-shot, continuous-only checkpoint),
and answers three questions per strategy / sample:

  1. Does any generated declaration carry the V1 variable-domain token
     (``<VAR_TYPE>`` / ``[INTEGER]`` / ``[BINARY]`` / ``[CONTINUOUS]``)?
  2. What does the extended parser recover as ``var_types``?
  3. What is the semantic consequence -- i.e. is the integrality information
     (which the *reference* MILP needs) present at all in the model output?

Expected finding: the zero-shot checkpoint was trained on continuous-only
NL4Opt, so its vocabulary has none of the new domain tokens.  Every generated
declaration is therefore *continuous by omission* -- the model physically
cannot express integer/binary domains.  That is the "representation
insufficiency" this V1 experiment is designed to record, not to fake by
silently treating the variables as continuous.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_samples import build_samples
from declaration_xml import parse_xml
from validate_samples import REFERENCE, _lp_relaxation, solve_milp

RESULTS_DIR = Path(__file__).parent / "results"
STRATEGIES = ["greedy", "beam2", "constrained-beam2"]

VAR_TYPE_MARKERS = ("<VAR_TYPE>", "[INTEGER]", "[BINARY]", "[CONTINUOUS]")


def _has_var_type(text: str) -> bool:
    return any(m in text for m in VAR_TYPE_MARKERS)


def run() -> int:
    samples = {p.name: p for p in build_samples()}
    failures = 0

    print("=" * 78)
    print("ZERO-SHOT model output: variable-domain (V1) analysis")
    print("=" * 78)

    for strat in STRATEGIES:
        path = RESULTS_DIR / "zero_shot" / f"results_pred_{strat}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n### strategy = {strat}  metrics = {data['metrics']}")

        for doc_id, pred in zip(data["doc_ids"], data["pred_texts"]):
            problem = samples[doc_id]
            n_decl = pred.count("<DECLARATION>")
            has_vt = _has_var_type(pred)
            parsed = parse_xml(pred, problem.variables)
            vt = parsed["var_types"]
            print(f"\n  {doc_id}")
            print(f"    declarations generated : {n_decl}")
            print(f"    any VAR_TYPE token     : {has_vt}")
            print(f"    parsed var_types       : {vt or '(empty -> all continuous)'}")
            if has_vt or vt:
                failures += 1

    # ---- semantic consequence vs the reference MILP ----------------------- #
    print("\n" + "=" * 78)
    print("Semantic consequence: continuous-by-omission vs reference MILP")
    print("=" * 78)
    from industrial_adapter import spec_to_jsonl
    from declaration_xml import parse_jsonl_content
    for problem in samples.values():
        name = problem.name
        ref_opt, direction, expect_gap = REFERENCE[name]
        canonical = parse_jsonl_content(spec_to_jsonl(problem)[name])
        milp_opt, _ = solve_milp(canonical)
        lp_opt = _lp_relaxation(canonical)
        gap = abs(lp_opt - milp_opt) > 1e-6
        print(f"\n  {name}  (reference MILP optimum {milp_opt}, direction {direction})")
        print(f"    continuous LP relaxation : {lp_opt:.4f}")
        print(f"    integrality gap          : {'present' if gap else 'absent'}"
              f"  (expected {'present' if expect_gap else 'absent'})")
        print(f"    -> the model output carries NO domain declaration, so the")
        print(f"       solver can only see the continuous program. For the integer")
        print(f"       sample this *changes* the optimum; for the binary sample the")
        print(f"       LP happens to be integral (negative control).")

    print("\n" + "=" * 78)
    print("PASS" if failures == 0 else f"FAIL ({failures} checks)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run())
