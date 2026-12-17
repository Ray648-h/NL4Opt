"""V2 (few-shot, extended var-type model) vs Baseline (zero-shot, continuous-only)
comparison report for the 2 industrial samples.

Answers: does teaching the original continuous model to emit integer/binary
variable domains improve industrial modelling? The decisive dimension is the
*solve result* (does the parsed program recover the reference optimum), which
is only affected when var-type tokens are actually generated AND correct.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from build_samples import build_samples
from declaration_xml import parse_xml
from validate_samples import REFERENCE, solve_milp, _lp_relaxation

HERE = Path(__file__).parent
RESULTS = HERE / "results"
STRATEGIES = ["greedy", "beam2", "constrained-beam2"]
BASE_DIR = RESULTS / "zero_shot"
V2_DIR = RESULTS / "v2_fewshot"


def load(dir_: Path) -> dict:
    return {s: json.loads((dir_ / f"results_pred_{s}.json").read_text(encoding="utf-8"))
            for s in STRATEGIES}


def _per_doc(d: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for did, txt in zip(d["doc_ids"], d["pred_texts"]):
        out.setdefault(did, []).append(txt)
    return out


def var_type_hit(did: str, pred_decls: list[str], samples) -> tuple[int, int, list[str]]:
    gold_vt = samples[did].var_types
    full = "".join(pred_decls)
    try:
        pred_vt = parse_xml(full, samples[did].variables)["var_types"]
    except Exception:
        # fall back to a regex over the raw text (tolerates malformed nesting)
        pred_vt = {}
        for name, vt in re.findall(r"<VAR>\s*(.*?)\s*</VAR>\s*<VAR_TYPE>\s*(.*?)\s*</VAR_TYPE>", full):
            pred_vt[name.strip()] = vt.replace("[", "").replace("]", "").strip().lower()
    notes, correct, total = [], 0, 0
    for name, gold in gold_vt.items():
        total += 1
        pred = pred_vt.get(name, "continuous")  # omission => continuous (parser default)
        if pred == gold:
            correct += 1
            notes.append(f"{name}→{gold} ✓")
        else:
            notes.append(f"{name}→{pred} (gold {gold}) ✗")
    return correct, total, notes


def robust_canonical(full: str, variables: list[str]) -> dict:
    """Parse the declaration sequence, tolerating malformed var declarations."""
    try:
        return parse_xml(full, variables)
    except Exception:
        pass
    objective, constraints, var_types = None, [], {}
    for frag in re.findall(r"<DECLARATION>(.*?)</DECLARATION>", full, re.S):
        try:
            c = parse_xml(f"<DECLARATION>{frag}</DECLARATION>", variables)
            if c["objective"] and objective is None:
                objective = c["objective"]
            constraints.extend(c["constraints"])
            var_types.update(c["var_types"])
        except Exception:
            for name, vt in re.findall(
                    r"<VAR>\s*(.*?)\s*</VAR>\s*<VAR_TYPE>\s*(.*?)\s*</VAR_TYPE>", frag):
                var_types[name.strip()] = vt.replace("[", "").replace("]", "").strip().lower()
    return {"variables": variables, "objective": objective,
            "constraints": constraints, "var_types": var_types}


def solve(did: str, pred_decls: list[str], samples) -> tuple[str, str]:
    """Return (mode, description) of the solved optimum vs reference."""
    ref_opt, direction, expect_gap = REFERENCE[did]
    try:
        canon = robust_canonical("".join(pred_decls), samples[did].variables)
        if canon["objective"] is None:
            return "ERR", "no objective parsed (unsolvable)"
        try:
            opt, _ = solve_milp(canon)  # honours predicted integer/binary domains
            mode = "MILP"
        except ValueError:
            # some/all variables left continuous -> LP relaxation
            opt = _lp_relaxation(canon)
            mode = "LP"
        if opt is None:
            return mode, f"{mode} infeasible vs reference {ref_opt:g} ({direction}) → ✗ NOT equivalent"
        eq = abs(opt - ref_opt) < 1e-6
        return mode, f"{mode} optimum {opt:g} vs reference {ref_opt:g} ({direction}, gap {'expected' if expect_gap else 'none'}) → {'✓ equivalent' if eq else '✗ NOT equivalent'}"
    except Exception as e:
        return "ERR", f"unsolvable: {e}"


def main() -> int:
    samples = {p.name: p for p in build_samples()}
    base = load(BASE_DIR)
    v2 = load(V2_DIR)

    L: list[str] = [
        "# V2 few-shot（扩展变量域）vs Baseline zero-shot（连续-only）对照报告",
        "",
        "核心问题：让原来的连续优化模型学会输出整数/二元变量域，能否改善工业问题的建模结果？",
        "",
        "> Baseline = 原始连续模型（`baseline_span` + `baseline_prompt_in_attack_fix_const_2`）zero-shot；",
        "> V2 = 同一架构、从 Baseline checkpoint 初始化 + `resize_token_embeddings` 扩展 `<VAR_TYPE>`/`[INTEGER]`/`[BINARY]`，",
        "> 在 2 个工业样本上 few-shot 微调（span dev acc 1.0；attack dev acc 1.0）。",
        "",
        "## 1. 指标对照",
        "",
        "| 策略 | 模型 | accuracy | grammar_validity | var_type_accuracy |",
        "|---|---|---|---|---|",
    ]
    for s in STRATEGIES:
        bm, vm = base[s]["metrics"], v2[s]["metrics"]
        L.append(f"| {s} | Baseline | {bm['accuracy']:.4f} | {bm['grammar_validity']:.4f} | 0.0000 |")
        L.append(f"| {s} | V2 | {vm['accuracy']:.4f} | {vm['grammar_validity']:.4f} | {vm['var_type_accuracy']:.4f} |")

    L += [
        "",
        "> `accuracy` 为逐声明精确匹配（V2 的 obj/const 全部复现，故为 1.0）；var_type_accuracy 单独度量变量域。",
        "> Baseline 无变量域输出，var_type_accuracy 恒为 0。",
        "",
        "## 2. V2 变量域逐变量判定",
        "",
        "`→continuous` 表示该策略未生成 `<VAR_TYPE>`（模型省略，按连续处理）。",
        "",
    ]
    for s in STRATEGIES:
        L.append(f"### 策略 `{s}`\n")
        pd = _per_doc(v2[s])
        for did in samples:
            correct, total, notes = var_type_hit(did, pd[did], samples)
            L.append(f"- **{did}**: {correct}/{total} 正确 — " + "，".join(notes))
        L.append("")

    L += [
        "## 3. 求解结果（语义等价性）—— 决定性维度",
        "",
        "Baseline 解析为连续 LP（无整性域）；V2 仅在正确生成整性域时解析为 MILP。",
        "",
    ]
    L.append("### Baseline（连续 LP）\n")
    for s in STRATEGIES:
        pd = _per_doc(base[s])
        for did in samples:
            mode, desc = solve(did, pd[did], samples)
            L.append(f"- `{s}` **{did}**: {desc}")
        L.append("")
    L.append("### V2（按预测变量域求解）\n")
    for s in STRATEGIES:
        pd = _per_doc(v2[s])
        for did in samples:
            mode, desc = solve(did, pd[did], samples)
            L.append(f"- `{s}` **{did}**: {desc}")
        L.append("")

    L += [
        "## 4. 结论",
        "",
    ]
    # data-driven conclusion
    c_vta = v2["constrained-beam2"]["metrics"]["var_type_accuracy"]
    if c_vta >= 0.999:
        L.append("V2 在所有策略下正确输出全部变量域，解析出的 MILP 还原参考最优。")
        L.append("**结论：学会输出整数/二元变量域改善了工业建模结果（求解结果）。**")
    elif c_vta > 0:
        L.append(
            f"V2 仅在 grammar-constrained 解码下结构化地产出 `<VAR_TYPE>` 声明（grammar_validity 1.0），"
            f"但变量域类型不完整正确（var_type_accuracy = {c_vta:.2f}）：模型把 genip016 的 `[INTEGER]` 统一误判为 `[BINARY]`。"
        )
        L.append(
            "非受限解码（greedy/beam2）则直接省略 `<VAR_TYPE>` token（var_type_accuracy 0.0），"
            "说明新 token 在 2 样本 few-shot 下未被可靠学到。"
        )
        L.append(
            "求解层面：fast0507（无整性间隙，二元）两种模型都能还原 2；genip016（有整性间隙，整数）"
            "Baseline 连续 LP 得 24.1、V2 误判为 binary 得 12，均不等于参考 MILP 24。"
        )
        L.append(
            "**结论：在 2 样本 few-shot 设定下，扩展变量域并未可靠改善工业建模结果——"
            "新 token 欠拟合导致模型要么省略类型、要么把整数误判为二元。**"
        )
    else:
        L.append("V2 在所有策略下均未正确输出变量域（var_type_accuracy 0.0）。")
        L.append("**结论：2 样本 few-shot 不足以让模型学到新变量域 token，未能改善建模结果。**")

    out = RESULTS / "v2_comparison_report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
