"""Generate the V1 zero-shot pred/gold comparison report (7 analysis dimensions).

Loads ``results/zero_shot/results_pred_*.json`` (from ``teamlong/evaluate_decode_mix.py``
in WSL), parses every generated declaration and its gold counterpart, judges
each of the 7 dimensions the report asks for, and writes a Markdown report to
``results/zero_shot/zero_shot_report.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_samples import build_samples
from declaration_xml import parse_xml
from validate_samples import REFERENCE, _lp_relaxation, solve_milp

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
STRATEGIES = ["greedy", "beam2", "constrained-beam2"]
VAR_TYPE_MARKERS = ("<VAR_TYPE>", "[INTEGER]", "[BINARY]", "[CONTINUOUS]")


def _f(x: str | float | None) -> float:
    """Coerce a term/limit string (or number) to float for comparison."""
    if x is None:
        return 0.0
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _judge_single(pred_text: str, gold_text: str, variables: list[str]) -> dict:
    """Judge one (pred, gold) declaration pair across the report dimensions."""
    p = parse_xml(pred_text, variables)
    g = parse_xml(gold_text, variables)

    out: dict = {
        "is_objective": p["objective"] is not None,
        "var_type_present": any(m in pred_text for m in VAR_TYPE_MARKERS),
    }

    if p["objective"] is not None and g["objective"] is not None:
        po, go = p["objective"], g["objective"]
        missing = [v for v in variables if v not in po["terms"]]
        out["dir_ok"] = po["direction"] == go["direction"]
        out["name_ok"] = po["name"] == go["name"]
        out["terms_ok"] = all(
            _f(po["terms"].get(v)) == _f(go["terms"].get(v)) for v in variables
        ) and not missing
        out["dropped_vars"] = missing
        out["kind"] = "objective"
    elif p["constraints"] and g["constraints"]:
        pc, gc = p["constraints"][0], g["constraints"][0]
        out["dir_ok"] = pc["direction"] == gc["direction"]
        out["operator_ok"] = pc["operator"] == gc["operator"]
        out["limit_ok"] = _f(pc["limit"]) == _f(gc["limit"])
        out["type_ok"] = pc["type"] == gc["type"]
        out["terms_ok"] = all(
            _f(pc["terms"].get(v)) == _f(gc["terms"].get(v)) for v in variables
        )
        out["kind"] = "constraint"
    else:
        # pred/gold disagree on declaration kind -> everything fails
        out.update(dir_ok=False, name_ok=False, terms_ok=False, operator_ok=False,
                   limit_ok=False, type_ok=False, dropped_vars=[], kind="mismatch")
    return out


def _mk() -> list[str]:
    """Build the Markdown report and return its lines."""
    samples = {p.name: p for p in build_samples()}
    L: list[str] = []

    L += [
        "# Zero-shot 完整对照报告（V1 第 6 / 8 项）",
        "",
        "模型：NL4Opt Task 2 连续-only 复现 checkpoint（Team Long 架构），",
        "`baseline_span`（目标生成）+ `baseline_prompt_in_attack_fix_const_2`（约束生成），",
        "`teamlong/evaluate_decode_mix.py` 混合解码。测试集：`industrial/results/samples.jsonl`（2 个手工",
        "降维自 MIPLIB-NL 的样本）。参考模型 = 手工 MILP 暴力求解（`validate_samples.py`）。",
        "",
        "> 结论先行：**18/18 条生成声明均无变量域 token**（`<VAR_TYPE>` / `[INTEGER]` /",
        "> `[BINARY]`），词表未扩展导致整性信息物理上不可表达；目标函数方向/名称基本正确，",
        "> 但约束方向、类型、系数在零-shot OOD 下普遍失真。",
        "",
        "## 1. 总览指标",
        "",
        "| 策略 | accuracy | parse_rate | grammar_validity |",
        "|---|---|---|---|",
    ]

    # strategy metrics
    metrics = {}
    for s in STRATEGIES:
        d = json.loads((RESULTS_DIR / "zero_shot" / f"results_pred_{s}.json").read_text(encoding="utf-8"))
        metrics[s] = d
        m = d["metrics"]
        L.append(f"| {s} | {m['accuracy']:.4f} | {m['parse_rate']:.4f} | {m['grammar_validity']:.4f} |")

    L += [
        "",
        "## 2. 逐条对照（pred vs gold）",
        "",
        "每格 `✓/✗` 依次为 7 个维度中适用项的判定；`—` 表示该条不适用。",
        "",
    ]

    # per-sample, per-declaration comparison for each strategy
    for s in STRATEGIES:
        d = metrics[s]
        L.append(f"### 策略 `{s}`\n")
        by_doc: dict[str, list] = {}
        for did, pred, gold in zip(d["doc_ids"], d["pred_texts"], d["gold_texts"]):
            by_doc.setdefault(did, []).append((pred, gold))
        for did in samples:
            L.append(f"#### {did}\n")
            L.append("| # | 类型 | 变量域 | 目标方向 | 目标名 | 目标系数 | 约束方向 | 算子 | 上限值 | 约束类型 | 约束系数 | 解析 |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for i, (pred, gold) in enumerate(by_doc[did], 1):
                j = _judge_single(pred, gold, samples[did].variables)
                if j["kind"] == "objective":
                    row = (
                        f"| {i} | 目标 | {'✓' if j['var_type_present'] else '✗'} "
                        f"| {'✓' if j['dir_ok'] else '✗'} | {'✓' if j['name_ok'] else '✗'} "
                        f"| {'✓' if j['terms_ok'] else '✗'} | — | — | — | — | — "
                        f"| ✓ |"
                    )
                    if j.get("dropped_vars"):
                        row += f"（丢变量 {', '.join(j['dropped_vars'])}）"
                    L.append(row)
                else:
                    L.append(
                        f"| {i} | 约束 | {'✓' if j['var_type_present'] else '✗'} "
                        f"| — | — | — | {'✓' if j['dir_ok'] else '✗'} "
                        f"| {'✓' if j['operator_ok'] else '✗'} | {'✓' if j['limit_ok'] else '✗'} "
                        f"| {'✓' if j['type_ok'] else '✗'} | {'✓' if j['terms_ok'] else '✗'} "
                        f"| ✓ |"
                    )
            L.append("")
        L.append("")

    # raw pred/gold for the representative (greedy) strategy
    L += [
        "## 3. 代表策略 raw 声明（greedy）",
        "",
        "三策略仅在细节上不同（见 §2 表）：genip016 第 2 条约束方向 `must not go above`，"
        "`beam2` 误生成 `cannot exceed`（greedy / constrained 正确）；fast0507 约束，"
        "`constrained-beam2` 把约束项强制截断为 `[for] VAR`（无系数），greedy / beam2 保留了系数。"
        "其余声明三策略一致。",
        "",
    ]
    d = metrics["greedy"]
    for did in samples:
        L.append(f"### {did}\n")
        for pred, gold in by_doc[did] if False else zip(
            [x[0] for x in zip(d["pred_texts"], d["doc_ids"]) if x[1] == did],
            [x[0] for x in zip(d["gold_texts"], d["doc_ids"]) if x[1] == did],
        ):
            L.append("```")
            L.append("GOLD " + gold)
            L.append("PRED " + pred)
            L.append("```")
        L.append("")

    # dimension summary
    L += [
        "## 4. 七个分析维度汇总",
        "",
        "| 维度 | 问题 | 结果 |",
        "|---|---|---|",
        "| 变量类型 | 是否识别 INTEGER / BINARY？ | **否**。18/18 条无变量域 token，解析 `var_types` 全空 → 整性丢失 |",
        "| 目标函数 | 方向 / 变量正确？ | 方向、名称 2/2 全对；系数：整数样本全对，二元样本丢 `Package C` |",
        "| 约束方向 | 上/下限正确？ | 整数样本：greedy/constrained 2/2、beam2 1/2（`must not go above`→`cannot exceed`）；二元样本：三种策略均 1/2（`a minimum of`→`at least`） |",
        "| 约束结构 | 类型正确？ | 整数样本 2/2 对；二元样本 0/2（`LINEAR` 错成 `LOWER_BOUND`） |",
        "| 约束系数 | 系数-变量对应正确？ | 整数样本 0/2 全错（把约束名 `rack footprint`/`thermal load` 幻觉成变量并串位）；二元样本 greedy/beam2 1/2、constrained 0/2（约束项被截断） |",
        "| 解析结果 | 能否通过 Parser？ | parse_rate 1.0；grammar_validity greedy/beam2 0.67、constrained 1.0 |",
        "| 求解结果 | 与参考模型语义等价？ | **否**。两层原因见 §5 |",
        "",
        "## 5. 求解结果（语义等价性）",
        "",
    ]

    # solve-equivalence section
    from industrial_adapter import spec_to_jsonl
    from declaration_xml import parse_jsonl_content
    for problem in samples.values():
        name = problem.name
        ref_opt, direction, expect_gap = REFERENCE[name]
        canonical = parse_jsonl_content(spec_to_jsonl(problem)[name])
        milp_opt, _ = solve_milp(canonical)
        lp_opt = _lp_relaxation(canonical)
        gap = abs(lp_opt - milp_opt) > 1e-6
        L.append(f"### {name}\n")
        L.append(f"- 参考 MILP 最优：**{milp_opt:g}**（{direction}）；连续 LP 松弛：**{lp_opt:g}**")
        L.append(f"- 整性间隙：{'存在' if gap else '不存在'}（{'预期存在' if expect_gap else '负对照'}）")
        if gap:
            L.append(
                f"- 语义等价性：**不等价**。模型输出无 `[INTEGER]`，求解器只能看到连续程序，"
                f"最优值 {lp_opt:g} ≠ 参考 {milp_opt:g}。此外零-shot 约束系数失真（幻觉变量名），"
                f"生成的约束程序本身不是合法 LP，无法还原出参考模型。"
            )
        else:
            L.append(
                f"- 语义等价性：**数值上恰好一致**（负对照）。该 LP 松弛恰好整性，"
                f"缺 `[BINARY]` 不改变最优值——说明「二进制域信息丢失」在无间隙问题时"
                f"可能被掩盖，必须用带间隙的整数样本才能暴露。"
            )
        L.append("")

    L.append("> 结论：zero-shot 连续模型**无法表达**整数/二元变量域（表示能力不足），")
    L.append("> 且 OOD 下约束结构/系数失真。few-shot（`resize_token_embeddings` 后微调）是")
    L.append("> V1 之外、能让模型学习新变量域 token 的后续步骤。")

    return L


def run() -> int:
    lines = _mk()
    out = RESULTS_DIR / "zero_shot" / "zero_shot_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
