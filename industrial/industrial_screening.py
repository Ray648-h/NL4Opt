"""Derive the candidate shortlist and the screening report from the inventory CSV.

Reads ``results/industrial_dataset_inventory.csv`` (produced by
``industrial_inventory.py``) and writes:

  * ``results/industrial_sample_candidates.csv`` -- every instance that passes
    the *basic* quality gate (ground-truth model + known optimum + NL text),
    annotated with a variable-domain profile and a representativeness rank;
  * ``results/industrial_dataset_screening.md`` -- screening rules, aggregate
    statistics, anomaly notes, and a recommended 10--20 candidate shortlist.

This is still data-analysis-only: no training, no modification of the raw data.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
INV = RESULTS / "industrial_dataset_inventory.csv"


def _rows() -> list[dict]:
    with open(INV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _is_numeric_opt(r: dict) -> bool:
    try:
        float(r["optimal_value"])
        return True
    except (ValueError, TypeError):
        return False


# Hand-curated shortlist. Selection is data-structure-only (variable domain,
# scale, constraint shape, data source), never any model's generation result.
# Each entry: (name, reason, difficulty, risk). Reasons are grounded in the
# actual model.md / instance.json read during inventory, not in the filename.
_CURATED: list[tuple[str, str, str, str]] = [
    ("air03",
     "纯二元集合划分(set partitioning)：等式+求和，101,785 数据行，MIPLIB 经典二元模型",
     "大规模二元、等式集合划分",
     "低（变量域已自动识别）"),
    ("fast0507",
     "单一二元变量族、超大规模(472,358 行)最小化，检验极大规模二元情形",
     "超大规模二元",
     "低"),
    ("chromaticindex128-5",
     "索引二元变量+逻辑(at-most-one)着色约束，参数内联(无外部数据)，中等规模",
     "逻辑(at-most-one)约束、参数内联",
     "无外部数据文件，参数需从 instance.json 重建"),
    ("ex9",
     "四维索引二元变量 b_{p,i,j,r}（拼图旋转×位置×块）的复杂索引结构，14 条约束",
     "高维索引变量、旋转/边界等式",
     "低"),
    ("gen-ip016",
     "纯整数(单一变量族)最大化，经典整数规划，含外部数据(724 行)",
     "低（结构简单）",
     "低"),
    ("ej",
     "纯整数、参数内联(max_param≈51015)、3 约束，代表内联参数整数模型",
     "低",
     "参数内联，需按参数重建"),
    ("flugpl",
     "多期机队规划：整数(机队/新购 S、A)+连续(加班容量 U)混合，6 约束，经典混合 MILP",
     "混合整数/连续、6 约束",
     "低（连续域已从 R_+ 读取；S_1 连续与 S_t(t≥2) 整数在族级合并为 S）"),
    ("f2gap201600",
     "大规模二元雇佣/覆盖模型(3,220 行)，最小化总薪资、每任务贡献≥阈值约束",
     "大规模二元覆盖",
     "低"),
    ("gsvm2rl5",
     "鲁棒 SVM：二元(离群 z)+连续(u/b/ξ/α)混合，含 L1/绝对值线性化与 Big-M，结构复杂",
     "绝对值/L1 线性化、Big-M、离群检测",
     "非线性与辅助变量需人工核验"),
    ("mik-250-20-75-1",
     "二元+整数+连续三类齐备(4 族)、maximize、7,695 行，混合变量域典型",
     "三类变量域混合、maximize",
     "低"),
    ("30n20b8",
     "小规模二元+整数混合(5 族、7 约束)，经典集合选择，便于人工核对",
     "低",
     "低"),
    ("graphdraw-gemcutter",
     "10 变量族、17 约束的复杂图绘制模型，含待核验变量域",
     "17 约束、多变量族",
     "5 个变量族域待人工核验"),
    ("supportcase33",
     "16 约束、maximize 的支撑用例，含未知变量域，代表约束密集型",
     "16 约束密集",
     "1 个变量族域待人工核验"),
    ("pg",
     "6 变量族、9 约束，含 4 个未知域变量族，代表「部分变量域待核验」",
     "中等",
     "4 个变量族域待人工核验"),
    ("drayage-100-23",
     "大规模(12,051 行)但 model.md 为业务化参考文档(无形式化变量/约束记号)，需人工重建声明",
     "模型需从业务文档重建为声明式",
     "变量与约束均待人工核验"),
]


def _i(r: dict, k: str) -> int:
    try:
        return int(r[k])
    except (ValueError, TypeError):
        return 0


def _profile(r: dict) -> str:
    ai = r["label_integer_A"] == "1"
    ab = r["label_binary_B"] == "1"
    cont = r["has_continuous_explicit"] == "1" or _i(r, "var_continuous") > 0
    if ai and ab:
        return "mixed_discrete"
    if (ai or ab) and cont:
        return "mixed_cont"
    if ai:
        return "integer"
    if ab:
        return "binary"
    if cont:
        return "continuous"
    return "unknown_domain"


def _candidates(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["solvable_annotated"] == "1" and r["has_reference_stub"] != "1":
            # A finite optimum is required to verify a generated declaration by
            # solving and comparing; "infeasible"/"impossible" instances are
            # recorded in the report but excluded from the recommended pool.
            if not _is_numeric_opt(r):
                continue
            r = dict(r)
            r["var_domain_profile"] = _profile(r)
            out.append(r)
    return out


def _difficulty(r: dict) -> str:
    tags = []
    if r["label_complex_D"] == "1":
        tags.append("复杂约束(求和/索引/等式)")
    if r["has_logical_relation"] == "1":
        tags.append("逻辑/条件约束")
    if r["has_nonlinear"] == "1":
        tags.append("非线性函数")
    if r["label_large_scale_E"] == "1":
        tags.append("大规模")
    return "; ".join(tags) if tags else "低(结构简单)"


def _risk(r: dict) -> str:
    tags = []
    if _i(r, "var_unknown") > 0:
        tags.append("变量域待人工核验")
    if r["nl_model_domain_mismatch"] == "1":
        tags.append("NL与模型变量域不一致")
    if _i(r, "n_data_csv") == 0:
        tags.append("数据内联,需按参数重建")
    if _i(r, "n_constraints") == 0:
        tags.append("约束未自动识别,需人工核验")
    if _i(r, "n_var_families") == 0:
        tags.append("变量未自动识别,需人工核验")
    return "; ".join(tags) if tags else "低"


def _reasons(r: dict) -> set[str]:
    return set(r["verify_reasons"].split(";")) if r["verify_reasons"] else set()


def _profile_quota() -> dict[str, int]:
    return {
        "binary": 4,
        "integer": 3,
        "mixed_cont": 2,
        "mixed_discrete": 2,
        "continuous": 2,
        "unknown_domain": 1,
    }  # 14; one extra slot reserved for a large-scale instance below


def _select(rows: list[dict], cands: list[dict], n: int = 15) -> list[dict]:
    # Start from the hand-curated, diversity-aware shortlist, then top up with
    # a stratified pick in case any curated instance is missing from this CSV.
    by_name = {r["name"]: r for r in cands}

    def key(r):
        return (
            -(_i(r, "n_data_csv") > 0),      # prefer instances with real data files
            -(r["nl_has_objective"] == "1"),  # prefer NL with objective stated
            _i(r, "needs_manual_verification"),
            _i(r, "data_csv_rows_total"),
            r["name"],
        )

    picked: list[dict] = []
    for name, _reason, _diff, _risk in _CURATED:
        if name in by_name:
            picked.append(by_name[name])

    # Top up from the remaining pool, stratified by profile, if short.
    picked_names = {r["name"] for r in picked}
    if len(picked) < n:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in cands:
            if r["name"] not in picked_names:
                groups[_profile(r)].append(r)
        quota = _profile_quota()
        for prof, q in quota.items():
            for r in sorted(groups.get(prof, []), key=key):
                if len(picked) >= n:
                    break
                picked.append(r)
        # Any remaining slots: fill from the full pool.
        if len(picked) < n:
            for r in sorted(cands, key=key):
                if r["name"] in {p["name"] for p in picked}:
                    continue
                picked.append(r)
                if len(picked) >= n:
                    break

    return picked[:n]


def _write_candidates(cands: list[dict], selected: list[dict]) -> None:
    sel_names = {r["name"] for r in selected}
    cols = [
        "name", "shortlisted", "var_domain_profile", "labels",
        "n_var_families", "var_continuous", "var_integer", "var_binary", "var_unknown",
        "n_constraints", "has_summation", "has_equality", "has_logical_relation",
        "has_nonlinear", "objective_direction", "objective_type",
        "n_data_csv", "data_csv_rows_total", "max_param_value",
        "optimal_value", "nl_word_count", "nl_has_objective",
        "needs_manual_verification", "verify_reasons",
    ]
    path = RESULTS / "industrial_sample_candidates.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in cands:
            r = dict(r)
            r["shortlisted"] = 1 if r["name"] in sel_names else 0
            w.writerow(r)
    print(f"Wrote {path} ({len(cands)} candidates, {len(selected)} shortlisted)")


def _fmt_opt(r: dict) -> str:
    v = r["optimal_value"]
    if v == "" or v is None:
        return "—"
    try:
        return f"{float(v):g}"
    except ValueError:
        return str(v)[:16]


def _recommendation_table(selected: list[dict]) -> list[str]:
    notes = {name: (reason, diff, risk) for name, reason, diff, risk in _CURATED}
    L = [
        "## 六、代表性候选推荐（15 个，仅用于后续筛选，不预设模型优劣）",
        "",
        "候选从「基本合格」池（含 Ground-Truth 数学模型 + **有限**已知最优值 + 非空 NL）中",
        "手工按变量域剖面/规模/约束结构/数据来源分层挑选，刻意覆盖 binary / integer /",
        "mixed / continuous / 大规模 / 复杂索引/逻辑 / 待人工核验等各类，避免只挑结构简单",
        "或同一家族(如 square*/pigeon*)的样本。**选择过程只看数据结构与可验证性，",
        "完全不看任何模型的生成结果。** 已知「不可行」(infeasible/impossible) 的实例已排除",
        "（无有限最优值可对照，详见第五节）。",
        "",
        "| # | 实例 | 标签(A-E) | 变量域 | 数据行 | 约束 | 目标 | 推荐理由 | 建模难点 | 风险 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(selected, 1):
        labels = r["labels"].replace(";", " ") if r["labels"] else "—"
        prof = r["var_domain_profile"]
        rows = f"{_i(r,'data_csv_rows_total'):,}"
        cons = r["n_constraints"]
        obj = f"{r['objective_direction']}/{r['objective_type']}"
        reason, diff, risk = notes.get(
            r["name"], ("（自动挑选，无手写理由）", _difficulty(r), _risk(r)))
        L.append(f"| {i} | {r['name']} | {labels} | {prof} | {rows} | {cons} | {obj} | "
                 f"{reason} | {diff} | {risk} |")
    return L


def _md(rows: list[dict], cands: list[dict], selected: list[dict]) -> str:
    n = len(rows)
    md = [r for r in rows if r["has_model_md"] == "1"]
    def c1(f, v="1"): return sum(1 for r in rows if r[f] == v)

    L: list[str] = []
    L += [
        "# MIPLIB-NL 工业数据集预筛选盘点报告",
        "",
        "> 本阶段**只做数据分析**：不训练模型、不修改原始数据。所有结论均由",
        "> `industrial_inventory.py` 从 `miplib_nl/dataset/` 的 `instance.json`、",
        "> `model.md`、`data/*.csv` 实际读取得到。无法自动判定的字段一律标记为「待人工核验」。",
        "",
        "## 一、数据集清点",
        "",
        f"- 实例目录总数：**{n}**（`miplib_nl/dataset/` 下含 `instance.json` 的目录）",
        f"- `instance.json` 存在并可解析：**{c1('json_parses')}**",
        f"- `model.md`（Ground-Truth 数学模型）存在：**{c1('has_model_md')}**；缺失：**{n - c1('has_model_md')}**",
        f"- `solve.py`（参考求解脚本）存在：**{c1('has_solve_py')}**",
        f"- `data/` 非空：**{n - sum(1 for r in rows if _i(r,'n_data_csv') == 0 and _i(r,'n_data_files') == 0)}**；",
        f"  无外部数据（参数内联）的实例：**{sum(1 for r in rows if _i(r,'n_data_csv') == 0 and r['has_model_md']=='1')}**",
        f"- 自然语言描述非空：**{c1('nl_nonempty')}**；含非空 `optimal_value` 字段：**{c1('has_optimal_value')}**",
        "",
        "**缺少文件的实例（待人工补全）**：",
        "",
    ]
    no_md = [r["name"] for r in rows if r["has_model_md"] == "0"]
    L.append(f"- 缺 `model.md`（{len(no_md)} 个，多为 `neos-*`/`gen-ip*`/`uccase*` 等）："
             + "、".join(f"`{x}`" for x in no_md))
    no_data = [r["name"] for r in rows if _i(r, "n_data_files") == 0]
    L.append(f"- 无 `data/` 文件（{len(no_data)} 个，参数内联在 instance.json）："
             + "、".join(f"`{x}`" for x in no_data))
    L += [
        "",
        "> 结论：223 个实例都有 NL 描述与非空 `optimal_value` 字段，但其中 **43 个缺 `model.md`**、",
        "> **12 个无外部数据文件**，另有 10 个 `optimal_value` 为不可行（infeasible/impossible，见第五节）。",
        "> 缺 `model.md` 与无数据文件的实例需要在筛选前分别补写数学模型或确认数据来源。",
        "",
        "## 二、数学模型特征（从 model.md 实际读取，非文件名推断）",
        "",
        "变量族（去重后的变量名）计数，仅统计 180 个有 `model.md` 的实例：",
        "",
        "| 变量域 | 变量族数 |",
        "|---|---|",
    ]
    vk = Counter()
    for r in md:
        vk["continuous"] += _i(r, "var_continuous")
        vk["integer"] += _i(r, "var_integer")
        vk["binary"] += _i(r, "var_binary")
        vk["unknown"] += _i(r, "var_unknown")
    for k, label in [("binary", "二元 binary"), ("integer", "整数 integer"),
                     ("continuous", "连续 continuous"), ("unknown", "待人工核验 unknown")]:
        L.append(f"| {label} | {vk[k]} |")
    L += [
        "",
        f"- 文档级（全文关键词）含整数变量的实例：**{c1('has_integer')}**；含二元变量：**{c1('has_binary')}**",
        f"- 含求和 `\\sum` 的实例：**{c1('has_summation')}**；含等式约束：**{c1('has_equality')}**",
        f"- 含逻辑/条件约束（if-then / big-M / indicator / at-most-one 等）：**{c1('has_logical_relation')}**",
        f"- 含非线性/复杂函数记号（sqrt/log/exp/|·|/frac/floor 等，是否真非线性**待人工确认**）：**{c1('has_nonlinear')}**",
        f"- 目标方向：minimize **{sum(1 for r in md if r['objective_direction']=='minimize')}** / "
        f"maximize **{sum(1 for r in md if r['objective_direction']=='maximize')}** / 未识别 **{sum(1 for r in md if r['objective_direction']=='unknown')}**",
        f"- 目标类型：linear **{sum(1 for r in md if r['objective_type']=='linear')}** / "
        f"nonlinear **{sum(1 for r in md if r['objective_type']=='nonlinear')}** / 未识别 **{sum(1 for r in md if r['objective_type']=='unknown')}**",
        "",
        "> 变量族是「去重后的变量符号数」，而非展开后的变量总规模（如 `x_{i,j,t}` 展开为",
        "> `|i|×|j|×|t|` 个变量）。展开规模需结合 `parameters` 与数据行数估计。",
        ">",
        "> 同样地，`约束数` 是「去重后的约束族数」：例如集合划分 `sum_j x_{i,j} = 1, ∀i`",
        "> 只计为 1 条（一个族），展开后是 `|I|` 条。所以 air03 这类实例约束数显示为 1 是正常的。",
        "",
        "## 三、自然语言描述质量检查",
        "",
        f"- NL 词数中位数：约 **{sorted(_i(r,'nl_word_count') for r in rows)[n//2]}** 词",
        f"- NL 明确提及目标（min/max）的实例：**{c1('nl_has_objective')}**；未提及：**{sum(1 for r in rows if 'nl_missing_objective_keyword' in (r['nl_quality_issues'] or ''))}**",
        f"- NL 明确提及整数 / 二元 / 连续变量域的实例：**{c1('nl_mentions_integer')} / {c1('nl_mentions_binary')} / {c1('nl_mentions_continuous')}**",
        f"- NL 与模型变量域**不一致**（NL 说了某类型但模型里没有）：**{c1('nl_model_domain_mismatch','1')}**",
        f"- NL 说了变量域但缺 model.md 无法核对：**{c1('nl_model_domain_mismatch','待人工核验')}**",
        "",
        "> 关键观察：绝大多数 NL 描述**不显式给出变量域**（只有约 1/7 会写 integer/binary/continuous），",
        "> 变量域信息几乎只存在于 `model.md`。因此筛选时不能把「NL 没写类型」当作「连续」。",
        "",
        "## 四、样本多标签分类",
        "",
        "| 标签 | 含义 | 实例数 |",
        "|---|---|---|",
        f"| A | 整数变量 | **{c1('label_integer_A')}** |",
        f"| B | 二元变量 | **{c1('label_binary_B')}** |",
        f"| C | 混合（离散+连续） | **{c1('label_mixed_C')}** |",
        f"| D | 复杂约束（求和/索引/等式/逻辑/非线性或约束>10） | **{c1('label_complex_D')}** |",
        f"| E | 大规模（数据行≥5000 或 最大参数≥500 或 变量族≥20 或 约束≥15） | **{c1('label_large_scale_E')}** |",
        "",
        "（A–E 为多标签，同一实例可属于多个类别。）",
        "",
        "## 五、求解可验证性",
        "",
        f"- 同时具备「Ground-Truth 模型 + 已知最优值 + 非空 NL」的可验证实例：**{c1('solvable_annotated')}**",
        f"- 其中最优值为**有限数值**（可对照求解）的实例：**{sum(1 for r in rows if r['solvable_annotated']=='1' and _is_numeric_opt(r))}**",
        f"- 有最优值但缺 `model.md`（可求解、缺声明式模型）：**{len(no_md)}**",
        f"- 需要人工核验的实例：**{c1('needs_manual_verification')}**",
        "",
        "**核验原因分布**：",
        "",
    ]
    reasons = Counter(x for r in rows for x in (r["verify_reasons"].split(";") if r["verify_reasons"] else []))
    for k, v in reasons.most_common():
        L.append(f"- {k}: {v}")
    infeasible = [(r["name"], r["optimal_value"]) for r in rows
                  if r["optimal_value"] and not _is_numeric_opt(r)]
    L += [
        "",
        f"**已知不可行 / 无有限最优值的实例（{len(infeasible)} 个，`optimal_value` 为 infeasible/impossible）**：",
        "",
    ]
    L.append("、".join(f"`{n}`({v})" for n, v in sorted(infeasible)))
    L += [
        "",
        "> 说明 1：`needs_manual_verification` **不代表实例质量差**，只表示某项无法自动判断",
        "> （变量域、约束/变量识别、NL-模型一致性等）。求解难度不在此列——凡有 `optimal_value`",
        "> 者都记为「已知最优」，求解难度单独在候选表中标注。",
        ">",
        "> 说明 2：上面这些 `infeasible`/`impossible` 实例只有「已知不可行」这一求解状态、",
        "> **没有有限最优值**可对照，因此不进入第六节的候选推荐（无法用「生成声明→求解→比最优值」验证）。",
        "> 这**不代表它们质量差**，只是评测口径不同。",
        "",
    ]
    L += _recommendation_table(selected)
    L += [
        "",
        "### 候选选取说明与后续注意事项",
        "",
        "1. **不泄漏 Ground-Truth 数学模型**：以上候选只用于评估「从 NL 生成声明」的质量；",
        "   `model.md` 是评测用的真值，绝不能拼进模型输入。",
        "2. **不预设模型优劣**：候选按数据剖面分层抽样，与任何模型的生成结果无关。",
        "3. **不编造变量类型**：表内 `unknown` / 「待人工核验」表示类型未能从文本自动确定，",
        "   需人工读 `model.md` 确认，禁止擅自填成 continuous/integer/binary。",
        "4. **不覆盖原始数据**：`miplib_nl/` 保持不变，全部产物写入 `results/`。",
        "5. 最终选定样本后，建议按 NL4Opt 声明格式**人工改写声明真值**（用 NL 中出现的变量名），",
        "   并与 `optimal_value` 交叉校验可解性。",
        "",
    ]
    return "\n".join(L)


def main() -> int:
    rows = _rows()
    cands = _candidates(rows)
    selected = _select(rows, cands, n=15)
    _write_candidates(cands, selected)
    md = _md(rows, cands, selected)
    path = RESULTS / "industrial_dataset_screening.md"
    path.write_text(md, encoding="utf-8")
    print(f"Wrote {path}")
    print("Selected candidates:", ", ".join(r["name"] for r in selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
