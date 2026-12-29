from pathlib import Path
import csv, os, json

os.chdir(Path(__file__).resolve().parents[2])
D = Path("experiments/phase12")
docs = Path("phase10/NL4Opt/docs")


def csvrows(n):
    return list(csv.DictReader((D / (n + ".csv")).open()))


def table(rows, keys, pct=()):
    def fmt(k, v):
        if k in pct:
            return f"{100 * float(v):.3f}"
        if "." in v and "_" not in v:
            try:
                return f"{float(v):.4f}"
            except ValueError:
                pass
        return v

    def line(items):
        return "| " + " | ".join(items) + " |"

    return "\n".join(
        [line(keys), line(["---"] * len(keys))]
        + [line([fmt(k, x[k]) for k in keys]) for x in rows]
    )


ner = csvrows("ner_comparison")
per = csvrows("per_label_metrics")
bylabel = [
    dict(
        method=r["method"],
        **{v["label"]: v["F1"] for v in per if v["method"] == r["method"]},
    )
    for r in ner
]


def scores(name):
    return table(
        csvrows(name),
        "method official native objective constraints full parse strict missing extra ms source".split(),
        "official native parse strict".split(),
    )


text = f"""# Phase 12 实验结果

**目前保留 N0。** 在 99 题 Dev 上，N3 的子词 F1 高了 0.069 个百分点，但一个词级实体也没有改变。N2 改变了 31 题的输入，整题多对 2 题，官方声明准确率却损失 1/390。相对历史全部 Gold 的 86.67%，N0 和 N3 仍差 10.51 个百分点。不能把这次 Dev 选择结果当作独立测试表现。

## 1　实体识别整体表现（%）

{table(ner, ["method", "P", "R", "F1", "macro"], ["P", "R", "F1", "macro"])}

N0 原模型，N1 纯最近邻，N2 固定混合，N3 动态门控，N4 加 O 救援，N5 换平衡库，N6 换最后四层均值。所有方法保留 CRF。

## 2　六类实体 F1（%）

{table(bylabel, list(bylabel[0]), list(bylabel[0])[1:])}

## 3　单因素与投票消融

N2–N4 同以 K=10、τ=0.07、λ=0.7 达到各自扫描内最高分，存在并列时取先试者。没有穷举联合最优。majority 和 weighted 均以投票替换全部内部发射。

{table(csvrows("hyperparameter_results"), ["id", "k", "tau", "weight", "F1"], ["F1"])}

## 4　门控及按题配对 bootstrap

coverage 为发射数值发生变化的内部子词占比，不代表标签翻转率。区间为按问题配对重采样 2000 次得到的 ΔF1 95% 百分位区间，单位为百分点。N2、N3 均不能排除零提升。

{table(ner, "method coverage ci_low ci_high new_tp lost_tp added_fp".split(), ["coverage", "ci_low", "ci_high"])}

## 5　误报与漏检

{table(ner, "method tp fp fn boundary_errors type_errors O_corrected entity_lost_O".split())}

边界错误统计同类相交但边界不同的误报，类型错误统计同位置异类，最后两列按子词计。完整逐题逐实体对照见 prediction_differences.jsonl。

## 6　UIUC 端到端

{scores("downstream")}

official 为 Phase 10 统一评价，native 为 UIUC 原生评价，均为百分数。objective 和 full 分母 99，constraints 分母 291。parse 为解析出非空目标，strict 为 XML 合法，单位 %。missing 和 extra 为官方 scorer 的 FN 和 FP，后者包含错误替换，不等于多生成的文本条数。ms 是生成阶段每题平均毫秒，source 表明实测来源。N3、N4 输入哈希相同，复用 N0。

## 7　工业冻结测试与全量诊断

{table([r for r in csvrows("industrial_ner") if r["method"] in ["I0", "I1", "I1_fixed"] and r["split"] in ["all", "test"]], "method split n mean_entities empty VAR OBJ_DIR OBJ_NAME CONST_DIR PARAM LIMIT".split())}

{table([r for r in csvrows("industrial_uiuc") if r["split"] in ["all", "test"]], "method split n strict_xml parser_returned nonempty_objective any_constraint".split())}

## 8　检索成本

{table(csvrows("retrieval_statistics"), list(csvrows("retrieval_statistics")[0]))}

主库净向量 363.56 MiB。Dev H1 邻居缓存约 9.1 MiB。首次 Dev 检索约 2.61 ms/题，Generation 约 1.01 ms/题。测量包含设备端归一化、矩阵乘法和 Top-K，不含投票、CRF、传输。不能直接作为完整系统增量延迟。

## 单类 Gold 干预，仅供诊断

{scores("oracle")}

O0 为 N0，O1–O6 依次替换 VAR、PARAM、LIMIT、CONST_DIR、OBJ_DIR、OBJ_NAME。删除目标类预测，保持其他类不变，依次添加不重叠的 Gold 跨度。冲突跳过数依次为 0、1、10、0、0、1。O7 引用 Phase 11 A3。修改前后分别保存于 N0_uiuc.jsonl 和 O*_uiuc.jsonl，冲突见 oracle_conflicts.jsonl。

CONST_DIR 对声明准确率的单类干预收益最大，增加 3.59 个百分点。OBJ_NAME 让目标正确数增加 10，整题增加 11。VAR 多匹配 11 条约束。PARAM 单独替换反而下降 1.54 个百分点。各类别存在交互和冲突，不能把单类收益相加，也不能把 Oracle 当成预测成绩。

## 复核图表

"""
for name in [
    "labels",
    "k",
    "tau",
    "weight",
    "similarity",
    "confidence",
    "end_to_end",
    "cases",
]:
    text += f"![{name}](../task1_retrieval/figures/{name}.png)\n\n"
(docs / "PHASE12_RESULTS.md").write_text(text.rstrip()+"\n")
