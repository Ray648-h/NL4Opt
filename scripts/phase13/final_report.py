from model_report import *
v=rows(D/'reports/visible.csv')
e=rows(D/'end_to_end/metrics.csv')
effects=rows(D/'reports/paired_da.csv')
def fmt(table,cols):
    return [{k:('%.3f'%float(r[k]) if '.' in str(r[k]) and k!='contrast' else r[k]) for k in cols} for r in table]
def block(data,keys):return md(fmt(data,keys.split()),keys.split())
def pct(a,keys):
    return [dict(x,**{k:'%.3f'%(100*float(x[k])) for k in keys.split()}) for x in a]
text=f"""# Phase 13 实验总表

## 结论与决策

**实体识别首选单个 DeBERTa，端到端首选先验证 DeBERTa 加上下文重排。** 第 6 轮 D1 完整实体 F1 为 91.23%，较 XLM-R 增加 2.18 个百分点，配对 95% 区间为 +1.19 到 +3.18。OBJ_NAME、CONST_DIR、VAR 分别提高 11.25、0.50、1.36 个百分点。PARAM、LIMIT、OBJ_DIR 略降。等权和按 Dev 调权均未超过 D1。

在相同 Greedy 配置下，D1 声明准确率 78.97%，整题正确 50。加入重排后 F1 组的完整实体分数降到 91.03%，声明准确率升至 79.49%，整题正确 51。两者仅差 2/390 的声明得分。重排又改变了候选解码方式，尚不能把收益单独归给检索。建议保留 D1 单模型对照，在独立数据上复验。

在 Beam 4 的 2×2 实验里，改进实体输入和联合方法相对基线都高 3.08 个百分点，联合差异的配对 95% 区间为 −1.50 到 +7.29。对改进输入加语法约束，严格 XML 从 94/99 升到 98/99，目标多对 1 个，约束少对 1 条，整题仍为 51。交互项 −0.51 个百分点。真实处理器参与解码，末步候选耗尽的空输出计为失败。优先调查题号 -2043853315 的长度与终止冲突。现有证据支持改善输出格式，尚不足以确认数学正确性有额外收益。

工业冻结测试的 10 个输入来自 5 个独立问题。D1 虽然 10 个输入都检出 VAR，但同时有 46 个疑似数字噪声跨度。五种方法在这一子集均无非空目标或严格合法 XML。先人工复核训练标注，再考虑迁移学习。全量 24 条结果仅供诊断。

所有标准实验对应同一组 99 道 Dev。NER 以生成端可见的字符半开区间和标签完全匹配计，P、R、F1、各类别、置信区间均按百分数或百分点。历史子词评分单列在 span_metrics.csv，禁止与词级主表直接作差。D0 为原 XLM-R，D1 取最低 Dev loss，D2 等权，D3 开发集校准，F1/F2 是实验编号，分别对应 D1/D2 加重排。

## 统一实体评分

{block(pct(v,'P R F1 macro low high'),'method P R F1 macro fp fn changed low high')}

区间是与 D0 的按题配对差异，5000 次，seed 42。changed 表示导出实体集合改变的题数。方法筛选和报告均在 Dev 进行，区间未校正选择偏差。

{block(pct(v,'VAR CONST_DIR OBJ_NAME LIMIT PARAM OBJ_DIR'),'method VAR CONST_DIR OBJ_NAME LIMIT PARAM OBJ_DIR boundary_errors type_errors')}

## 下游 UIUC

official 和 native 为两套声明评价，分列百分数。obj、constraints、full 的分母分别为 99、291、99。strict_XML 为严格 XML 合法率，nonempty_objective 为统一解析非空目标比例，seconds 为生成总秒数。只有 B1–B4 是受控 Beam 实验。

{block(pct(e,'official native strict_XML nonempty_objective'),'method source beams official native obj constraints full strict_XML nonempty_objective invalid_xml empty_text seconds')}

## 得分差及配对不确定性

{block(effects,'contrast delta_pp low high')}

按题有放回抽样 5000 次，共用抽样索引。每次对抽到的题重新汇总 FP、FN 及参考声明数，并计算 1−(FP+FN)/参考声明数。区间单位为百分点。interaction 衡量两种输入上的语法约束增益之差。原生与统一口径不混合。

## 关键证据

- XLM-R 子词原始 F1 为 88.47%，Phase 12 动态检索 88.54%。在相同子词口径下，Phase 13 仅左右上下文重排 89.46%。候选与打分也同时变化，没有隔离出粒度本身的因果影响。
- 左右上下文提高了完整词级 F1，但 Greedy 声明准确率下降。歧义案例里 cost 正确数由 12/15 到 13/15，profit 从 48/55 到 50/55，minimum 从 7/7 到 6/7。单词统计与整题生成并不等价。
- Top-50 的 Oracle 逐题选优可达 92.96%，可找回 69 个遗漏跨度。真实 S4 与 S5 均约 89.00%，扩展没有选出额外正确路径。不能把候选上界当作模型分数。
- 数据、训练与融合见 PHASE13_PREFLIGHT、PHASE13_TOKEN_ALIGNMENT、PHASE13_DEBERTA、PHASE13_ENSEMBLE。候选与工业诊断见同目录 PHASE13 系列。各轮训练日志、逐题输出和九张图位于工作区 experiments/phase13。运行入口见 research_guide/PHASE13_RUNBOOK.md。

## 图表

"""
for name in ['visible','visible_labels','coverage','phrase_similarity','ambiguous_costs','span_ablation','ner_da','joint','detection']:
    p=(D/'industrial' if name=='detection' else D/'reports')/(name+'.png')
    assert p.exists(),p
    for out in (R/'docs',R/'phase10/NL4Opt/docs'):
        (out/'phase13_figures').mkdir(exist_ok=True)
        (out/'phase13_figures'/p.name).write_bytes(p.read_bytes())
    text+=f'![{name}](phase13_figures/{p.name})\n\n'
put('RESULTS',text)
