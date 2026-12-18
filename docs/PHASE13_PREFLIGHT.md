# Phase 13 训练短语与初稿核验

在项目根目录运行 python3 scripts/phase13/preflight_audit.py。输出 experiments/phase13/reports/preflight_audit.json，记录 Gemini 11 个文件及训练集 SHA-256。训练源为 third_party/nl4opt-competition/ner_data/train/train.txt，与 Phase 12 训练摘要一致。排除 DOCSTART，空行分题，B 开始、同类连续 I 延伸为一个完整词级跨度。按词小写后逐题枚举，严格区分完整匹配、部分重叠和全 O。

713 题合计 VAR 4604、PARAM 3635、OBJ_NAME 2108、LIMIT 1805、CONST_DIR 1623、OBJ_DIR 714。2416 个 CSV 短语的标签分布、总频率、部分重叠和 O 次数全部通过复算。CONST_DIR 和 OBJ_NAME 模式的完整实体计数、VAR 高频词表及歧义列表的标签命中数也匹配。没有将 Gemini 的上下文模板、类别规则视为 Gold。代码地图指出 reader 小写化及 PAD 包裹风险，不能直接将该输入方式套用到新编码器。预下载脚本导出独立目录，但原脚本未固定版本、未校验权重摘要，也未在 tmux 中运行，不能仅凭脚本判断模型已就绪。

## OBJ_NAME 与语义歧义

训练 OBJ_NAME 2017 个为单词，39 个为两词，44 个为三词，5 个为四词，3 个为五词，均值 1.073。cost 完整命中 166/230，costs 为 211/368。训练里 “it costs the company” 的 costs 标 O，“millennials and costs $ 90,000” 却标为 OBJ_NAME。两者均为动词，说明仅靠词性无法解决标注差异，需同时考虑目标与约束上下文。不能据此断言某一处必属错标。has、maximum、available 等也不应强制覆盖原标签。

独立按 Phase 12 N0 输入和生成 Dev Gold 的原文半开区间评价。experiments/phase13/reports/obj_name_errors.csv 中 129 个 OBJ_NAME 漏报含 70 个无重叠、58 个同类边界错误、1 个异类重叠。158 个误报含 80 个无重叠、78 个同类边界错误。合并两侧 287 条错误记录，119 条为多词，160 条表面在同题不止一次出现，total 有 25 条。一次边界偏移可能同时贡献 FP 和 FN，因此这里统计的是记录数。无重叠漏检和边界均需要关注。上述指标按照导出到 UIUC 的字符跨度计算，不能与子词 SpanF1 直接换算。

工业审核模板与复核口径见 PHASE13_INDUSTRIAL.md。上述 Dev 错误和工业草稿未写入检索库。
