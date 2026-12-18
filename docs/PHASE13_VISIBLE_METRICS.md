# Phase 13 实体统一口径

在项目根目录运行 python3 scripts/phase13/visible.py。仅在预测导出后读取 experiments/phase11/uiuc11/inputs/A3.jsonl 的 Gold 实体，与 experiments/phase13/inputs 下标准 Dev 预测按 problem_id 对齐，检查 99 题原文、跨度标签、字符半开边界和原词索引闭区间，拒绝重复。原词序列取自 Phase 12 gen.pt。工业预测不参与。

- experiments/phase13/reports/visible.csv 中 P、R、F1 为按 (题号, start, end, label) 精确匹配的微平均，macro 为六类 F1 均值。word_F1 按完整原词起讫索引和类别匹配。合法偏移一一对应时两者一致。bio_F1 按非空白原词的非 O 标签计算，区分 B 和 I。所有值为比例。历史子词 SpanF1 另列，不可直接相减。
- visible_labels.csv 给出各类别单独的 P、R、F1 及区间。delta、low、high 是相对 D0 的 F1 差和配对 bootstrap 95% 百分位区间。每次按相同的 99 个题号有放回抽样，汇总 TP、FP、FN 后重新计算微平均。固定 seed 42，重复 5000 次，未校正 Dev 调参或多组比较。
- visible_problems.csv 逐题列出错误与变动。去掉完全匹配后，将相交的预测和参考按同边界异类、同类异边界、类型边界均不同的顺序一对一贪心配对，同优先级先选交集更长者，再按位置排序。分别记为 type_errors、boundary_errors、mixed。剩余无配对的参考和预测为 missing、extra。官方实体 FN、FP 包含上述配对失配，故大于等于单独的 missing、extra。
- changed 为实体集合有变化的题数，added、removed 为相对 D0 的增删跨度数。corrected、lost、new_fp、removed_fp 分别为新增真阳性、损失真阳性、新增误报、消除误报。文件字节哈希与语义实体集合差异分别记录。图表见 visible.png 与 visible_labels.png。
