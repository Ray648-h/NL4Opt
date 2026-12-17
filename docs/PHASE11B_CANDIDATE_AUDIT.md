# Phase 11B 工业候选
读取 industrial/results/industrial_sample_candidates.csv 中 shortlisted=1，15 个唯一 ID。原 screening 优先人工多样性名单，再按变量域分层补足。与此前独立扩充的名单只有 5 个缩减题重合。详表见 industrial/results/phase11_candidates_audit.csv 与同名 JSON。null 表示展开规模未核实，词数与 XLM-R 对原文的子词数均不是 Team Long 长度。

|状态|实例|后续|
|---|---|---|
|NEEDS_REDUCTION|air03、f2gap201600、fast0507、flugpl、gen-ip016|已有独立降维验证，完整模型仍不直接可训|
|NEEDS_REVIEW|ej|整系数等式，完整模型时限内无证明，保留原题|
|NEEDS_ADAPTATION|30n20b8、supportcase33|先限制工序与时间窗，保留先后和互斥|
|NEEDS_ADAPTATION|chromaticindex128-5、ex9、graphdraw-gemcutter|选诱导子图或小网格，复核边界和域|
|NEEDS_ADAPTATION|drayage-100-23|参考业务文本需重建约束|
|NEEDS_ADAPTATION|gsvm2rl5、mik-250-20-75-1、pg|先验证辅助变量、Big-M 和连续边界|

223 份、180 个 model.md、213 个有限参考值。旧格式直接支持 0，缺少参考与解析器未实现均不能推断为数学上无法表达。211 条清单差异只在 data_bytes_total。11 个完整模型展开，6 个最优对齐，另 5 个超时。gen-ip016 28 个整变量、24 条上限，180 秒仍为 TIME_LIMIT，曾得到可行 9448.551479696，参考 9476.155197。不要与 V1 手工题或四变量缩减题混用。
