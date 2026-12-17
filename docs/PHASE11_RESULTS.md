# Phase 11 独立集
参阅 PHASE11A_REPRODUCTION.md、PHASE11B_CANDIDATE_AUDIT.md。工作区根目录中 experiments/phase11/reports 为汇总，research_guide 为操作手册，均需单独备份。

按 seed 42 冻结 5/2/5，家族互斥。训练含 4 个 f2gap 与 flugpl，开发为历史来源 fast0507 和 gen-ip016，测试为 air03/04/05、sorrell3/4。额外七题来自 223 题库，未冒充原名单。每个缩减问题单独求解，12 个 MILP 与 12 个 LP 均最优。两类是配对变体。1/3-shot 只见 f2gap，5-shot 才见混合域。测试 52 个变量全为二元，不能衡量跨域分类；air 三题连续松弛同值，sorrell3/4 则从 2/4 变为 8/8。sorrell 占 173/182 条测试约束，应并列逐题与宏平均。

IndustrialLinear 用 XML 包装稀疏 JSON。variables 为域、下界、上界、目标系数，rows 为方向、右端、变量系数映射。标签含来源信息，训练前要剥离 provenance，不能直接送入历史 Team Long。只有业务输入和真实 NER 完成，正式 G0/G1/G3/G5 与 A3–A6 无分数。没有采用 Test 选择参数。新模型需解决等式、负数、长输出与变量别名，并在 Dev 验证独立无标签驱动。
