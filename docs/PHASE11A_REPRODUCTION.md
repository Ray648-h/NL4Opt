# Phase 11A 工业复现与差异
2026-12-17，北京时间，父工作区 LLM4OR。合作 main 9faffe11，历史基线 1de61b9。未改上游。复核档案与重新推理分账。

|任务|已有报告|本轮证据|
|---|---|---|
|R1|两题手工降维|磁盘 JSONL 与重新构造一致，XML 解析往返通过，整数枚举与 LP 校验 PASS|
|R2|三策略 18/18 无域|重新扫描历史 pred_texts，各 6/6 缺域。缺原始 Span-in、Attack 权重，未生成|
|R3|V2 受限预测全二元|历史可见 5 个 BINARY 标记。Alpha 混入闭合标签，精确变量名仅对应 4 项。Beta 错、3 个 Package 正确。未微调|
|R4|参考值 24、2|Team Long JSON parser + SciPy milp 得 24、2。去域 24.1、2，和原枚举交叉通过|
|NER|标准集历史 F1 88.47%|EasyAI 4090，严格加载已有权重，24/24 条无 BIO 修复，MILP 252、LP 243 个预测实体，无工业 F1|

V2 贪心、Beam2 的两题结构约束 F1 均为 1，丢域后整模匹配 0/2。受限 Beam2 档案语法自动机分数 1，严格 XML 只过 1/2。域宏平均 0.5 与原文逐变量 3/5 分母不同。V1 贪心把 rack footprint 当变量，genip016 无界，fast0507 虽能求解但目标 1 且变量身份不一致。模型可求解无法证明正确。

复跑 main 中 teamlong/solver/solve_validate.py，输入同目录 pred_greedy.json 和官方 generation_data/dev.jsonl。99 题 parser 全通过，约束矩阵一致率 0.576，参考最优 90、不可行 6、无界 3。90 题中预测最优 86、同值 56。原程序自检 17 题涉及 xy 或 linear 系数残留，修正改变 7 题结果。以上保留旧转换口径，不能作为官方准确率。原 CSV 未引用包含逗号的 ctypes，包装器另存规范 dev.csv。

## 工程审计
download.py 含镜像路径，改用固定官方 Git 副本。inventory、screening、filter 和 build_ir 是字段启发式筛选，家族数与展开行数分列。industrial_adapter 的旧通用分支为空，当前仅接受显式线性规格或已展开 IR。build_samples、declaration_xml、validate_samples 适用于两题，枚举整变量上限 20 不外推。analyze_zero_shot、zero_shot_report、v2_comparison_report 依赖存档，后者容错正则与严格解析不同。
v2_build_data、v2_eval_and_copy 有 WSL 和 /home/ray 路径，三集完全重合。v2_patch 部分匹配也会写盘，重复执行危险；main parser 已有域支持。stage_teamlong.py 在全新副本上叠加 wsl_code，逐条断言，跳过已核实的 parser 改动，v2_grammar_fix 三处成功，编译通过。v2_smoke_test 依赖分词器和旧数据加载器；v2_dryrun_load 第 50 行先用宽松加载，未调用。evaluate_decode_mix 在数据管道读取标签，只能用于历史复现。UIUC constants 列 30 个特殊 token，仓库未跟踪 tokenizer 和权重，50295 待实测。禁止混用。

在 Mac 工作区根执行 python3 scripts/research/run.py R4 --new。证据见 experiments/phase11/runs/R4 下 dev.md、dev.csv 和 stdout.log。
