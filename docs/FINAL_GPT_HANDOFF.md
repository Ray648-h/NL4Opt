# NL4Opt 课程答辩交接

## 1. 一句话

把英文优化题先标成实体，再生成可以解析的数学声明，分别测量实体识别、声明匹配、求解结果三个层次的误差，并检验模型迁移到工业参数表的能力。

## 2. 数据流与证据

标准题 → 原文与词偏移 → Task 1 BIO → 字符区间 → 高亮文本 → 冻结 UIUC → XML → 规范目标向量与约束矩阵 → 官方评分。工业题先用文本转换器，再进入相同的实体和生成接口。另一条 Team Long Dev 路线把已有 XML 送进 SciPy。工业扩展 IR 单独验证人工结构表示。后三组实验没有串成同一个系统。

本次只读历史预测、配置和日志，CPU 重跑 Team Long 求解，按题重新汇总 Test。代码路径相对 Git 根，`experiments/` 指工作区原件，分支只收录可分享的汇总、配置、图和少量示例。优先检查 `phase14/test/results/*/official_cases.json`、`phase14/e2e/*/uiuc_cases.json`、`phase13/end_to_end/*/predictions.jsonl`、各 training_log.csv 和 `teamlong/solver`。START_HERE 和 research_guide 用作导航。所有百分数按各自分母计算。

## 3. 分工与依据

- 我的汇报范围为复现 Task 1、`e2e` 对接、`task1_retrieval`、`task1_span`、DeBERTa 训练、Phase 14 文本适配和混合微调、联合评测。原个人开发分支 `feature/phase14` 的 2fc8d60 已包含这些目录中的主要实现。本分支从 main 6e99a93 整合，并补入 Git 工作树外的调度和评测脚本。复现原模型和提出新模型是不同贡献。
- 学姐侧按 main 的 Ray648-h 提交及目录归属介绍 Task 2 基线、UIUC 和 Team Long 复现、语法约束、工业 IR 和求解验证。可查 2c9f942 求解器、407e74a 工业 IR、4269694 语法相关记录及 6e99a93 图表。冠军、季军模型归原队伍。实验设计、环境排障、文件夹外脚本和共同评测无法靠提交者精确划分，按协作描述。

## 4. Task 1 真实实现

`task1/baseline/utils/reader.py` 逐词小写，去掉各词 tokenizer 外层标记，拼接子词，句首尾沿用 pad ID 和 O，保留首片位置。实体首词的 B 后续片扩为 I。`model/ner_model.py` 及 `task1_retrieval/features.py` 中 XLM-R-large 从 [B,S] 得 [B,S,1024]，LeakyReLU、线性头和 log-softmax 产生 [B,S,13]。LIMIT、CONST_DIR、VAR、PARAM、OBJ_NAME、OBJ_DIR 各 B/I，最后 O。CRF 分数为起点、各 emission、相邻标签 13×13 转移和终点之和，训练用负对数似然，推理解码屏蔽非法 BIO 路径并用 Viterbi 回溯。

同一个 XLM-R 在 `phase12/ner_comparison.csv` 按子词区间为 88.47%（1849 TP、263 FP、219 FN），`phase13/reports/visible.csv` 首片投影到词级为 89.05%（1858、247、210）。边界改变来自评价单位，不能记成一次训练提升。

`task1_span/train13.py` 的 encode、Ner.forward 保留大小写，逐词分片后加 CLS/SEP，长度断言 ≤512。attention_mask 排除真实 pad，提取每词第一个子词，位置大于零为有效词。Dropout 0.1 + Linear 到 13 类，CRF 仅在词轴计算。DeBERTa-v3-large 编码 bf16、CRF fp32，AdamW 编码器 1e-5，头与 CRF 5e-5，batch 16，衰减 0.01，预热 10%，裁剪 1，最多 15 轮，Dev loss 连续 3 轮未下降早停。另存最优 F1，正式取最低 loss，未用 Test 选轮。

|seed|最低 loss 轮|loss|词级 Dev F1|UIUC greedy Dev DA|
|---|---:|---:|---:|---:|
|42|6|20.3614|91.23%|78.97%|
|123|5|18.2516|91.30%|78.21%|
|2026|4|19.2593|90.08%|78.72%|

见 `phase13/deberta`、`phase14/seed*` 和 `phase14/e2e/seed*`。正式 Test 用原 seed 42 的第 6 轮，追加种子用于检验波动。

## 5. 为什么从子词改为跨度

`task1_retrieval/{features,memory,retrieve,core}.py` 用指纹去重并过滤与查询 Jaccard ≥0.85 的训练题，本批排除 0 篇，抽取 713 篇训练文本内部子词，含 O。直接 mmap 核对 embeddings.npy 为 93072×1024。H1 取最后层，另试最后四层平均 H2。L2 归一化后点积为余弦，前 10 邻居权重 softmax(sim/0.07)，按 BIO 标签求和得 q。模型发射概率 p，N3 用 a=0.7 H(p)(1−H(q)) sigmoid((最高相似度−0.979638)/0.025)，H 为除以 log 类数的熵，低于阈值减 0.05 则 a=0。归一化 (1−a)p+aq 再取 log 交给原 CRF。门控偏向模型犹豫而邻居一致的位置。

N3 子词 F1 88.54%。`changed_tokens.json` 只有 produces 内部 B-CONST_DIR→I-CONST_DIR 和 phones 内部 I-VAR→O。大多数发射变化不足以改变最优路径，这两个改变都被首片投影丢掉。`downstream.csv` 复用相同的 N0 输入，仍为 76.15%。

`task1_span/phrase.py` 的 spans 把词级 BIO 变成 [i,j) 和类别。build 先收集训练实体表面串，再枚举同串出现及索引为 10 的倍数的单词 O；未完整命中且与实体重叠的窗口不入库。14,489 正例和 10,670 负例共 25,159，见 memory_manifest.json。pool 先平均一个词的所有 H1 子词，再取跨度均值、首词、末词、左三词均值、右三词均值，越界截短，空窗为零。得到五块各 1024 维。span 只用第一块，boundary 拼前三块，context 拼左右两块，joint 拼跨度均值和左右两块。拼好再归一化，按点积缓存前 20 项。

## 6. 实际重排

`neighbors.py::queries` 取 XLM-R 的 Top-50 路径跨度并集，另枚举至多 5 词的方向或目标提示串、训练高频实体串（实体出现至少两次且占比 ≥20% 或次数 ≥20），以及首选 O 且置信度低于 0.92 的短窗或附近有目标方向的短窗。查询集与 DeBERTa 候选集分开，未查到的跨度得零。

`scripts/phase14/test/d1.py` 加载 DeBERTa，`ensemble13.marginals` 前后向计算词级 CRF 边缘概率。`topk_viterbi.paths` 对每个终止标签保留前 50 条前缀，按前标签和前缀名次回溯全局前 50。此处用 log 边缘概率，合法转移为零、非法为负无穷，没有再次加学习到的转移。按完整跨度集合去重，首条为基准 A。`fusion.py` 是 Dev 对应入口。

`rerank.py::votes/select` 用 context 的前 10 邻居，温度 0.07，按六类实体与 O 投票。每个实体证据 z=clip(log((q类别+0.08)/(qO+0.08)),−2,2)。仅 CONST_DIR、VAR、OBJ_NAME 计分。候选 B 得分为路径分 + 1.25×(Σ新增 B∖A 的 z − Σ删除 A∖B 的 z)。共有跨度抵消。50 是序列数上限，10 是每个查询的邻居数。正式 F1 方法没有启用 S4/S5 删除高置信 VAR 惩罚、数字 VAR 惩罚、强制造候选或统计先验。F1 是方法名时指重排版。

Dev 上 D1→F1 的词级 F1 从 91.23% 降到 91.03%，greedy DA 从 78.97% 到 79.49%，整题从 50 到 51。下例是两次完整管线输出，不能只归因于某一个邻居或断言所有标签更符合人工边界。

## 7. 接口、Tokenizer 与真实重排案例

`e2e/bio.py::bio_tags_to_spans` 依据原词偏移恢复字符区间。`scripts/phase14/test/prepare.py` 提取原文和词坐标，传到生成端的记录只有 problem_id、document、spans。`uiuc-nlp/data.py::LPMappingDataset.get_document` 对实体插入成对标签，再由 `scripts/phase13/uiuc/infer13.py` 编码、检查长度、eval 和 inference_mode 下 generate。模型冻结，两个阶段没有联合反传。标准题评测 `scripts/research/uiuc_eval.py` 解析预测时确实用了数据集 order_mapping 对齐变量，Gold 声明构造参考答案；这两项均未送给 generate。工业评测不提供该映射。

`uiuc-nlp/constants.py` 有序注册表如下。

```text
<DECLARATION> </DECLARATION> <VAR> </VAR> <PARAM> </PARAM> <LIMIT> </LIMIT> <OBJ_DIR> </OBJ_DIR> <OBJ_NAME> </OBJ_NAME> <CONST_DIR> </CONST_DIR> <CONST_TYPE> </CONST_TYPE> <OPERATOR> </OPERATOR> [is] [times] [plus] [for] [UPPER_BOUND] [LOWER_BOUND] [SUM_CONSTRAINT] [LINEAR_CONSTRAINT] [RATIO_CONSTRAINT] [XBY_CONSTRAINT] [XY_CONSTRAINT] ONE
```

`train.py` 与 `test.py` 调用 add_tokens，训练端 resize_token_embeddings(len(tokenizer))。`scripts/research/uiuc_token.py::get_tokenizer` 离线核对原始 50265，前 29 项依序映射到 50265–50293，ONE 沿用 16646。历史 tokenizer_alignment.json 记录 Fast 返回 30，Slow 返回 29，净增均为 29。推理按真实 50294×1024 加载，`uiuc_infer.py` 和 infer13.py 使用 strict=True，历史 strict_load.json 为 515 项匹配，该文件只验结构，分词另由 tokenizer_alignment.json 验证。训练 commit 和运行库未知。恢复 forced_bos_token_id=0 解决早期首目标丢失。

下例来自 D1/F1 的 predictions.jsonl 与 official_cases.json。F1 新增 blood 与 pressure 两个 OBJ_NAME，目标从 max x+y 改成 max 2x+3y，约束从三条降为正确两条 x+2y≥30、0.4x+0.9y≤20，FP 从 2 到 0。药片为 x，注射剂为 y。下列实体数字为字符起点。

原文 · Dev -206261087

```text
A doctor can prescribe two types of medication for high glucose levels, a diabetic pill and a diabetic shot. Per dose, diabetic pill delivers 1 unit of glucose reducing medicine and 2 units of blood pressure reducing medicine. Per dose, a diabetic shot delivers 2 units of glucose reducing medicine and 3 units of blood pressure reducing medicine. In addition, diabetic pills provide 0.4 units of stress and the diabetic shot provides 0.9 units of stress. At most 20 units of stress can be applied over a week and the doctor must deliver at least 30 units of glucose reducing medicine. How many doses of each should be delivered to maximize the amount of blood pressure reducing medicine delivaered to the patient?
```

D1 实体

```text
74 diabetic pill/VAR | 94 diabetic shot/VAR | 119 diabetic pill/VAR | 142 1/PARAM | 182 2/PARAM | 239 diabetic shot/VAR | 262 2/PARAM | 303 3/PARAM | 314 blood pressure/OBJ_NAME | 361 diabetic pills/VAR | 384 0.4/PARAM | 412 diabetic shot/VAR | 435 0.9/PARAM | 456 At most/CONST_DIR | 464 20/LIMIT | 538 at least/CONST_DIR | 547 30/LIMIT | 632 maximize/OBJ_DIR | 645 amount of blood pressure reducing/OBJ_NAME
```

D1 生成

```text
<DECLARATION><OBJ_DIR> maximize </OBJ_DIR><OBJ_NAME> amount of blood pressure reducing </OBJ_NAME> [is] <VAR> diabetic pill </VAR> [TIMES] <PARAM> ONE </PARAM><VAR> diabetic shot </VAR> [TIMES] <PARAM> ONE </PARAM></DECLARATION><DECLARATION><CONST_DIR> At most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 20 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> diabetic pills </VAR> [TIMES] <PARAM> 0.4 </PARAM><VAR> diabetic shot </VAR> [TIMES] <PARAM> 0.9 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 30 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> diabetic pill </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> diabetic shot </VAR> [TIMES] <PARAM> 2 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 30 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> diabetic pill </VAR> [TIMES] <PARAM> 2 </PARAM><VAR> diabetic shot </VAR> [TIMES] <PARAM> 3 </PARAM></DECLARATION>
```

官方解析与评分

```text
{'parsed': True, 'syntax': True, 'empty': False, 'declarations': 4, 'parsed_constraints': 3, 'direction': 'maximize', 'variables': ['diabetic pill', 'diabetic shot'], 'input_length': 216, 'fp': 2, 'fn': 0, 'matched': 2, 'reference_constraints': 2, 'objective': 0, 'full': 0}
```

F1 实体

```text
74 diabetic pill/VAR | 94 diabetic shot/VAR | 119 diabetic pill/VAR | 142 1/PARAM | 182 2/PARAM | 193 blood/OBJ_NAME | 199 pressure/OBJ_NAME | 239 diabetic shot/VAR | 262 2/PARAM | 303 3/PARAM | 314 blood pressure/OBJ_NAME | 361 diabetic pills/VAR | 384 0.4/PARAM | 412 diabetic shot/VAR | 435 0.9/PARAM | 456 At most/CONST_DIR | 464 20/LIMIT | 538 at least/CONST_DIR | 547 30/LIMIT | 632 maximize/OBJ_DIR | 645 amount of blood pressure reducing/OBJ_NAME
```

实际高亮

```text
A doctor can prescribe two types of medication for high glucose levels, a <VAR> diabetic pill </VAR> and a <VAR> diabetic shot </VAR>. Per dose, <VAR> diabetic pill </VAR> delivers <PARAM> 1 </PARAM> unit of glucose reducing medicine and <PARAM> 2 </PARAM> units of <OBJ_NAME> blood </OBJ_NAME> <OBJ_NAME> pressure </OBJ_NAME> reducing medicine. Per dose, a <VAR> diabetic shot </VAR> delivers <PARAM> 2 </PARAM> units of glucose reducing medicine and <PARAM> 3 </PARAM> units of <OBJ_NAME> blood pressure </OBJ_NAME> reducing medicine. In addition, <VAR> diabetic pills </VAR> provide <PARAM> 0.4 </PARAM> units of stress and the <VAR> diabetic shot </VAR> provides <PARAM> 0.9 </PARAM> units of stress. <CONST_DIR> At most </CONST_DIR> <LIMIT> 20 </LIMIT> units of stress can be applied over a week and the doctor must deliver <CONST_DIR> at least </CONST_DIR> <LIMIT> 30 </LIMIT> units of glucose reducing medicine. How many doses of each should be delivered to <OBJ_DIR> maximize </OBJ_DIR> the <OBJ_NAME> amount of blood pressure reducing </OBJ_NAME> medicine delivaered to the patient?
```

BART 有效输入 ID

```text
[0, 250, 3299, 64, 30871, 80, 3505, 9, 8456, 13, 239, 26071, 1389, 6, 10, 1437, 50267, 33560, 13106, 1437, 50268, 8, 10, 1437, 50267, 33560, 738, 1437, 50268, 4, 2595, 12234, 6, 1437, 50267, 33560, 13106, 1437, 50268, 8806, 1437, 50269, 112, 1437, 50270, 1933, 9, 26071, 4881, 6150, 8, 1437, 50269, 132, 1437, 50270, 2833, 9, 1437, 50275, 1925, 1437, 50276, 1437, 50275, 1164, 1437, 50276, 4881, 6150, 4, 2595, 12234, 6, 10, 1437, 50267, 33560, 738, 1437, 50268, 8806, 1437, 50269, 132, 1437, 50270, 2833, 9, 26071, 4881, 6150, 8, 1437, 50269, 155, 1437, 50270, 2833, 9, 1437, 50275, 1925, 1164, 1437, 50276, 4881, 6150, 4, 96, 1285, 6, 1437, 50267, 33560, 13866, 1437, 50268, 694, 1437, 50269, 321, 4, 306, 1437, 50270, 2833, 9, 3992, 8, 5, 1437, 50267, 33560, 738, 1437, 50268, 1639, 1437, 50269, 321, 4, 466, 1437, 50270, 2833, 9, 3992, 4, 1437, 50277, 497, 144, 1437, 50278, 1437, 50271, 291, 1437, 50272, 2833, 9, 3992, 64, 28, 5049, 81, 10, 186, 8, 5, 3299, 531, 2438, 1437, 50277, 23, 513, 1437, 50278, 1437, 50271, 389, 1437, 50272, 2833, 9, 26071, 4881, 6150, 4, 1336, 171, 19899, 9, 349, 197, 28, 2781, 7, 1437, 50273, 16189, 1437, 50274, 5, 1437, 50275, 1280, 9, 1925, 1164, 4881, 1437, 50276, 6150, 2424, 7222, 3215, 7, 5, 3186, 116, 2]
```

F1 生成

```text
<DECLARATION><OBJ_DIR> maximize </OBJ_DIR><OBJ_NAME> amount of blood pressure reducing </OBJ_NAME> [is] <VAR> diabetic pill </VAR> [TIMES] <PARAM> 2 </PARAM><VAR> diabetic shot </VAR> [TIMES] <PARAM> 3 </PARAM></DECLARATION><DECLARATION><CONST_DIR> At most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 20 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> diabetic pills </VAR> [TIMES] <PARAM> 0.4 </PARAM><VAR> diabetic shot </VAR> [TIMES] <PARAM> 0.9 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 30 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> diabetic pill </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> diabetic shot </VAR> [TIMES] <PARAM> 2 </PARAM></DECLARATION>
```

官方解析与评分

```text
{'parsed': True, 'syntax': True, 'empty': False, 'declarations': 3, 'parsed_constraints': 2, 'direction': 'maximize', 'variables': ['diabetic pill', 'diabetic shot'], 'input_length': 224, 'fp': 0, 'fn': 0, 'matched': 2, 'reference_constraints': 2, 'objective': 1, 'full': 1}
```

官方 JSON 参考的规范矩阵为 `[[-1.0, -2.0, -30.0], [0.4, 0.9, 20.0]]`。

## 8. 三条生成路线

|路线|输入与生成方式|Dev 99 证据|
|---|---|---|
|官方基线复现|根目录 data_per_declaration.py、model.py 和 e2e 按触发实体组织逐声明生成，最后聚合|Phase 10 Gold 42.82%，预测 40.00%|
|UIUC 冠军|BART-large、Copy、enrich_ner，一题一次生成多条声明。可加 improvements/constrained_decode.py 对非法下一 token 屏蔽|Phase 11 Gold 官方 86.67%，native 86.41%；预测官方 76.15%，native 75.64%|
|Team Long 季军|span 与 attack 分支逐声明 greedy，evaluate_decode_mix.py 的 mix 按 OBJ_DIR 取 span、CONST_DIR 与 VAR_TYPE 取 attack，并做规则处理|test_mix 历史 86.76%，求解文件另见第 11 节|

`experiments/phase11/uiuc11/comparison.csv` 的官方列以 JSON 为参考，native 走生成标签解码后再解析。`report/data.json` 图 2 中单独的 Baseline 45.98% 也不能替代 Phase 10 对照。默认配置中的 beam 值不能代表实际 generate 调用。

## 9. 工业文本 Input Adapter

`industrial/input_verbalizer.py::verbalize` 接受一段已序列化的英文文本。上游 `industrial/phase11.py::pilot_input` 已把小规模实例写成表格式题面。这里没有直接从工业原始文件推导数学模型，也没有读取 Gold IR、model.md 或参考公式。与学姐的 industrial_adapter、IR 编译侧分开。

1. 按 Option IDs in order、Unit 和逐条 Requirement 切分，要求 ID 唯一且不超过 24 个，每组数值个数匹配列数。按列位置把 ID 换为 Alpha 至 Omega，记录 id_to_alias 和 alias_to_id。反查表存在并不保证生成器能恢复所有列。
2. 目标系数每个选项一句，costs/yields 直接使用，其他写成 has unit … of。约束逐行成句，贡献仍是同序列表，没有逐项写成代数式。保留原始带符号小数、零和限值，断言数字多重集合恰好只少选项 ID。
3. 表头 met or exceeded、met exactly、at most 分别转为 at least、exactly、at most 并复制到各行。未识别方向使用 the limit is。一般保留目标方向，非表格仅特别处理 Plan three periods at minimum cost. 为 Minimize cost over three periods.，其他原样返回。标准 Test 流程绕开此转换。训练短语统计有预分析记录，运行时没有检索这些统计。
4. source_segments 记录原文与新文区间。project 将人工确认规则产生的标签投影到对应区间，每次生成别名补 VAR。tokenize 检查字符回读、词边界、无重叠，生成 BIO。`scripts/phase14/prepare.py` 仅 Train/Dev 投影，Test 不读取标注。以下展示的是模型预测，不是投影标签。

两例逐字来自 adapter.jsonl 和 `phase14/e2e/{original,adapter}` 的 predictions.jsonl、uiuc_cases.json。fast0507 从空串到 8 条合法声明，仍未解析出目标。f2gap801600 两次 XML 均合法，转换后目标从非空变为空，解析约束从 4 降到 0；原输出把 option order 等当变量，同样不能视作正确建模。

### MILP_fast0507 · dev


原始（含完整参数表）

```text
Minimize total cost for rail crew packages. Each option can be selected at most once, in full. Each listed requirement must be met or exceeded. Option IDs in order: 3526, 3527, 10385, 10579, 17695, 17703, 20668. Unit costs: 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0. Requirement 1, limit 1, contributions in option order: 0, 0, 0, 0, 0, 0, 1. Requirement 2, limit 1, contributions in option order: 1, 1, 1, 1, 0, 0, 0. Requirement 3, limit 1, contributions in option order: 1, 1, 0, 0, 1, 1, 0.
```

NER

```text
15 cost/OBJ_NAME | 72 at most/CONST_DIR | 165 3526/PARAM | 171 3527/PARAM | 177 10385/PARAM | 184 10579/PARAM | 191 17695/PARAM | 198 17703/PARAM | 205 20668/PARAM | 217 costs/OBJ_NAME | 224 2.0/PARAM | 229 2.0/PARAM | 234 2.0/PARAM | 239 2.0/PARAM | 244 2.0/PARAM | 249 2.0/PARAM | 254 2.0/PARAM | 259 Requirement 1/VAR | 300 option order/VAR | 314 0/PARAM | 317 0/PARAM | 320 0/PARAM | 323 0/PARAM | 326 0/PARAM | 329 0/PARAM | 332 1/PARAM | 347 2/VAR | 376 option order/VAR | 390 1/PARAM | 393 1/PARAM | 396 1/PARAM | 399 1/PARAM | 402 0/PARAM | 405 0/PARAM | 408 0/PARAM | 423 3/VAR | 452 option order/VAR | 466 1/PARAM | 469 1/PARAM | 472 0/PARAM | 475 0/PARAM | 478 1/PARAM | 481 1/PARAM | 484 0/PARAM
```

XML（空代码块表示空串）

```text

```

解析

```text
{'parsed': False, 'syntax': False, 'empty': True, 'declarations': 0, 'parsed_constraints': 0, 'direction': '', 'variables': [], 'input_length': 343}
```

转换后

```text
Minimize total cost for rail crew packages. Each option can be selected at most once, in full. The options are Alpha, Beta, Gamma, Delta, Epsilon, Zeta, Eta. Alpha costs 2.0 per unit. Beta costs 2.0 per unit. Gamma costs 2.0 per unit. Delta costs 2.0 per unit. Epsilon costs 2.0 per unit. Zeta costs 2.0 per unit. Eta costs 2.0 per unit. For requirement 1, the total must be at least 1. The contributions per unit in the same order are 0, 0, 0, 0, 0, 0, 1. For requirement 2, the total must be at least 1. The contributions per unit in the same order are 1, 1, 1, 1, 0, 0, 0. For requirement 3, the total must be at least 1. The contributions per unit in the same order are 1, 1, 0, 0, 1, 1, 0.
```

NER

```text
15 cost/OBJ_NAME | 72 at most/CONST_DIR | 111 Alpha/VAR | 118 Beta/VAR | 124 Gamma/VAR | 131 Delta/VAR | 138 Epsilon/VAR | 147 Zeta/VAR | 153 Eta/VAR | 158 Alpha/VAR | 164 costs/OBJ_NAME | 170 2.0/PARAM | 184 Beta/VAR | 195 2.0/PARAM | 209 Gamma/VAR | 221 2.0/PARAM | 235 Delta/VAR | 247 2.0/PARAM | 261 Epsilon/VAR | 275 2.0/PARAM | 289 Zeta/VAR | 300 2.0/PARAM | 314 Eta/VAR | 324 2.0/PARAM | 354 1/VAR | 375 at least/CONST_DIR | 384 1/LIMIT | 391 contributions/OBJ_NAME | 436 0/PARAM | 439 0/PARAM | 442 0/PARAM | 445 0/PARAM | 448 0/PARAM | 451 0/PARAM | 454 1/PARAM | 473 2/VAR | 494 at least/CONST_DIR | 503 1/LIMIT | 510 contributions/OBJ_NAME | 555 1/PARAM | 558 1/PARAM | 561 1/PARAM | 564 1/PARAM | 567 0/PARAM | 570 0/PARAM | 573 0/PARAM | 592 3/VAR | 613 at least/CONST_DIR | 622 1/LIMIT | 629 contributions/OBJ_NAME | 674 1/PARAM | 677 1/PARAM | 680 0/PARAM | 683 0/PARAM | 686 1/PARAM | 689 1/PARAM | 692 0/PARAM
```

XML（空代码块表示空串）

```text
<DECLARATION><CONST_DIR> minimize total  rail crew packages. .0 0 0 0 0 0 0 0 0  Epsilon eta [TIMES]  2.0 0.0 0 0 [TIMES]  2.0 0.0 0 0.5 at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LOWER_BOUND] </CONST_TYPE> [for] <VAR> Alpha </VAR></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LOWER_BOUND] </CONST_TYPE> [for] <VAR> Delta </VAR></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LOWER_BOUND] </CONST_TYPE> [for] <VAR> Epsilon </VAR></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><CONST_TYPE> [XBY_CONSTRAINT] </CONST_TYPE><VAR> Eta </VAR> [TIMES] <PARAM> 2.0 </PARAM> [is] <VAR> Gamma </VAR></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LOWER_BOUND] </CONST_TYPE> [for] <VAR> Delta </VAR></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 0 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Alpha </VAR> [TIMES] <PARAM> 0 </PARAM><VAR> Zeta </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Gamma </VAR> [TIMES] <PARAM> 0 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> contributions </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Epsilon </VAR> [TIMES] <PARAM> 0 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Gamma </VAR> [TIMES] <PARAM> 2.0 </PARAM><VAR> Zeta </VAR> [TIMES] <PARAM> 2.0 </PARAM></DECLARATION>
```

解析

```text
{'parsed': False, 'syntax': True, 'empty': False, 'declarations': 8, 'parsed_constraints': 0, 'direction': '', 'variables': [], 'input_length': 435}
```

### MILP_f2gap801600 · train


原始（含完整参数表）

```text
Minimize total cost for staffing. Each option can be selected at most once, in full. Each listed requirement must be met or exceeded. Option IDs in order: 2, 38, 47, 153, 194, 291. Unit costs: 93.0, 30.0, 73.0, 61.0, 27.0, 21.0. Requirement 0, limit 146.5, contributions in option order: 96.0, 97.0, 100.0, 0, 0, 0. Requirement 1, limit 141.5, contributions in option order: 0, 0, 0, 96.0, 93.0, 94.0.
```

NER

```text
0 Minimize/OBJ_DIR | 15 cost/OBJ_NAME | 62 at most/CONST_DIR | 155 2/PARAM | 158 38/PARAM | 162 47/PARAM | 166 153/PARAM | 171 194/PARAM | 176 291/LIMIT | 186 costs/OBJ_NAME | 193 93.0/PARAM | 199 30.0/PARAM | 205 73.0/PARAM | 211 61.0/PARAM | 217 27.0/PARAM | 223 21.0/PARAM | 229 Requirement 0/VAR | 244 limit/OBJ_NAME | 250 146.5/LIMIT | 257 contributions/OBJ_NAME | 274 option order/VAR | 288 96.0/PARAM | 294 97.0/PARAM | 300 100.0/PARAM | 307 0/PARAM | 310 0/PARAM | 313 0/PARAM | 316 Requirement 1/VAR | 331 limit/OBJ_NAME | 337 141.5/LIMIT | 344 contributions/OBJ_NAME | 361 option order/VAR | 375 0/PARAM | 378 0/PARAM | 381 0/PARAM | 384 96.0/PARAM | 390 93.0/PARAM | 396 94.0/PARAM
```

XML（空代码块表示空串）

```text
<DECLARATION><OBJ_DIR> minimize </OBJ_DIR><OBJ_NAME> cost </OBJ_NAME> [is] <VAR> option order </VAR> [TIMES] <PARAM> 0 </PARAM><VAR> Requirement 0 </VAR> [TIMES] <PARAM> 30.5 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><CONST_TYPE> [XBY_CONSTRAINT] </CONST_TYPE><VAR> Requirement 1 </VAR> [TIMES] <PARAM> 141.0 </PARAM> [is] <VAR> Requirement 0 </VAR></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><CONST_TYPE> [XBY_CONSTRAINT] </CONST_TYPE><VAR> Requirement 0 </VAR> [TIMES] <PARAM> 146.0 </PARAM> [is] <VAR> option IDs in order </VAR></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><CONST_TYPE> [XBY_CONSTRAINT] </CONST_TYPE><VAR> Requirement 1 </VAR> [TIMES] <PARAM> 141.0 </PARAM> [is] <VAR> option IDs in order </VAR></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><CONST_TYPE> [XBY_CONSTRAINT] </CONST_TYPE><VAR> option IDs in order </VAR> [TIMES] <PARAM> 96.0 </PARAM> [is] <VAR> option IDs in order </VAR></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 291 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> option IDs in order </VAR> [TIMES] <PARAM> 97.0 </PARAM><VAR> Requirement 1 </VAR> [TIMES] <PARAM> 0 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 0 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> option order </VAR> [TIMES] <PARAM> 96.0 </PARAM><VAR> Requirement 0 </VAR> [TIMES] <PARAM> 94.0 </PARAM></DECLARATION>
```

解析

```text
{'parsed': True, 'syntax': True, 'empty': False, 'declarations': 7, 'parsed_constraints': 4, 'direction': 'minimize', 'variables': ['option order', 'Requirement 0'], 'input_length': 289}
```

转换后

```text
Minimize total cost for staffing. Each option can be selected at most once, in full. The options are Alpha, Beta, Gamma, Delta, Epsilon, Zeta. Alpha costs 93.0 per unit. Beta costs 30.0 per unit. Gamma costs 73.0 per unit. Delta costs 61.0 per unit. Epsilon costs 27.0 per unit. Zeta costs 21.0 per unit. For requirement 0, the total must be at least 146.5. The contributions per unit in the same order are 96.0, 97.0, 100.0, 0, 0, 0. For requirement 1, the total must be at least 141.5. The contributions per unit in the same order are 0, 0, 0, 96.0, 93.0, 94.0.
```

NER

```text
15 cost/OBJ_NAME | 62 at most/CONST_DIR | 101 Alpha/VAR | 108 Beta/VAR | 114 Gamma/VAR | 121 Delta/VAR | 128 Epsilon/VAR | 137 Zeta/VAR | 143 Alpha/VAR | 149 costs/OBJ_NAME | 155 93.0/PARAM | 170 Beta/VAR | 175 costs/OBJ_NAME | 181 30.0/PARAM | 196 Gamma/VAR | 202 costs/OBJ_NAME | 208 73.0/PARAM | 223 Delta/VAR | 229 costs/OBJ_NAME | 235 61.0/PARAM | 250 Epsilon/VAR | 258 costs/OBJ_NAME | 264 27.0/PARAM | 279 Zeta/VAR | 284 costs/OBJ_NAME | 290 21.0/PARAM | 342 at least/CONST_DIR | 351 146.5/LIMIT | 362 contributions/OBJ_NAME | 407 96.0/PARAM | 413 97.0/PARAM | 419 100.0/PARAM | 426 0/PARAM | 429 0/PARAM | 432 0/PARAM | 472 at least/CONST_DIR | 481 141.5/LIMIT | 492 contributions/OBJ_NAME | 537 0/PARAM | 540 0/PARAM | 543 0/PARAM | 546 96.0/PARAM | 552 93.0/PARAM | 558 94.0/PARAM
```

XML（空代码块表示空串）

```text
<DECLARATION><CONST_DIR> minimize total .OR_EQUAL  At least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 146.5 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Gamma </VAR> [TIMES] <PARAM> 73.0 </PARAM><VAR> Epsilon </VAR> [TIMES] <PARAM> 27.0 </PARAM><VAR> Beta </VAR> [TIMES] <PARAM> 30.0 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><CONST_TYPE> [XBY_CONSTRAINT] </CONST_TYPE><VAR> Gamma </VAR> [TIMES] <PARAM> 73.0 </PARAM> [is] <VAR> Delta </VAR></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 141.5 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Alpha </VAR> [TIMES] <PARAM> 93.0 </PARAM><VAR> Delta </VAR> [TIMES] <PARAM> 97.0 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 0 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Alpha </VAR> [TIMES] <PARAM> 0 </PARAM><VAR> Zeta </VAR> [TIMES] <PARAM> 0 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 0 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Gamma </VAR> [TIMES] <PARAM> 94.0 </PARAM><VAR> Epsilon </VAR> [TIMES] <PARAM> 27.0 </PARAM><VAR> Zeta </VAR> [TIMES] <PARAM> 21.0 </PARAM></DECLARATION>
```

解析

```text
{'parsed': False, 'syntax': True, 'empty': False, 'declarations': 5, 'parsed_constraints': 0, 'direction': '', 'variables': [], 'input_length': 346}
```

## 10. Mixed 5-shot

`experiments/phase11/splits/frozen.json` 按独立实例划分，seed 42。`industrial/phase11.py` 用 adapt(pid, True) 构造缩减模型，配对 LP 将所有变量域改为 CONTINUOUS，保留目标、行和边界，并各自求解校验。每个实例有两个版本，不能当独立样本翻倍。

- Train 5 对共 10 篇，f2gap801600、f2gap401600、f2gap40400、flugpl、f2gap201600。
- Dev 2 对共 4 篇，fast0507、gen-ip016。
- 冻结 Test 5 对共 10 篇，air03、air04、air05、sorrell3、sorrell4。

`phase13_preflight/reviewed/REVIEW_SUMMARY.md` 记录人工确认六项通用规则，重新生成标签并修复小数点被当作句号、负号丢失与列表截断。`HUMAN_RULE_CONFIRMED` 说明人工参与在规则层，缺乏逐实体独立双人复核证据，初稿是否由 LLM 逐条参与未知。

`scripts/phase14/run_industrial_ner.py` 从 seed 42 最低损失 DeBERTa 开始，每轮保留 713 条 NL4Opt，反复打乱工业 10 条组成池并截取 round(713×0.3/0.7)=306 条，再整体洗牌。每轮 1019 条、batch 16、64 步，直接拼接过采样。编码器 2e-6，分类头和 CRF 各 1e-5，全部更新，UIUC 冻结。AdamW、预热 10%、衰减 0.01、梯度裁剪 1。第 1 轮起优先满足标准 Dev F1≥89.5%，再比较工业 F1、标准 F1。第 0 轮为微调前参照。

|轮次|工业适配后 Dev F1|标准 Dev F1|秒|
|---|---:|---:|---:|
|0|91.41%|91.23%|—|
|1|98.08%|91.64%|27.15|
|2|96.79%|90.98%|26.66|
|3|96.79%|91.27%|26.61|

最佳第 1 轮，192 步总记录 84.63 秒。工业 Dev 仅两个独立问题，第一轮 OBJ_NAME F1 仍为 50%。见 `phase14/mixed5`。

|方法|全体 Strict XML|冻结 Test Strict XML|非空目标|已知方向且正确|解析行数 / 364|
|---|---:|---:|---:|---:|---:|
|original|16/24|7/10|0/10|0/10|0|
|adapter|19/24|5/10|0/10|0/10|0|
|mixed|24/24|10/10|6/10|6/10|17|
|mixed_rerank|24/24|10/10|6/10|6/10|18|

`phase14/e2e/*/metrics.json` 与 `phase14/evaluation/math_summary.csv`，工业使用约束 Beam 4。适配后 Train+Dev 从 9/14 到 14/14，盖过 Test 减少的两篇。Test 空生成从 3 到 5，噪声计数 46→63，不能仅据此确定因果。mixed 两版空目标均 4 篇，其余 6 篇目标都不完整。非空只需有项，方向只比 min/max，完整目标还需变量和系数对应。格式检查只要求包根后可解析、有子节点且顶层全为 DECLARATION。`math_eval.py::compare` 的完整目标、约束可比覆盖和求解覆盖均 0，约束 F1 不适用。瓶颈仍是密集系数对应、变量域、行覆盖与目标恢复。冻结 MILP 五题全二元，恒报二元也能在该子集得 5/5，不能证明变量域泛化。

## 11. 求解器回环的准确含义

`teamlong/solver/solve_validate.py`、`pred_greedy.json`、`validation_report.md`、`validation_table.csv`。本次不加 --gen，CPU 从现存预测重跑。CSV 中多类型的 ctypes 含未转义逗号，读取状态应从右取固定列或查 Markdown。

GT 是官方 `generation_data/dev.jsonl` 逐题 JSON 标注经 JSONFormulationParser.parse 与 convert_to_canonical 转出的模型。文档 ID 下有 document、vars、spans、order_mapping、obj_declaration、const_declarations。标注是参考来源，规范矩阵在运行时产生，没有外给最优值，也没有人工逐题重建后再求解。预测按 doc_ids 分组，含 OBJ_DIR 的最后一条作为目标，拼接其他声明，ModelOutputXMLParser.parse 借用原题 order_mapping，再走同一规范化。其 parser 通过条件是有实体和方向，弱于严格 XML。

按变量索引填 c，每行 [A,b] 表示 Ax≤b，≥ 乘 −1；和约束取全一，单变量界仅对应列非零，比例约束对总和扣除比例。注意当前转换中线性行未写的项可能保留初值 1，XY 行右端也可能保留 1。缺项和空字典要分开查。求解前非有限数按脚本处理成零。solve 对含 max 的方向取负最小化，返回时翻回，含 min 为最小，未知也走最小化分支。变量默认非负、上界无穷。整数或二元设 integrality=1，二元上界 1，调用 scipy.optimize.milp、Bounds 和 LinearConstraint；普通连续题用 scipy.optimize.linprog(method='highs')，未另给时间或精度选项。当前 Dev GT 走连续 LP。状态 0/2/3 为最优/不可行/无界。

- 99 题中目标向量匹配 93，约束矩阵匹配 57（57.58%）。matrix_equal 要求形状相同、四舍五入到六位后按无序行集合比较，重复次数可能被掩盖。该比例的单位是整题。
- GT 最优 90，不可行 6，无界 3。在 90 题中预测最优 86（95.56%），其余 3 不可行、1 无界。56/90=62.22% 同值，30 题有最优但值不同。若分母限于双方都有最优值，则为 56/86=65.12%。同值要求 |预测值−GT值|≤1e−6×max(1,|GT值|)，不要求解向量或可行域相同。
- `teamlong/MIGRATION.md` 与 `report/data.json` 的 86.76% 属于 Team Long greedy 的 test_mix 记录。其 span/attack 数据管线利用带标注的 Dev 实体和触发信息，不能称为本项目预测 NER。`test_utils_mix.py::collate_score_declarations` 用对应解码参考声明。此处文件实际 370 条预测，按求解器方式组装后与全部 99 题 390 条 JSON 参考用 teamlong.scoring.overall_score 重算为 **85.13%**。无法证明历史两次使用逐字相同输入与权重。86.76% 与 56/90 不可作为同一口径的前后转化率。
- 回环只有一次求解和诊断，未回传模型生成第二版。源码另做转换敏感性检查，涉及 17 题、7 题结果变化。椰子运输 −640645082 的 x−y≤1 换为 ≤0，最优值 894.44→888.89。以下主表仍按原脚本。

### 九个异常 GT 的数学原因

以下是实际转换结果的矛盾或无界方向。能证明数学状态；标注者原意、业务单位或错误最初发生在哪一环，除明示差异外未知。

|ID|依据|
|---|---|
|-1194187124|10x+15y≤600 时 2x+4y 至多 160，却要求 ≥170。|
|-1379231929|2x+7y≤550 却要 x+y≥1200。银行题第二个 linear 的 terms 为空，原文账户数 5、12 没有进入该行。|
|-1028228232|x≥300 与 4x+7y≤1000 在非负域冲突。|
|-641246185|x+y≤30 时 10x+12y≤360，达不到 8000。|
|141730788|x+y≥150000 与 5x+10y≤135 冲突。|
|137282577|6x+4y≤145 时 60x+y≤1450，却要求 ≥1500。游戏厅第二项原文 45 未编码，缺项变成 1。|
|-996226930|max 50x+30y，x≥100、y≥2x，沿 (1,2) 增长。原文 500 人上限未进声明。|
|31495053|max 150x+200y，y≥3x、x≥100、x+y≥1000，可沿 (1,3) 增长。|
|381702316|max 300x+1800y，y≥10、6x+30y≥10000、−0.55x+0.45y≤0，固定可行 y 增大 x 即可。|

以下三题 XML 包根后均可通过 ElementTree。矩阵按 x、y、右端值排列，x,y≥0。

### 面包店，完全一致 · 793774916

双方 max 10x+11y，x≤50，y≤30，x+y≤50。香草单位利润更高，先做 30，再做 20 份巧克力，利润 530。

原题

```text
A bakery sells two types of cakes. They sell a chocolate cake and a vanilla cake. Let's say they make x1 chocolate cakes, at a profit of $10 each, and x2 vanilla cakes, at a profit of $11 each (x1 and x2 are unknowns both greater than or equal to 0). The daily demand for these cakes is at most 50 chocolate cakes and at most 30 vanilla cakes. The bakery is short staffed and can make a maximum of 50 cakes of either type per day. How much of each cake should the bakery make in order to maximize profit?
```

数据集实体（字符起点）及变量索引

```text
47 chocolate cake/VAR | 68 vanilla cake/VAR | 105 chocolate cakes/VAR | 127 profit/OBJ_NAME | 138 10/PARAM | 154 vanilla cakes/VAR | 174 profit/OBJ_NAME | 185 11/PARAM | 287 at most/CONST_DIR | 295 50/LIMIT | 298 chocolate cakes/VAR | 318 at most/CONST_DIR | 326 30/LIMIT | 329 vanilla cakes/VAR | 387 maximum/CONST_DIR | 398 50/LIMIT | 488 maximize/OBJ_DIR | 497 profit/OBJ_NAME
{'chocolate cake': 0, 'vanilla cake': 1, 'chocolate cakes': 0, 'vanilla cakes': 1}
```

Team Long 原始声明（按题拼接）

```text
<DECLARATION><OBJ_DIR> maximize </OBJ_DIR><OBJ_NAME> profit </OBJ_NAME> [is] <VAR> chocolate cakes </VAR> [TIMES] <PARAM> 10 </PARAM><VAR> vanilla cakes </VAR> [TIMES] <PARAM> 11 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 50 </LIMIT><CONST_TYPE> [UPPER_BOUND] </CONST_TYPE> [for] <VAR> chocolate cakes </VAR></DECLARATION><DECLARATION><CONST_DIR> at most </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 30 </LIMIT><CONST_TYPE> [UPPER_BOUND] </CONST_TYPE> [for] <VAR> vanilla cakes </VAR></DECLARATION><DECLARATION><CONST_DIR> maximum </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 50 </LIMIT><CONST_TYPE> [SUM_CONSTRAINT] </CONST_TYPE></DECLARATION>
```

GT 解析后 `('maximize', [10.0, 11.0], [[1.0, 0.0, 50.0], [0.0, 1.0, 30.0], [1.0, 1.0, 50.0]])`，求解 `('optimal', 530.0)`。

Pred 解析后 `('maximize', [10.0, 11.0], [[1.0, 0.0, 50.0], [0.0, 1.0, 30.0], [1.0, 1.0, 50.0]])`，求解 `('optimal', 530.0)`。

### 格式合法，数值偏移 · 368302984

双方 max 8x+6y。GT 为 10x+20y≤2000、20x+15y≤2500，取 (125,0) 达到上界 1000。预测只剩 20x+15y≤2000，把第二行左端与第一行上限拼接，取 (100,0) 达到 800。

原题

```text
A kitchen prepares diced onions and carrots each involving both peeling and cutting. To prepare a container of diced onions takes 10 minutes of peeling and 20 minutes of cutting. To prepare a container of diced carrots takes 20 minutes of peeling and 15 minutes of cutting. There are 2000 minutes of peeling time and 2500 minutes of cutting time available. If the profit per container of diced onions is $8 and the profit per container of diced carrots is $6, how many containers of each should be prepared to maximize profit?
```

数据集实体（字符起点）及变量索引

```text
19 diced onions/VAR | 36 carrots/VAR | 111 diced onions/VAR | 130 10/PARAM | 156 20/PARAM | 205 diced carrots/VAR | 225 20/PARAM | 251 15/PARAM | 284 2000/LIMIT | 317 2500/LIMIT | 346 available/CONST_DIR | 364 profit/OBJ_NAME | 388 diced onions/VAR | 405 8/PARAM | 415 profit/OBJ_NAME | 439 diced carrots/VAR | 457 6/PARAM | 510 maximize/OBJ_DIR | 519 profit/OBJ_NAME
{'diced onions': 0, 'carrots': 1, 'diced carrots': 1}
```

Team Long 原始声明（按题拼接）

```text
<DECLARATION><OBJ_DIR> maximize </OBJ_DIR><OBJ_NAME> profit </OBJ_NAME> [is] <VAR> diced onions </VAR> [TIMES] <PARAM> 8 </PARAM><VAR> diced carrots </VAR> [TIMES] <PARAM> 6 </PARAM></DECLARATION><DECLARATION><CONST_DIR> available </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 2000 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> diced onions </VAR> [TIMES] <PARAM> 20 </PARAM><VAR> diced carrots </VAR> [TIMES] <PARAM> 15 </PARAM></DECLARATION>
```

GT 解析后 `('maximize', [8.0, 6.0], [[10.0, 20.0, 2000.0], [20.0, 15.0, 2500.0]])`，求解 `('optimal', 1000.0)`。

Pred 解析后 `('maximize', [8.0, 6.0], [[20.0, 15.0, 2000.0]])`，求解 `('optimal', 800.0)`。

### 西装，预测不可行 · -176363722

双方 max 600x+800y。GT 为 x+2y≤150、4x+5y≤300、x≥40，(40,28) 达到 46400。预测为 4x+5y≤150、x≥40，光是 4x 就至少 160。

原题

```text
A suit store makes 2-piece and 3-piece suits. To make a 2-piece suit requires 1 hour of measuring and 4 hours of stitching. To make a 3-piece suit requires 2 hours of measuring and 5 hours of stitching. The store has 150 hours of measuring time and 300 hours of stitching time available. In order to stay in business, at least 40 2-piece suites should be made. The profit per 2-piece suit is $600 and the profit per 3-piece suit is $800. Formulate a LP to maximize profit?
```

数据集实体（字符起点）及变量索引

```text
19 2-piece/VAR | 31 3-piece suits/VAR | 56 2-piece suit/VAR | 78 1/PARAM | 102 4/PARAM | 134 3-piece suit/VAR | 156 2/PARAM | 181 5/PARAM | 217 150/LIMIT | 249 300/LIMIT | 277 available/CONST_DIR | 318 at least/CONST_DIR | 327 40/LIMIT | 330 2-piece suites/VAR | 365 profit/OBJ_NAME | 376 2-piece suit/VAR | 393 600/PARAM | 405 profit/OBJ_NAME | 416 3-piece suit/VAR | 433 800/PARAM | 456 maximize/OBJ_DIR | 465 profit/OBJ_NAME
{'2-piece': 0, '3-piece suits': 1, '2-piece suit': 0, '3-piece suit': 1, '2-piece suites': 0}
```

Team Long 原始声明（按题拼接）

```text
<DECLARATION><OBJ_DIR> maximize </OBJ_DIR><OBJ_NAME> profit </OBJ_NAME> [is] <VAR> 2-piece suit </VAR> [TIMES] <PARAM> 600 </PARAM><VAR> 3-piece suit </VAR> [TIMES] <PARAM> 800 </PARAM></DECLARATION><DECLARATION><CONST_DIR> available </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 150 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> 2-piece suit </VAR> [TIMES] <PARAM> 4 </PARAM><VAR> 3-piece suit </VAR> [TIMES] <PARAM> 5 </PARAM></DECLARATION><DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 40 </LIMIT><CONST_TYPE> [LOWER_BOUND] </CONST_TYPE> [for] <VAR> 2-piece suites </VAR></DECLARATION>
```

GT 解析后 `('maximize', [600.0, 800.0], [[1.0, 2.0, 150.0], [4.0, 5.0, 300.0], [-1.0, -0.0, -40.0]])`，求解 `('optimal', 46400.0)`。

Pred 解析后 `('maximize', [600.0, 800.0], [[4.0, 5.0, 150.0], [-1.0, -0.0, -40.0]])`，求解 `('infeasible', None)`。

## 12. 工业扩展 IR 的边界

`industrial/ir_coverage.py` 按 model.md 的结构特征筛查 223 例。旧格式 0，扩展 IR 143（64.13%），是表示能力估计。`build_ir.py` 和 `results/ir_groundtruth` 构造六例参考 IR，`ir_schema.py` 检查，`ir_compiler.py` 编译，`ir_solve.py` 求解。六例均验证、编译、执行，变量域和约束数量等结构核对通过，不能据此证明任意文本生成的模型等价。

`results/ir_eval_report.md` 首轮 300 秒上限命中 3/6，f2gap201600 得 76453、flugpl 得 1201500，二者证明最优；ej 达时间限制但现有解 25508 命中。`ir_retry_report.txt` 只给另外三例各 900 秒，30n20b8 用 440.7 秒证得 302，gen-ip016 得 9455.57 对参考 9476.155197，ex9 未返回有效值。合计命中 4/6，证明最优 3/6。与上节自动生成不同，也与缩减的 24 篇工业文本分开。

## 13. 正式成绩

### 标准 Test 289 题

`experiments/phase14/test/results` 下 metrics、done、grammar 与本次从本地 official_cases.json 提取的逐题计数相互核对。来自同一 UIUC 权重，`scripts/phase13/uiuc/job.py`、infer13.py 和 `scripts/phase14/test/prepare.py` 确认实际 batch 8、Beam 4，非采样。B4 加入语法 logits processor，实际 9141 次调用。B1 基线指 XLM-R + UIUC，不是官方 Task 2 基线。

|组|上游与解码|DA|目标向量相等|Strict XML|Parse|整题|FP/FN|
|---|---|---:|---:|---:|---:|---:|---:|
|B1|XLM-R，普通|77.60%|202，69.90%|260，89.97%|273，94.46%|151|205/47|
|B2|DeBERTa + context 重排，普通|80.00%|217，75.09%|275，95.16%|280，96.89%|171|182/43|
|B4|同 B2，语法约束|80.89%|220，76.12%|287，99.31%|282，97.58%|175|175/40|

官方 scoring.overall_score 为 1−Σ(FP+FN)/1125，1125=289 个目标+836 条约束。目标向量不符与没匹配到参考行的预测计 FP（每题封顶），约束数量不足计 FN。整题指 FP+FN=0。目标向量匹配不单独保证优化方向正确。Parse 只检查解析目标 terms 非空，允许容错，和 Strict XML 没有包含关系。B4 的 grammar.valid 为 288，与 287 也不同。B4_unified 附加实验为 80.44%、173 题，grammar.calls=0，不能当作等配置约束解码复现。

### Dev 99 题与诊断

`phase13/end_to_end/metrics.csv` 的 Beam 4 B1/B2/B3/B4 分别 76.41%、79.49%、76.92%、79.49%，整题 40、51、42、51。B3 只在原上游加语法约束。Test 未据此虚构 B3。greedy 和三种子见前文。

`task1_retrieval/oracle.py::intervene` 每次删掉 N0 某一类预测，保留其他类，依次插入该类 Gold，半开字符区间有重叠则跳过并记录，按起点排序。`phase12/oracle.csv` 从 76.15% 到 CONST_DIR 79.74%（+3.59 pp）、OBJ_NAME 79.49%（+3.33）、VAR 78.72%（+2.56）、PARAM 74.62%（−1.54）、LIMIT 76.41%、OBJ_DIR 76.15%。百分点按未舍入值求差。这是敏感性诊断，类别间有冲突且生成依赖上下文，不能相加或解释成保证收益。

## 14. 排障经验

- 子词检索提高的两个内部标签在接口消失，因此增加词级和下游对照。
- 词表差一行用有序 token ID 检查定位。生成前缀问题另靠恢复 BART 原配置解决。
- 早期工业小数被切断，改为完整带符号小数匹配并回读字符跨度；同一实例两个版本锁在同一划分。
- 语法通过仍可能拼错系数与限值。逐题查看规范矩阵，并把 GT 不可行、无界与生成错误分开。

## 15. 答辩主线

先展示 289 题增加 24 道整题，再用药片题说明实体高亮改变下游系数。用厨房题解释 XML 可解析、模型可求解、业务答案正确三者的差距。最后用工业对照说明少样本微调改善了实体识别和输出稳定性，工业表示及正确系数恢复依然困难。

## 16. PPT 修改建议

1. 标准 Test 写“上游组合 +2.40 pp，加语法再 +0.89 pp”，缺少 Test 单独替换编码器的同条件对照，不能把全部增益归给检索。
2. Dev 86.76% 注明 Team Long 原评测，另列保存预测重算 85.13%。写“单次求解验证，GT 可解子集同值 56/90”，勿画自动纠错箭头。
3. 工业 98.08% 是适配后 4 篇 Dev 的 NER，27 秒是首轮。10/10 是格式，6/10 是方向命中，完整目标 0/10。IR 的 143/223 为结构覆盖估计，手构六例累计四次命中、三次证优。
4. 说明标准评分借用变量映射，模型没有接收参考声明。保留失败例，避免把规则确认说成逐实体人工金标。

文中 NL4Opt 题目引自 NL4Opt competition 的 generation_data，许可见 `reproduction/NL4Opt-LICENSE`。工业示例为本项目缩减实例生成的实验题面及模型输出。
