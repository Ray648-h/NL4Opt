# MIPLIB-NL 工业数据集预筛选盘点报告

> 本阶段**只做数据分析**：不训练模型、不修改原始数据。所有结论均由
> `industrial_inventory.py` 从 `miplib_nl/dataset/` 的 `instance.json`、
> `model.md`、`data/*.csv` 实际读取得到。无法自动判定的字段一律标记为「待人工核验」。

## 一、数据集清点

- 实例目录总数：**223**（`miplib_nl/dataset/` 下含 `instance.json` 的目录）
- `instance.json` 存在并可解析：**223**
- `model.md`（Ground-Truth 数学模型）存在：**180**；缺失：**43**
- `solve.py`（参考求解脚本）存在：**223**
- `data/` 非空：**211**；
  无外部数据（参数内联）的实例：**12**
- 自然语言描述非空：**223**；含非空 `optimal_value` 字段：**223**

**缺少文件的实例（待人工补全）**：

- 缺 `model.md`（43 个，多为 `neos-*`/`gen-ip*`/`uccase*` 等）：`bab1`、`bppc6-02`、`bppc6-06`、`comp07-2idx`、`comp08-2idx`、`comp12-2idx`、`comp21-2idx`、`gen-ip002`、`gen-ip054`、`gmu-35-40`、`gmu-35-50`、`iis-glass-cov`、`iis-hc-cov`、`markshare_5_0`、`neos-1430701`、`neos-2624317-amur`、`neos-2626858-aoos`、`neos-2652786-brda`、`neos-2656603-coxs`、`neos-2657525-crna`、`neos-3046601-motu`、`neos-3046615-murg`、`neos-3072252-nete`、`neos-3610040-iskar`、`neos-3610051-istra`、`neos-3610173-itata`、`neos-3611447-jijia`、`neos-3611689-kaihu`、`neos-3754480-nidda`、`neos-4333596-skien`、`neos-631517`、`neos17`、`p0201`、`prod1`、`prod2`、`proteindesign122trx11p8`、`ramos3`、`seymour1`、`uccase10`、`uccase12`、`uccase7`、`uccase8`、`uccase9`
- 无 `data/` 文件（12 个，参数内联在 instance.json）：`b-ball`、`chromaticindex1024-7`、`chromaticindex128-5`、`chromaticindex256-8`、`chromaticindex32-8`、`chromaticindex512-7`、`ej`、`ex1010-pi`、`sorrell3`、`sorrell4`、`sorrell7`、`wachplan`

> 结论：223 个实例都有 NL 描述与非空 `optimal_value` 字段，但其中 **43 个缺 `model.md`**、
> **12 个无外部数据文件**，另有 10 个 `optimal_value` 为不可行（infeasible/impossible，见第五节）。
> 缺 `model.md` 与无数据文件的实例需要在筛选前分别补写数学模型或确认数据来源。

## 二、数学模型特征（从 model.md 实际读取，非文件名推断）

变量族（去重后的变量名）计数，仅统计 180 个有 `model.md` 的实例：

| 变量域 | 变量族数 |
|---|---|
| 二元 binary | 368 |
| 整数 integer | 38 |
| 连续 continuous | 31 |
| 待人工核验 unknown | 113 |

- 文档级（全文关键词）含整数变量的实例：**67**；含二元变量：**164**
- 含求和 `\sum` 的实例：**167**；含等式约束：**131**
- 含逻辑/条件约束（if-then / big-M / indicator / at-most-one 等）：**119**
- 含非线性/复杂函数记号（sqrt/log/exp/|·|/frac/floor 等，是否真非线性**待人工确认**）：**8**
- 目标方向：minimize **128** / maximize **45** / 未识别 **7**
- 目标类型：linear **169** / nonlinear **0** / 未识别 **11**

> 变量族是「去重后的变量符号数」，而非展开后的变量总规模（如 `x_{i,j,t}` 展开为
> `|i|×|j|×|t|` 个变量）。展开规模需结合 `parameters` 与数据行数估计。
>
> 同样地，`约束数` 是「去重后的约束族数」：例如集合划分 `sum_j x_{i,j} = 1, ∀i`
> 只计为 1 条（一个族），展开后是 `|I|` 条。所以 air03 这类实例约束数显示为 1 是正常的。

## 三、自然语言描述质量检查

- NL 词数中位数：约 **205** 词
- NL 明确提及目标（min/max）的实例：**133**；未提及：**90**
- NL 明确提及整数 / 二元 / 连续变量域的实例：**33 / 30 / 27**
- NL 与模型变量域**不一致**（NL 说了某类型但模型里没有）：**22**
- NL 说了变量域但缺 model.md 无法核对：**9**

> 关键观察：绝大多数 NL 描述**不显式给出变量域**（只有约 1/7 会写 integer/binary/continuous），
> 变量域信息几乎只存在于 `model.md`。因此筛选时不能把「NL 没写类型」当作「连续」。

## 四、样本多标签分类

| 标签 | 含义 | 实例数 |
|---|---|---|
| A | 整数变量 | **67** |
| B | 二元变量 | **164** |
| C | 混合（离散+连续） | **21** |
| D | 复杂约束（求和/索引/等式/逻辑/非线性或约束>10） | **180** |
| E | 大规模（数据行≥5000 或 最大参数≥500 或 变量族≥20 或 约束≥15） | **115** |

（A–E 为多标签，同一实例可属于多个类别。）

## 五、求解可验证性

- 同时具备「Ground-Truth 模型 + 已知最优值 + 非空 NL」的可验证实例：**180**
- 其中最优值为**有限数值**（可对照求解）的实例：**172**
- 有最优值但缺 `model.md`（可求解、缺声明式模型）：**43**
- 需要人工核验的实例：**138**

**核验原因分布**：

- var_domain_unknown: 60
- no_model_md: 43
- nl_model_domain_mismatch: 22
- no_detected_variables: 17
- no_detected_constraints: 15
- no_data_csv_inline_params: 12
- nl_model_domain_unverifiable: 9
- reference_stub: 1

**已知不可行 / 无有限最优值的实例（10 个，`optimal_value` 为 infeasible/impossible）**：

`bnatt500`(infeasible)、`enlight11`(infeasible)、`enlight4`(infeasible)、`enlight9`(infeasible)、`flugplinf`(impossible)、`neos-2626858-aoos`(infeasible)、`neos-2656603-coxs`(infeasible)、`stein15inf`(infeasible)、`stein45inf`(infeasible)、`stein9inf`(infeasible)

> 说明 1：`needs_manual_verification` **不代表实例质量差**，只表示某项无法自动判断
> （变量域、约束/变量识别、NL-模型一致性等）。求解难度不在此列——凡有 `optimal_value`
> 者都记为「已知最优」，求解难度单独在候选表中标注。
>
> 说明 2：上面这些 `infeasible`/`impossible` 实例只有「已知不可行」这一求解状态、
> **没有有限最优值**可对照，因此不进入第六节的候选推荐（无法用「生成声明→求解→比最优值」验证）。
> 这**不代表它们质量差**，只是评测口径不同。

## 六、代表性候选推荐（15 个，仅用于后续筛选，不预设模型优劣）

候选从「基本合格」池（含 Ground-Truth 数学模型 + **有限**已知最优值 + 非空 NL）中
手工按变量域剖面/规模/约束结构/数据来源分层挑选，刻意覆盖 binary / integer /
mixed / continuous / 大规模 / 复杂索引/逻辑 / 待人工核验等各类，避免只挑结构简单
或同一家族(如 square*/pigeon*)的样本。**选择过程只看数据结构与可验证性，
完全不看任何模型的生成结果。** 已知「不可行」(infeasible/impossible) 的实例已排除
（无有限最优值可对照，详见第五节）。

| # | 实例 | 标签(A-E) | 变量域 | 数据行 | 约束 | 目标 | 推荐理由 | 建模难点 | 风险 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | air03 | B:binary D:complex E:large-scale | binary | 101,785 | 1 | minimize/linear | 纯二元集合划分(set partitioning)：等式+求和，101,785 数据行，MIPLIB 经典二元模型 | 大规模二元、等式集合划分 | 低（变量域已自动识别） |
| 2 | fast0507 | B:binary D:complex E:large-scale | binary | 472,358 | 1 | minimize/linear | 单一二元变量族、超大规模(472,358 行)最小化，检验极大规模二元情形 | 超大规模二元 | 低 |
| 3 | chromaticindex128-5 | B:binary D:complex | binary | 0 | 4 | minimize/linear | 索引二元变量+逻辑(at-most-one)着色约束，参数内联(无外部数据)，中等规模 | 逻辑(at-most-one)约束、参数内联 | 无外部数据文件，参数需从 instance.json 重建 |
| 4 | ex9 | B:binary D:complex | binary | 81 | 14 | maximize/linear | 四维索引二元变量 b_{p,i,j,r}（拼图旋转×位置×块）的复杂索引结构，14 条约束 | 高维索引变量、旋转/边界等式 | 低 |
| 5 | gen-ip016 | A:integer D:complex | integer | 724 | 1 | maximize/linear | 纯整数(单一变量族)最大化，经典整数规划，含外部数据(724 行) | 低（结构简单） | 低 |
| 6 | ej | A:integer D:complex E:large-scale | integer | 0 | 3 | minimize/linear | 纯整数、参数内联(max_param≈51015)、3 约束，代表内联参数整数模型 | 低 | 参数内联，需按参数重建 |
| 7 | flugpl | A:integer C:mixed D:complex | mixed_cont | 7 | 6 | minimize/linear | 多期机队规划：整数(机队/新购 S、A)+连续(加班容量 U)混合，6 约束，经典混合 MILP | 混合整数/连续、6 约束 | 低（连续域已从 R_+ 读取；S_1 连续与 S_t(t≥2) 整数在族级合并为 S） |
| 8 | f2gap201600 | B:binary D:complex E:large-scale | binary | 3,220 | 3 | minimize/linear | 大规模二元雇佣/覆盖模型(3,220 行)，最小化总薪资、每任务贡献≥阈值约束 | 大规模二元覆盖 | 低 |
| 9 | gsvm2rl5 | B:binary C:mixed D:complex E:large-scale | mixed_cont | 10,100 | 5 | minimize/linear | 鲁棒 SVM：二元(离群 z)+连续(u/b/ξ/α)混合，含 L1/绝对值线性化与 Big-M，结构复杂 | 绝对值/L1 线性化、Big-M、离群检测 | 非线性与辅助变量需人工核验 |
| 10 | mik-250-20-75-1 | A:integer B:binary C:mixed D:complex E:large-scale | mixed_discrete | 7,695 | 8 | maximize/linear | 二元+整数+连续三类齐备(4 族)、maximize、7,695 行，混合变量域典型 | 三类变量域混合、maximize | 低 |
| 11 | 30n20b8 | A:integer B:binary D:complex | mixed_discrete | 206 | 7 | minimize/linear | 小规模二元+整数混合(5 族、7 约束)，经典集合选择，便于人工核对 | 低 | 低 |
| 12 | graphdraw-gemcutter | A:integer B:binary D:complex E:large-scale | mixed_discrete | 69 | 17 | minimize/linear | 10 变量族、17 约束的复杂图绘制模型，含待核验变量域 | 17 约束、多变量族 | 5 个变量族域待人工核验 |
| 13 | supportcase33 | A:integer B:binary D:complex E:large-scale | mixed_discrete | 2,139 | 16 | maximize/linear | 16 约束、maximize 的支撑用例，含未知变量域，代表约束密集型 | 16 约束密集 | 1 个变量族域待人工核验 |
| 14 | pg | B:binary C:mixed D:complex E:large-scale | mixed_cont | 5,125 | 9 | minimize/linear | 6 变量族、9 约束，含 4 个未知域变量族，代表「部分变量域待核验」 | 中等 | 4 个变量族域待人工核验 |
| 15 | drayage-100-23 | D:complex E:large-scale | unknown_domain | 12,051 | 0 | minimize/unknown | 大规模(12,051 行)但 model.md 为业务化参考文档(无形式化变量/约束记号)，需人工重建声明 | 模型需从业务文档重建为声明式 | 变量与约束均待人工核验 |

### 候选选取说明与后续注意事项

1. **不泄漏 Ground-Truth 数学模型**：以上候选只用于评估「从 NL 生成声明」的质量；
   `model.md` 是评测用的真值，绝不能拼进模型输入。
2. **不预设模型优劣**：候选按数据剖面分层抽样，与任何模型的生成结果无关。
3. **不编造变量类型**：表内 `unknown` / 「待人工核验」表示类型未能从文本自动确定，
   需人工读 `model.md` 确认，禁止擅自填成 continuous/integer/binary。
4. **不覆盖原始数据**：`miplib_nl/` 保持不变，全部产物写入 `results/`。
5. 最终选定样本后，建议按 NL4Opt 声明格式**人工改写声明真值**（用 NL 中出现的变量名），
   并与 `optimal_value` 交叉校验可解性。
