# Zero-shot 完整对照报告（V1 第 6 / 8 项）

模型：NL4Opt Task 2 连续-only 复现 checkpoint（Team Long 架构），
`baseline_span`（目标生成）+ `baseline_prompt_in_attack_fix_const_2`（约束生成），
`teamlong/evaluate_decode_mix.py` 混合解码。测试集：`industrial/results/samples.jsonl`（2 个手工
降维自 MIPLIB-NL 的样本）。参考模型 = 手工 MILP 暴力求解（`validate_samples.py`）。

> 结论先行：**18/18 条生成声明均无变量域 token**（`<VAR_TYPE>` / `[INTEGER]` /
> `[BINARY]`），词表未扩展导致整性信息物理上不可表达；目标函数方向/名称基本正确，
> 但约束方向、类型、系数在零-shot OOD 下普遍失真。

## 1. 总览指标

| 策略 | accuracy | parse_rate | grammar_validity |
|---|---|---|---|
| greedy | 0.3333 | 1.0000 | 0.6667 |
| beam2 | 0.3333 | 1.0000 | 0.6667 |
| constrained-beam2 | 0.1667 | 1.0000 | 1.0000 |

## 2. 逐条对照（pred vs gold）

每格 `✓/✗` 依次为 7 个维度中适用项的判定；`—` 表示该条不适用。

### 策略 `greedy`

#### genip016_procurement_2

| # | 类型 | 变量域 | 目标方向 | 目标名 | 目标系数 | 约束方向 | 算子 | 上限值 | 约束类型 | 约束系数 | 解析 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 目标 | ✗ | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| 2 | 约束 | ✗ | — | — | — | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| 3 | 约束 | ✗ | — | — | — | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |

#### fast0507_crewcover_3

| # | 类型 | 变量域 | 目标方向 | 目标名 | 目标系数 | 约束方向 | 算子 | 上限值 | 约束类型 | 约束系数 | 解析 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 目标 | ✗ | ✓ | ✓ | ✗ | — | — | — | — | — | ✓ |（丢变量 Package C）
| 2 | 约束 | ✗ | — | — | — | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| 3 | 约束 | ✗ | — | — | — | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ |


### 策略 `beam2`

#### genip016_procurement_2

| # | 类型 | 变量域 | 目标方向 | 目标名 | 目标系数 | 约束方向 | 算子 | 上限值 | 约束类型 | 约束系数 | 解析 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 目标 | ✗ | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| 2 | 约束 | ✗ | — | — | — | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| 3 | 约束 | ✗ | — | — | — | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ |

#### fast0507_crewcover_3

| # | 类型 | 变量域 | 目标方向 | 目标名 | 目标系数 | 约束方向 | 算子 | 上限值 | 约束类型 | 约束系数 | 解析 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 目标 | ✗ | ✓ | ✓ | ✗ | — | — | — | — | — | ✓ |（丢变量 Package C）
| 2 | 约束 | ✗ | — | — | — | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| 3 | 约束 | ✗ | — | — | — | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ |


### 策略 `constrained-beam2`

#### genip016_procurement_2

| # | 类型 | 变量域 | 目标方向 | 目标名 | 目标系数 | 约束方向 | 算子 | 上限值 | 约束类型 | 约束系数 | 解析 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 目标 | ✗ | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| 2 | 约束 | ✗ | — | — | — | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| 3 | 约束 | ✗ | — | — | — | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |

#### fast0507_crewcover_3

| # | 类型 | 变量域 | 目标方向 | 目标名 | 目标系数 | 约束方向 | 算子 | 上限值 | 约束类型 | 约束系数 | 解析 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 目标 | ✗ | ✓ | ✓ | ✗ | — | — | — | — | — | ✓ |（丢变量 Package C）
| 2 | 约束 | ✗ | — | — | — | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ |
| 3 | 约束 | ✗ | — | — | — | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ |


## 3. 代表策略 raw 声明（greedy）

三策略仅在细节上不同（见 §2 表）：genip016 第 2 条约束方向 `must not go above`，`beam2` 误生成 `cannot exceed`（greedy / constrained 正确）；fast0507 约束，`constrained-beam2` 把约束项强制截断为 `[for] VAR`（无系数），greedy / beam2 保留了系数。其余声明三策略一致。

### genip016_procurement_2

```
GOLD <DECLARATION><OBJ_DIR> maximum </OBJ_DIR><OBJ_NAME> processing yield </OBJ_NAME> [is] <VAR> Alpha </VAR> [TIMES] <PARAM> 5 </PARAM><VAR> Beta </VAR> [TIMES] <PARAM> 7 </PARAM></DECLARATION>
PRED <DECLARATION><OBJ_DIR> maximum </OBJ_DIR><OBJ_NAME> processing yield </OBJ_NAME> [is] <VAR> Alpha </VAR> [TIMES] <PARAM> 5 </PARAM><VAR> Beta </VAR> [TIMES] <PARAM> 7 </PARAM></DECLARATION>
```
```
GOLD <DECLARATION><CONST_DIR> cannot exceed </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 10 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Alpha </VAR> [TIMES] <PARAM> 2 </PARAM><VAR> Beta </VAR> [TIMES] <PARAM> 3 </PARAM></DECLARATION>
PRED <DECLARATION><CONST_DIR> cannot exceed </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 10 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> rack footprint </VAR> [TIMES] <PARAM> 11 </PARAM><VAR> Beta </VAR> [TIMES] <PARAM> 1 </PARAM></DECLARATION>
```
```
GOLD <DECLARATION><CONST_DIR> must not go above </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 11 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Alpha </VAR> [TIMES] <PARAM> 4 </PARAM><VAR> Beta </VAR> [TIMES] <PARAM> 1 </PARAM></DECLARATION>
PRED <DECLARATION><CONST_DIR> must not go above </CONST_DIR><OPERATOR> LESS_OR_EQUAL </OPERATOR><LIMIT> 11 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> thermal load </VAR> [TIMES] <PARAM> 10 </PARAM><VAR> Beta </VAR> [TIMES] <PARAM> 3 </PARAM></DECLARATION>
```

### fast0507_crewcover_3

```
GOLD <DECLARATION><OBJ_DIR> minimum </OBJ_DIR><OBJ_NAME> total cost </OBJ_NAME> [is] <VAR> Package A </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Package B </VAR> [TIMES] <PARAM> 2 </PARAM><VAR> Package C </VAR> [TIMES] <PARAM> 1 </PARAM></DECLARATION>
PRED <DECLARATION><OBJ_DIR> minimum </OBJ_DIR><OBJ_NAME> total cost </OBJ_NAME> [is] <VAR> Package A </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Package B </VAR> [TIMES] <PARAM> 2 </PARAM></DECLARATION>
```
```
GOLD <DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Package A </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Package B </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Package C </VAR> [TIMES] <PARAM> 0 </PARAM></DECLARATION>
PRED <DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LOWER_BOUND] </CONST_TYPE> [for] <VAR> Package A </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Package B </VAR> [TIMES] <PARAM> 1 </PARAM></DECLARATION>
```
```
GOLD <DECLARATION><CONST_DIR> a minimum of </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LINEAR_CONSTRAINT] </CONST_TYPE> [is] <VAR> Package A </VAR> [TIMES] <PARAM> 0 </PARAM><VAR> Package B </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Package C </VAR> [TIMES] <PARAM> 1 </PARAM></DECLARATION>
PRED <DECLARATION><CONST_DIR> at least </CONST_DIR><OPERATOR> GREATER_OR_EQUAL </OPERATOR><LIMIT> 1 </LIMIT><CONST_TYPE> [LOWER_BOUND] </CONST_TYPE> [for] <VAR> Package A </VAR> [TIMES] <PARAM> 1 </PARAM><VAR> Package B </VAR> [TIMES] <PARAM> 1 </PARAM></DECLARATION>
```

## 4. 七个分析维度汇总

| 维度 | 问题 | 结果 |
|---|---|---|
| 变量类型 | 是否识别 INTEGER / BINARY？ | **否**。18/18 条无变量域 token，解析 `var_types` 全空 → 整性丢失 |
| 目标函数 | 方向 / 变量正确？ | 方向、名称 2/2 全对；系数：整数样本全对，二元样本丢 `Package C` |
| 约束方向 | 上/下限正确？ | 整数样本：greedy/constrained 2/2、beam2 1/2（`must not go above`→`cannot exceed`）；二元样本：三种策略均 1/2（`a minimum of`→`at least`） |
| 约束结构 | 类型正确？ | 整数样本 2/2 对；二元样本 0/2（`LINEAR` 错成 `LOWER_BOUND`） |
| 约束系数 | 系数-变量对应正确？ | 整数样本 0/2 全错（把约束名 `rack footprint`/`thermal load` 幻觉成变量并串位）；二元样本 greedy/beam2 1/2、constrained 0/2（约束项被截断） |
| 解析结果 | 能否通过 Parser？ | parse_rate 1.0；grammar_validity greedy/beam2 0.67、constrained 1.0 |
| 求解结果 | 与参考模型语义等价？ | **否**。两层原因见 §5 |

## 5. 求解结果（语义等价性）

### genip016_procurement_2

- 参考 MILP 最优：**24**（maximum）；连续 LP 松弛：**24.1**
- 整性间隙：存在（预期存在）
- 语义等价性：**不等价**。模型输出无 `[INTEGER]`，求解器只能看到连续程序，最优值 24.1 ≠ 参考 24。此外零-shot 约束系数失真（幻觉变量名），生成的约束程序本身不是合法 LP，无法还原出参考模型。

### fast0507_crewcover_3

- 参考 MILP 最优：**2**（minimum）；连续 LP 松弛：**2**
- 整性间隙：不存在（负对照）
- 语义等价性：**数值上恰好一致**（负对照）。该 LP 松弛恰好整性，缺 `[BINARY]` 不改变最优值——说明「二进制域信息丢失」在无间隙问题时可能被掩盖，必须用带间隙的整数样本才能暴露。

> 结论：zero-shot 连续模型**无法表达**整数/二元变量域（表示能力不足），
> 且 OOD 下约束结构/系数失真。few-shot（`resize_token_embeddings` 后微调）是
> V1 之外、能让模型学习新变量域 token 的后续步骤。
