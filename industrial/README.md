# industrial/ — MIPLIB-NL 格式兼容筛选与适配

NL4Opt 课程大作业「工业数据集」模块。作用是把 MIPLIB-NL 的 223 个工业规模
MILP 实例，与现有 Task 2 模型的声明格式做兼容性筛选，并把可表达的子集转成
NL4Opt 兼容的 JSONL。对应方案文档的「二、工业数据集」与「四、核心实验二」。

## 文件

| 文件 | 作用 |
|---|---|
| `download.py` | 下载 MIPLIB-NL 到 `miplib_nl/`（GitHub + 镜像，幂等） |
| `build_ir.py` | 定义统一中间表示 IR，解析 `instance.json` + `model.md` |
| `filter_instances.py` | 扫描全部实例，按 NL4Opt 格式做可表达性分类，输出清单 |
| `industrial_adapter.py` | 把可表达问题转成 NL4Opt JSONL（含 `spans` NER 标注 + V1 变量域） |
| `declaration_xml.py` | V1 声明 XML 渲染/解析（stdlib，与 teamlong 语义对齐，可无依赖校验） |
| `build_samples.py` | 手工构造 2 个 V1 兼容样本 → `results/samples.jsonl` + `.xml` |
| `validate_samples.py` | 样本语义校验（round-trip + MILP 最优 + 整性间隙） |
| `analyze_zero_shot.py` | 解析 zero-shot 模型输出，验证「整性信息丢失」（V1 第 8 项） |
| `zero_shot_report.py` | 生成 7 维 pred/gold 逐条对照报告 → `results/zero_shot/zero_shot_report.md` |
| `miplib_nl/` | MIPLIB-NL 仓库（223 个实例，含 `.git`） |
| `results/` | 输出：`instance_manifest.csv/.json`、`industrial_demo.jsonl`、`samples.jsonl` |

## 用法

```bash
cd industrial

# 1) 数据已在 miplib_nl/（如缺失：python download.py）

# 2) 格式兼容性筛选 -> results/instance_manifest.csv|json
python filter_instances.py miplib_nl/dataset results

# 3) 适配器自检（合成连续 LP 示例，证明转换链路正确）
python industrial_adapter.py results
```

## 筛选规则（可表达 = 全部通过，否则记录原因）

NL4Opt Task 2 声明格式（`teamlong/parsers.py`）只支持：连续变量、命名变量上的
线性目标、7 种约束模板（sum / upperbound / lowerbound / linear / ratio / xby /
xy）。因此一个实例只要出现以下任一结构即判为「表示能力不足」，并记录具体原因：

- `binary_variables` — 存在 0-1 / 二元变量
- `integer_variables` — 存在整数变量
- `indexed_sets` — 集合索引 / `\forall` 量词 / 下标变量
- `summations` — 含 `\sum` 求和
- `equality_constraints` — 含 `=` 等式约束（NL4Opt 无等号）
- `no_model_md` — 缺 `model.md`，无法自动校验结构

**结论**：MIPLIB-NL 是工业规模 MILP，223 个实例几乎全部命中上述原因，直接可表达
子集为 0。这正是本模块要记录的结果，而非失败——它支撑了「现有声明语法无法表达
工业结构」这一研究结论，并为把整数/索引作为 Parser 扩展实验提供了依据。

## 说明

- `model.md` 是半结构化 markdown，解析全部是**启发式**（关键字 + 正则）；每项
  判定都写入 `instance_manifest.json` 的 `reasons`，可审计。
- `industrial_demo.jsonl` 是**合成**的连续 LP 示例（非 MIPLIB-NL），仅用于演示
  JSONL 输出格式与 `spans` 生成，报告中不要把它当成工业数据结果。
- 自然语言描述取自 `instance.json` 的 `abstract_problem`（填充参数后），参考
  数学模型（`model.md`）只用于生成标签/评价，不喂给模型，避免答案泄漏。

## V1：整数/二元变量声明扩展

目标：把「连续变量」声明格式扩到能表达整数/二元变量，从而让工业 MILP 的（手工降维）
片段成为可标注、可验证的样本。对应方案文档的「Parser 扩展实验」，**不**把整数偷偷
简化成连续。

- **变量域声明**（新）：`<DECLARATION><VAR>x</VAR><VAR_TYPE>[INTEGER]</VAR_TYPE></DECLARATION>`
  （`[BINARY]` / `[CONTINUOUS]` 同理）。JSONL 侧新增 `var_types`（解析器用，值为
  `integer|binary|continuous`）与 `var_declarations`（decoder 目标用，值为带括号 token）。
- **teamlong 改动（向后兼容）**：`constants.py` 增 `<VAR_TYPE>`/类型 token 并加入
  `SPECIAL_TOKENS`；`utils.py` 增 `vardecl` 分支；`data.py` 把 `var_declarations`
  拼进 decoder 目标；`parsers.py` 的 `ProblemFormulation` 增 `var_types` 字段并解析
  变量域（XML + JSONL 两条路径）。
- **样本（`results/samples.jsonl`，2 条，手工降维自真实 MIPLIB-NL）**：
  - `genip016_procurement_2`（整数，源自 `gen-ip016` 投资组合）：max 5A+7B，两条 ≤
    线性约束；整数最优 24 @ (A=2,B=2)，LP 松弛 24.1 → **整性间隙存在**。
  - `fast0507_crewcover_3`（二元，源自 `fast0507` 乘务集合覆盖）：min A+2B+C，两条 ≥
    覆盖约束；最优 2。
- **验证**：`python validate_samples.py` 通过（round-trip 一致、MILP 最优一致、整性
  间隙符合预期），并经真实 `teamlong/parsers.py` 双向 round-trip 复核。
- **zero-shot 已跑通（V1 第 6 项，WSL 成熟环境）**：用连续-only checkpoint
  （`baseline_span` + `baseline_prompt_in_attack_fix_const_2`）经 `teamlong/evaluate_decode_mix.py`
  对 `samples.jsonl` 解码（greedy / beam2 / constrained-beam2 三策略），结果在
  `results/zero_shot/results_pred_*.json`。**18/18 条生成声明均无 `<VAR_TYPE>` /
  `[INTEGER]` / `[BINARY]` token**（词表未扩展，模型物理上无法输出整性域），解析后
  `var_types` 全空 → 所有变量「按省略视为连续」。这本身就是「连续模型无法表达整性」
  的直接证据，无需假装简化。
- **语义对照（V1 第 8 项）**：`python analyze_zero_shot.py` 校验模型输出语义——整数样本
  连续 LP 松弛 24.1 ≠ MILP 24（**整性间隙存在**，缺 `[INTEGER]` 就改变最优值）；二元样本
  LP 2.0 = MILP 2（**负对照**：该 LP 恰好整性，缺 `[BINARY]` 不改变最优值）。三个策略的
  指标：accuracy 0.33（greedy/beam2）/ 0.17（constrained-beam2），parse_rate 1.0，
  grammar_validity 0.67 / 0.67 / 1.0。约束系数/结构在零-shot OOD 下部分失真属预期。
  完整 7 维逐条对照见 `results/zero_shot/zero_shot_report.md`（`python zero_shot_report.py`）。
- **待办（模型侧）**：few-shot 需 `resize_token_embeddings` 后微调（V1 范围内未做，按方案只做 zero-shot）。
