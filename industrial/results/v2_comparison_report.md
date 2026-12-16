# V2 few-shot（扩展变量域）vs Baseline zero-shot（连续-only）对照报告

**核心问题**：让原来的连续优化模型学会输出整数/二元变量域，能否改善工业优化问题的建模结果？

> Baseline = 原始连续模型（`baseline_span` + `baseline_prompt_in_attack_fix_const_2`）zero-shot；
> V2 = 同一架构，从 Baseline checkpoint 初始化 + `resize_token_embeddings` 扩展 `<VAR_TYPE>`/`[INTEGER]`/`[BINARY]`，
> 在 2 个工业样本上 few-shot 微调（span dev acc 1.0；attack dev acc 1.0）。

## 1. 指标对照

| 策略 | 模型 | accuracy | grammar_validity | var_type_accuracy |
|---|---|---|---|---|
| greedy | Baseline | 0.3333 | 0.6667 | 0.0000 |
| greedy | V2 | 1.0000 | 0.5455 | 0.0000 |
| beam2 | Baseline | 0.3333 | 0.6667 | 0.0000 |
| beam2 | V2 | 1.0000 | 0.5455 | 0.0000 |
| constrained-beam2 | Baseline | 0.1667 | 1.0000 | 0.0000 |
| constrained-beam2 | V2 | 0.8333 | 1.0000 | 0.6000 |

- `accuracy`：逐声明精确匹配。V2 的 obj/const 声明在 few-shot 下已全部复现（1.0），但该指标**不覆盖变量域**——这也是为何 accuracy 很高、var_type_accuracy 却低。
- `var_type_accuracy`：单独度量变量域（integer/binary/continuous）。Baseline 无变量域输出，恒为 0。

## 2. V2 变量域逐变量判定

`→continuous` 表示该策略未生成 `<VAR_TYPE>`（模型省略，按连续处理）。

| 变量 | gold | greedy / beam2 | constrained-beam2 |
|---|---|---|---|
| genip016 Alpha | integer | continuous ✗ | binary ✗（声明内还混入乱码） |
| genip016 Beta | integer | continuous ✗ | binary ✗ |
| fast0507 Package A | binary | continuous ✗ | binary ✓ |
| fast0507 Package B | binary | continuous ✗ | binary ✓ |
| fast0507 Package C | binary | continuous ✗ | binary ✓ |

**关键观察**：
1. **非受限解码（greedy/beam2）完全省略 `<VAR_TYPE>` token**——`</VAR>` 后直接接 `</DECLARATION>` 或 `[TIMES]`（沿用原始连续模型的常见转移）。新 token 在 2 样本下未被可靠学到。
2. **grammar-constrained 解码能强制产出 `<VAR_TYPE>` 结构**（grammar_validity 1.0），但模型对所有变量**统一输出 `[BINARY]`**，把 genip016 的 `[INTEGER]` 也判成了 `[BINARY]`（var_type_accuracy 仅 3/5 = 0.60）。

## 3. 求解结果（语义等价性）—— 决定性维度

两个样本的"是否需要整性域"本质不同：

| 样本 | 参考最优 | LP 松弛（连续） | 整性间隙 | 变量域对求解是否关键 |
|---|---|---|---|---|
| genip016（integer） | **24**（max） | 24.1 | **有** | ✅ 关键：必须输出 `[INTEGER]` 才能还原 24 |
| fast0507（binary） | **2**（min） | 2 | 无 | ❌ 无关：连续 LP 已得 2 |

V2 各策略的实际建模结果：

| 策略 | genip016（参考 24） | fast0507（参考 2） |
|---|---|---|
| greedy / beam2 | 连续 LP 24.1 ≠ 24（省略变量域） | 连续 LP 2 = 2 ✓ |
| constrained-beam2 | 声明 `[BINARY]`（错误）→ 二值问题最优 12 ≠ 24 | 声明 `[BINARY]`（正确） |

- 唯一有整性间隙、真正需要变量域的 **genip016**，V2 反而没能给出正确类型（省略或误判 binary），无法还原参考 24。
- 无间隙的 **fast0507** 本就不需要变量域，连续模型已能还原 2。

## 4. 结论

1. **架构层面可行**：grammar-constrained 解码证明这套 TeamLong 架构可以结构化产出 `<VAR_TYPE>[INTEGER/BINARY]</VAR_TYPE>` 声明。
2. **但 2 样本 few-shot 不足以让新 token 被可靠学到**：新 token（`<VAR_TYPE>`/`[INTEGER]`/`[BINARY]`）仅有 5 个训练声明、且是随机/均值初始化的新嵌入。结果是非受限解码直接省略类型 token，受限解码则退化为"一律 `[BINARY]`"。
3. **对工业建模结果没有带来改善**：唯一需要整性域的 genip016（整数、有 gap）仍无法还原参考最优 24；无 gap 的 fast0507 本就正确。

**答案：在"2 个工业样本 few-shot"这一设定下，让原始连续模型学会输出整数/二元变量类型并不能改善工业优化问题的建模结果——瓶颈不在架构是否支持，而在新 token 的训练样本量不足以区分 `[INTEGER]` 与 `[BINARY]`。**

> 后续若要让该扩展真正生效，方向应是：为 `[INTEGER]`/`[BINARY]`/`[CONTINUOUS]` 提供更多训练样本（覆盖各类整性域），而非仅靠 2 样本 few-shot。
