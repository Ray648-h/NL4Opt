# Team Long（第 3 名）迁移说明

NeurIPS 2022 NL4Opt **subtask 2**（自然语言 → 形式化 LP 建模）第 3 名方案
（`bigdata-ustc/nl4opt`）的复现代码，已迁移到 **transformers 5.20.2** 可直接运行。

## 与 baseline 的关系

在官方 baseline（BART + Copy Mechanism，见仓库根目录）基础上加三点：

1. **FGM 对抗训练** —— `attack_utils.py` / `train_attack.py`
2. **span 输入** —— `data_per_declaration_span.py` / `train_span.py`
3. **双模型集成** —— `test_mix.py`（span 输出目标函数 OBJ_DIR、attack 输出约束 CONST_DIR，再加两条后处理规则）

## 迁移改动（transformers 4.x → 5.20.2）

- `AdamW`：`from transformers import AdamW` → `from torch.optim import AdamW`
- 删掉 `BeamSearchScorer` / `greedy_search` / `beam_search` / `get_encoder` → 改用公开 `model.generate()`
- copy 机制依赖 cross-attention，`output_attentions=True` 时 SDPA 不支持 → `attn_implementation="eager"`
- `generation_bart.py` 的 forward 内强制 `output_attentions = True`

## 训练结果（WSL2 + RTX 4060 Laptop GPU）

- **attack（FGM）**：dev 最优 0.5757 @ epoch 29（baseline 0.4598）；FGM 分数震荡大，约 epoch 124 提前停
- **span**：batch_size 8 / accumulate_step 4（有效 batch 32 不变）；训练中（目标 200 epoch）
- 评分口径：`accuracy` = per-declaration，`1 - Σ(fp+fn)/Σd`

## 运行

```bash
# 数据/模型缓存：bert/ 和 data/ 需从 baseline 软链或自行下载（见根目录 README.baseline.md）
python train_attack.py --config configs/prompt-in-attack_fix_const_2.json
python train_span.py   --config configs/span-in.json
python test_mix.py --checkpoint <span> --checkpoint-c <attack>   # 集成
```


## 迁移引入的 bug 与修复（2026-12-16）

`model_span.py` / `model_attack.py` 从被删除的内部 `greedy_search` / `beam_search` 迁移到
公开 `model.generate()` API 时引入两个 bug，压低了集成分数。现已在 `generate()` / `forward()`
中修复：

1. **`no_repeat_ngram_size=3`（bart-base 默认值）** —— 迁移后 `generate()` 未显式关闭
   no-repeat，bart-base 默认 `no_repeat_ngram_size=3`，会禁掉重复的 3-gram 子词。而
   `<OBJ_NAME>` / `</OBJ_NAME>` / `<PARAM>` / `</PARAM>` 这些多 token 标签彼此共享大部分
   subword（例如开闭标签共用的 3-gram `(7912,863,1215)`），导致闭标签里的 `_` 子词被禁、
   输出损坏。**greedy 与 beam 都受影响**。修复：`no_repeat_ngram_size=0`。

2. **概率-logits 双重 softmax** —— `CopyConditionalGeneration.forward` 输出的其实是
   **概率分布**（`softmax(lm_logits) * p_gen + copy_logits * (1 - p_gen)`），不是原始 logits；
   而 beam search 内部会对 logits 做 `log_softmax`，等于对概率再取一次 softmax，beam 打分被破坏
   （greedy 取 argmax 对 log 单调，故不受影响）。修复：decode 路径（`labels is None`）先
   `lm_logits = torch.log(lm_logits + 1e-7)` 转回对数概率。

顺带把 `num_beams` / `logits_processor` 透传进 `predict()` / `generate()`（默认仍为
`num_beams=1`，行为不变），以支持 beam 与受限解码实验。

修复后的集成 dev 准确率（与迁移版 baseline 同一对 checkpoint，仅代码差异）：

| 解码 | 准确率 |
| --- | --- |
| greedy（原 test_mix.py 口径） | **0.8676**（修复前 0.6649） |
| beam=4 | 0.8568 |
