# 复现说明（Team UIUC-NLP，第 1 名）

> 原始代码与说明见 [README.md](README.md)。本文档记录本仓库对第一名方法
> 「Named Entity-Based Enrichment with BART」在 transformers 5.x 下的复现过程与结果。

## 迁移到 transformers 5.20.2

上游代码基于旧版 transformers（4.x）。本复现做了与根目录基线一致的迁移：

| 文件 | 改动 | 原因 |
|---|---|---|
| `train.py` | `AdamW` 改用 `torch.optim.AdamW` | 5.x 不再从 `transformers` 导出 |
| `model.py` | 解码改用公开 `model.generate()`，移除已删除的 `greedy_search` / `beam_search` 内部调用 | 5.x 删除内部解码方法 |
| `generation_bart.py` | forward 内强制 `output_attentions=True`，加载用 `attn_implementation="eager"` | copy 机制依赖 cross-attention，5.x 默认 SDPA 不支持返回 attention |

## 训练配方

采用 `configs/remote_11gb.json`（11 GB 显存，单卡）：

| 参数 | 值 |
|---|---|
| `bert_model_name` | `facebook/bart-large` |
| `batch_size × accumulate_step` | 2 × 16 = 32（有效 batch） |
| `learning_rate` | 5e-05 |
| `weight_decay` | 1e-05 |
| `max_epoch` | 400 |
| `warmup_epoch` | 5 |
| `max_position_embeddings` / `max_length` | 512 / 512 |
| `use_copy` | true |
| `per_declaration` | false |
| `enrich_ner` | true |

> 更小显存的等价配置：`configs/local_8gb.json`（batch 1 × accum 32）、
> `configs/local_8gb_b8.json`（batch 8，无 accumulate）。

## 结果

在共享 dev 集（99 例）上，单种子（seed 42）训练：

| 设置 | best dev accuracy |
|---|---|
| BART-large + enrich NER + copy（本目录） | **0.8641** |
| 官方基线 BART-base + copy（本仓库根目录） | 0.4598 |

说明：

- 训练进行到 **epoch 128 / 400** 时被主动停止（此时 dev 评测进行中），best dev accuracy
  已到 **0.8641**，对应的 `best-checkpoint.mdl` 已保存。完整 400 epoch 尚未跑完，继续训练
  有望进一步逼近官方在隐藏测试集上报告的水平（约 0.899，与共享 dev 集口径不同、不可直接比较）。
- 逐 epoch 的 `best dev set accuracy` 曲线见 [`train_console.log`](train_console.log)
  （约 2.3 MB）。
- 模型权重 `best-checkpoint.mdl` 约 1.6 GB，超出 GitHub 100 MB 限制，未随仓库提交
  （另存于训练服务器与本机）。有需要可从 `output/default/20261215_065924/best-checkpoint.mdl`
  获取。

## 复现命令

```bash
pip install torch transformers==5.20.2 rouge beautifulsoup4 lxml word2number jsonlines

# 数据：从 https://github.com/nl4opt/nl4opt-competition 的 generation_task 取
# train.jsonl / dev.jsonl 放入 data/

python train.py --config configs/remote_11gb.json --seed 42

python test.py --gpu 0 \
  --checkpoint output/default/<run>/best-checkpoint.mdl \
  --test-file data/dev.jsonl
```
