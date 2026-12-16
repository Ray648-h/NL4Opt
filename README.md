# NL4Opt Subtask 2 — BART + Copy 复现与工业数据集扩展

本仓库复现 NeurIPS 2022「NL4Opt」竞赛 Subtask 2 的三种方案（官方基线、第 3 名
Team Long、第 1 名 UIUC-NLP），并附带一个**工业 MILP（MIPLIB-NL）初步探索**：把
工业实例与 Task 2 声明格式做兼容性筛选，并实验「让模型输出整数/二元变量域」。
代码基于 transformers 5.20.2 + PyTorch 2.x（CUDA）。

> 原始基线：[nl4opt/nl4opt-subtask2-baseline](https://github.com/nl4opt/nl4opt-subtask2-baseline)
> （原始说明保留在 [README.baseline.md](README.baseline.md)）

## 仓库内容

| 目录 | 内容 | 共享 dev accuracy |
|---|---|---|
| 根目录 | 官方基线（BART-base + copy + prompt） | 0.4598 |
| [`teamlong/`](teamlong/) | 第 3 名 Team Long（官方报告 0.867） | **0.8676** |
| [`uiuc-nlp/`](uiuc-nlp/) | 第 1 名 UIUC-NLP（BART-large + NER 高亮 + copy） | **0.8641** |
| [`industrial/`](industrial/) | 工业 MILP 格式兼容筛选 + 变量域扩展（初步探索） | — |

## 任务

给定线性规划（LP）题目的自然语言描述，生成其形式化建模（目标函数 + 约束的 XML
表示）。评分口径为 `scoring.overall_score = 1 - Σ(fp+fn)/Σd`（`scoring.py` 未改动）。

## 环境

- Python 3.10+
- PyTorch 2.x（CUDA）
- transformers 5.20.2

```bash
pip install torch transformers rouge beautifulsoup4 lxml word2number jsonlines
```

## 复现

1. 下载数据（本仓库**不含**数据集）：从
   [nl4opt-competition](https://github.com/nl4opt/nl4opt-competition) 的 `generation_task`
   目录取 `train.jsonl`、`dev.jsonl` 放入 `data/`。
2. 训练（官方配方 `configs/baseline.json`，bart-base + copy + prompt，200 epoch，贪心解码）：
   ```bash
   python train.py --config configs/baseline.json
   ```
3. 评测：
   ```bash
   python test.py --gpu 0 --checkpoint output/baseline/<run>/best-checkpoint.mdl --test-file data/dev.jsonl
   ```

Team Long 与 UIUC-NLP 的复现细节分别见 [`teamlong/`](teamlong/) 与
[`uiuc-nlp/README.reproduction.md`](uiuc-nlp/README.reproduction.md)。

## 结果

在共享 dev 集（99 例）上的 per-declaration accuracy：

| 方案 | dev accuracy |
|---|---|
| 官方基线（贪心解码，num_beams=1） | 0.4598 |
| Team Long（greedy） | 0.8676 |
| UIUC-NLP（BART-large + NER 高亮） | 0.8641 |

注：官方报告的 `Acc = 0.60` 是在竞赛**隐藏测试集**上的结果（该集合未公开），与
共享 dev 集不可直接比较。

## 工业数据集探索（industrial/）

初步探索两个问题（详见 [industrial/README.md](industrial/README.md)）：

1. **格式兼容**：223 个 MIPLIB-NL 工业 MILP 实例中，0 个能被 NL4Opt Task 2 声明格式
   直接表达（二元/整数变量、集合索引、求和、等式约束等超出格式能力）。
2. **变量域扩展**：为声明格式新增 `<VAR_TYPE>[INTEGER/BINARY/CONTINUOUS]</VAR_TYPE>`，
   并实验「few-shot 微调让模型输出整性域」。结论是 2 样本 few-shot 下新 token 欠拟合，
   未能可靠区分 `[INTEGER]` 与 `[BINARY]`（负结果，见
   `industrial/results/v2_comparison_report.md`）。

## 目录结构

```
.
├── configs/baseline.json   # 官方训练配方
├── generation_bart.py      # BART + copy 机制
├── model.py                # 训练 / 解码封装
├── parsers.py              # XML 输出解析
├── train.py / test.py      # 训练 / 评测入口
├── scoring.py              # 官方评分（未改动）
├── teamlong/               # 第 3 名 Team Long 复现
├── uiuc-nlp/               # 第 1 名 UIUC-NLP 复现
├── industrial/             # 工业 MILP 格式兼容 + 变量域扩展探索
├── data/                   # 数据集（需自行下载）
└── analysis/               # 迁移验证与错误分析脚本
```

## 参考

- 官方基线：<https://github.com/nl4opt/nl4opt-subtask2-baseline>
- 竞赛与数据：<https://github.com/nl4opt/nl4opt-competition>
- 竞赛冠军方法（NER 高亮 + BART-large）：<https://arxiv.org/abs/2212.13201>
