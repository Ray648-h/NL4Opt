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

## 课程答辩与 Task 1 复现

[技术交接、真实案例和完整指标](docs/FINAL_GPT_HANDOFF.md) · [标准 Test 计数](experiments/phase14/test/results) · [工业评估](experiments/phase14/evaluation/math_summary.csv)

本分支在上游 Task 2 基础上补充 Task 1、检索、重排、输入适配和评测。以下命令在 Git 根运行。第一条需要 PyTorch、NumPy、pytest 等项目依赖。第二条用 Python 标准库复核 Test 声明准确率、整题数、XML 和解析数。

```bash
python3 -m pytest -q tests/test_e2e.py task1_retrieval/test_core.py task1_span/test_phase13.py
python3 - <<'PY'
from pathlib import Path
import csv
for m in ['B1','B2','B4']:
    with (Path('experiments/phase14/test/results')/m/'case_counts.csv').open() as f:
        rows=list(csv.DictReader(f))
    def total(k):
        return sum(int(x[k]) for x in rows)
    n=len(rows)+total('reference_constraints')
    print(m, len(rows), round(100*(1-(total('fp')+total('fn'))/n),2), total('full'),total('syntax'),total('parsed'))
PY
```

CPU 求解复核需要 SciPy、NumPy、word2number 等解析依赖，以及另行取得的 [NL4Opt 官方数据](https://github.com/nl4opt/nl4opt-competition)。将 NL4OPT_DEV 指向 generation_data/dev.jsonl 的绝对路径。在 Git 根执行下列命令，无需 GPU。

```bash
out=$(mktemp -d)
(cd teamlong && PYTHONPATH="$PWD:${PYTHONPATH:-}" python3 solver/solve_validate.py \
  --test-file "${NL4OPT_DEV:?set NL4OPT_DEV}" --pred-file solver/pred_greedy.json \
  --report-md "$out/validation.md" --report-csv "$out/table.csv")
```

### 历史工作区

完整推理依赖另行准备的权重、数据和缓存。按 LLM4OR/phase10/NL4Opt 放置本仓库，官方 ner_data 的 train、dev 放入仓库 task1/data，generation_data 放入工作区 third_party/nl4opt-competition。仓库 scripts/phase12、phase13、phase14、research 为原工作区脚本快照，使用时放在工作区同名 scripts 子目录，避免覆盖现有文件。phase14/test/prepare.py 需要将 uiuc-nlp/improvements 放在工作区 experiments/phase13/upstream/improvements。以下从工作区根运行，分别需要原 Phase 12 缓存、已确认工业 Train/Dev 与冻结划分、完整工业预测和参考标签。

```bash
python3 phase10/NL4Opt/task1_retrieval/replay.py --mode gate --k 10 --tau 0.07 --weight 0.7
python3 scripts/phase14/prepare.py
python3 scripts/phase14/math_eval.py
```

训练入口为 scripts/phase10_train.py、task1_span/train13.py 和 scripts/phase14/run_industrial_ner.py。正式推理入口为 scripts/phase14/test/d1.py、scripts/phase13/uiuc/infer13.py，调度顺序见 scripts/phase14/test/run.sh。远程脚本依赖已有工作目录、隔离的 ner/gen 环境和自行设置的 NL4OPT_HOST。实验配置和模型指纹见 experiments 下的 config.yaml、done.json、ner_diagnostics.json。路径已去个人化。分支不含新模型、训练语料或向量库。完整实验依赖的私有运行产物不会由上述命令自动下载。
