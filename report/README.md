# NL4Opt 报告图

报告用图与数据。图由 `make_figures.py` 从 `data.json` 生成（`python report/make_figures.py`）。

## 已画（数据齐全）

| 图 | 文件 | 内容 |
|---|---|---|
| 图2 | `fig2_three_approaches.png` | 三种方案共享 Dev 集 per-declaration accuracy |
| 图3a | `fig3_decoding_strategy.png` | 解码策略对比（Accuracy / Parse Rate / Grammar Validity） |
| 图3b | `fig3_grammar_mechanism.png` | Grammar-Constrained Decoding 机制示意 |
| 图6 | `fig6_coverage.png` | MIPLIB-NL 223 实例格式兼容性障碍 |
| 图7 | `fig7_v2_comparison.png` | 工业变量域扩展（V2）前后对比 |
| 图8 | `fig8_integer_impact.png` | 整数变量类型对求解结果的影响 |

## 待补（数据未跑完，见 `data.json`）

- **图4 多 seed**：`span_seed2022` 仍在服务器训练中（attack 3 个 seed、span 2 个 seed 已完成，数据已在 `data.json`）。
- **图5 loss 曲线**：span/attack 训练日志在远程 `…/nl4opt-teamlong/multiseed/logs/*.log`，本地 baseline 日志（`train_full.log`）为中断的部分运行、无 epoch 标记。

## 数据口径说明

- 图3 的 `grammar_validity` 采用真实复现值（greedy/beam4=0.4747，constrained-beam4=0.5051），来自 `uiuc-nlp/improvements/results_pred_*.json`；报告提纲中出现的 0.8788/0.8889 在结果文件中不存在，疑似论文原文口径，使用前需确认。
