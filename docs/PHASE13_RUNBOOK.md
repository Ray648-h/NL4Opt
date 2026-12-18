# Phase 13 运行与恢复

从 /Users/tintin7790/Code/Projects/LLM4OR 执行。分支 feature/task1-span-ensemble，保留历史实验目录。先看 START_HERE.md，再检查实际标记和日志。以下独立阶段用 tmux，已有同名任务时不要重复启动。Mac 需保持联网，休眠会暂停本机轮询。服务端任务在断开 SSH 后继续。

## 1　基础模型与训练

云端 ~/phase13 独立于 ~/phase12 和 ~/phase11。模型源元数据 experiments/phase13/deberta/source.json 来自 https://huggingface.co/api/models/microsoft/deberta-v3-large?blobs=true 。仅在新服务器首次部署时将它和 scripts/phase13/download.py 放到 ~/phase13，运行 tmux new -d -s dl13 'python3 download.py >dl.log 2>&1'。下载程序用镜像传输，在写 verified 前按固定版本校验 Git blob 和 LFS SHA-256。临时下载中断先检查 dl.log，不能手工补 verified。需要历史 ~/nl4opt/NL4Opt、~/phase12/results 和 ~/nl4opt/nl4opt-ner。

~~~
bash scripts/phase13/status.sh
bash scripts/phase13/run_phase13.sh
tmux new -d -s collect13 'bash scripts/phase13/collect.sh >experiments/phase13/collect.log 2>&1'
~~~

训练会话 train13，日志 ~/phase13/train.log。先执行真实 smoke，再从官方初始化重新开始。按 Dev loss 选主模型，最高 F1 只作补充。last.pt 包含优化器、调度器和随机状态，按完整轮恢复，完成后跳过。不可用其他版本的 last.pt。若 SSH 短暂拒绝连接，等待会话退出后再重试。collect13 在 complete 后先回传预测、小型 CRF 和日志，再下载两份最佳模型。检查 best.sha256 和 collect.log。last.pt、smoke.pt 留服务器，恢复训练前备份 last.pt。

## 2　CPU 阶段

~~~
python3 scripts/phase13/preflight_audit.py
tmux new -d -s span13 'bash scripts/phase13/span.sh'
tmux new -d -s ensemble13 'bash scripts/phase13/after_train.sh >experiments/phase13/after.log 2>&1'
~~~

span.sh 从 Phase 12 已验证的 train/dev/gen/industrial 和 CRF 缓存重建库。仅首次或需重建时启动。训练完成且短语阶段已结束后，after_train.sh 在本地核对输出，进行 forward-backward、D2/D3 和 F1/F2。看 ensemble_complete。工业仅使用冻结分组，人工复核前不计算工业 F1。

## 3　生成和评分

复用 EasyAI ~/phase11/uiuc11、~/nl4opt/nl4opt-gen。语法代码快照在 experiments/phase13/upstream/improvements。B2、B4 在 B4 评分前选定 F1，若输入与 D0 相同则用 P3。不得根据结果改选。先复制 Phase 12 的 N0_uiuc.jsonl 和 I0_uiuc.jsonl 到 inputs/D0.jsonl、inputs/I0.jsonl。串行或分队列二选一。

~~~
bash scripts/phase13/uiuc/submit.sh B1 B3 D0 I0 P3 P4 context S4 I3 I4
tmux new -d -s uiuc13auto 'bash scripts/phase13/uiuc/after.sh >experiments/phase13/uiuc_auto.log 2>&1'
bash scripts/phase13/uiuc/sync.sh
python3 scripts/phase13/uiuc/report.py
export MPLCONFIGDIR=/private/tmp/phase12plots
python3 scripts/phase13/visible.py
python3 scripts/phase13/industrial_summary.py
python3 scripts/phase13/progress.py
~~~

在首批结束后启动第二批。云端 ~/phase13uiuc 各队列使用独立锁，检查 status.txt、各方法 done.json 和输入哈希。失败时保留错误日志，只重跑缺失方法。阶段成功以已校验文件为准。生成口径在 end_to_end/metrics.csv 分开保存，不能直接将 greedy 与 beam 做受控对照。

## 4　汇总与验证

~~~
export MPLCONFIGDIR=/private/tmp/phase12plots
python3 scripts/phase13/outcomes.py
python3 scripts/phase13/final_report.py
python3 -m pytest -q phase10/NL4Opt/task1_span/test_phase13.py
(cd experiments/phase13/deberta && shasum -a 256 -c best.sha256)
(cd experiments/phase13/end_to_end && shasum -a 256 -c manifest.sha256)
~~~

对齐检查在服务器 ~/phase13 运行 scripts/phase13/alignment.py 的副本，使用与 train.sh 一致的 PYTHONPATH 和环境，读现有模型分词器与 Phase 12 缓存。它只输出统计，不能代替训练。模型报告的定性解释与图注对应本次归档结果。新试验要单独归档，不应沿用固定结论。Mac 归档含脚本、文档和轻量结果，完整模型保留于 experiments/phase13/deberta，云端保留断点。
