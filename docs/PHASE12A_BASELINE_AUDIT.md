# N0 复测与输入审计

实际运行以 scripts/phase10_train.py 和 scripts/phase10_predict_entities.py 为准。原版 train_model.py、evaluate.py、predict_tags.py 是参考入口。冻结第 7 轮 best.pt，SHA-256 为 6776abe51bc6dd75e7ac46e6dcf537cfdbd280d8f0bbf32ad81aead80f3e4939。严格加载，eval 和 inference_mode。运行日志、环境、逐位置 log 概率、BIO 和跨度见 experiments/phase12 的 run.log、ner.env、N0.jsonl。

1. task1/baseline/utils/reader.py 逐词小写，用 xlm-roberta-large 切分，去掉每词首尾特殊符号。整题两端放 pad ID 1，标 O，mask 有效。批内右补位 mask 无效。训练及 NER Dev 的 max_length 为 -1，导出路径上限 512，无滑窗。B 标签后续子词延展成 I。
2. model/ner_model.py 的 encoder 输出 [B,L,1024]。LeakyReLU 和 dropout 后进入 Linear(1024,13)，再 log_softmax。eval 下 dropout 关闭。编号 0–11 依次为 LIMIT、CONST_DIR、VAR、PARAM、OBJ_NAME、OBJ_DIR 的 B/I 对，12 是 O。
3. model/crf_compat.py 使用学习到的 13×13 转移、起止分数和 BIO 限制。core.decode 用相同的 -10000 禁止转移做批量 Viterbi。逐批对比原 perform_forward_step，Dev、Generation、工业均通过。训练首批也通过。关闭检索及权重为零都能恢复 N0。
4. reader_utils.extract_spans 与 metric.SpanF1 以子词闭区间和类型完全一致为准，排除 O。Dev 99 题 P 87.55%，R 89.41%，F1 88.4689%。逐类见 per_label_metrics.csv。
5. 导出仅取词首标签，再恢复空白位置并按原文映射字符半开区间。按完整 ID 序列能在两个 Dev 顺序间唯一配对 99/99。模型只读文本与 tokens。独立评分才访问声明。

工业最长 231 子词，Generation 最长 239，均无截断。24 条原文、实体和 Phase 11 输入完全相同，逐跨度回切文本无差异，BIO 与历史全部相同。只有 flugpl 的两个版本检出 VAR 和 OBJ_DIR，问题已出现在预测阶段。不能仅凭这次核对推断模型为何偏向 O。
