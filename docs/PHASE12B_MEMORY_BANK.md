# 训练记忆库

713 道训练题，H1 为最后层原始上下文，H2 为最后四层均值。每个有效内部子词对应一行，排除特殊 ID 0、1、2、3、250001 和补位。memory.py 将数字归一、按词三元组比对，过滤同指纹训练题及与 Dev、工业输入的 Jaccard ≥0.85 的样本，本次排除 0。该筛查不能排除所有语义改写。没有使用隐藏测试标签或工业标签。工业按问题 ID 成对冻结。

M1 共 93,072 行，其中 O 为 68,195，约 73.27%。M2 固定随机种子 42，保留不超过 3000 的小类，对大类按标签 3000、同词 60 限额采样，歧义词允许额外保留最多 20 个 O 样本。M2 有 25,347 行，其中 O 为 7,964。N5 直接用 M1 的索引子集，未复制向量。

memory_bank/embeddings.npy 保存单位化 float32 H1，维度 1024，净载荷 381,222,912 字节。metadata.jsonl 逐行记录题号、词、BIO、实体和向量索引，sentence_id 取整题 ID，字符位置按 CoNLL 词之间补一个空格计算，不可移作原文偏移。labels.npy、label_mapping.json、balanced_indices.npy、memory_stats.json 由 manifest.json 校验。H2 在 train.pt，可重建。

本次建库计时 3.50 秒，CPU 进程峰值约 1.83 GiB。训练特征提取另用 13.93 秒，GPU 峰值 2968 MiB。详见 retrieval_statistics.csv，峰值为进程累计高水位，分块查询耗时不含模型前向或主机传输。
