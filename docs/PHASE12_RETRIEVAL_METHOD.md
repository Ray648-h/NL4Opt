# 冻结编码器和 CRF 的检索融合

先运行 features.py 取隐藏层与原始发射 log 概率，再运行 retrieve.py。H1 默认，H2 只用于 N6。用 PyTorch float32 精确余弦，关闭 TF32，512 行分块矩阵乘法，取前 32 个邻居，缓存索引、相似度、BIO 和 checkpoint 哈希。标签投票保留 13 类。对前 K 个邻居的相似度除以温度后做稳定 softmax，按标签加和得到 q。另测 1-NN 和等权多数票。

p 是模型的局部 softmax，不是 CRF 边缘概率。固定融合取 a=λ，动态门控取
~~~text
H(v) = -sum(v log v) / log(13)
a = λ H(p) (1-H(q)) sigmoid((max_cos - t)/0.025)
e' = log(normalize(max((1-a)p + a q, 1e-12)))
~~~
t 为 Dev 最大余弦的下四分位数 0.979638。低于 t−0.05 则动态权重为零。N4 在 p(O)≥0.95、同一非 O 标签投票≥0.85、最大相似度≥上四分位数 0.994681 时恢复到 λ。无邻居、关闭、零权重均原样回退。仅改内部子词，起止位置保留，最后用冻结 CRF 解码。

在 K=10、τ=0.07、λ=0.2 附近单因素扫描。K 取 5/10/20，τ 取 0.03/0.07/0.1/0.2，λ 取 0.1/0.2/0.3/0.5/0.7。按 Dev micro-F1 选各策略最优，平分按试验顺序。N5、N6 固定最佳 M1 参数。未用下游或工业成绩选参。开发集调参与报告共用数据，置信区间未校正选择偏差。

UIUC 保持 Phase 11 脚本、分词器、Copy BART-large、strict=True、batch 16、greedy 1 beam、max_length 511、不采样。输入只含 problem_id、document、spans，生成后分别调用统一和原生评分器。逐字节相同的输入复用本轮预测，done.json 记录来源，耗时也来自原运行。
