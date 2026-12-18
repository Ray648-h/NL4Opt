# 跨分词器对齐

X 为既有 XLM-R，逐词小写，PAD 1 包裹题目且两个哨兵在 CRF 中有效，批内补位无效。D 为 DeBERTa，保留大小写，特殊 ID 为 {'pad': 0, 'cls': 1, 'sep': 2, 'bos': 1, 'eos': 2, 'unk': 3}。Fast 转换因 sentencepiece 生成代码 7.36.1 与 protobuf 5.29.6 冲突，改用官方 Slow tokenizer。逐词切分并显式记录词编号，按 tokenizer 构建 CLS/SEP，attention_mask 排除 PAD。CRF 只处理首子词，续片和特殊位置无额外标签。未修改共享环境。

| split | words | changed_case | unknown_pieces | over_50_x | over_50_d | max_subwords_d | max_subwords_x | lost_at_50_x | lost_at_50_d | actual_lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 74376 | 5097 | 0 | 713 | 713 | 197 | 242 | 9295 | 7890 | 0 |
| dev | 11856 | 726 | 0 | 99 | 99 | 193 | 239 | 1415 | 1214 | 0 |
| gen | 11856 | 726 | 0 | 99 | 99 | 193 | 239 | 0 | 0 | 0 |
| industrial | 2560 | 182 | 0 | 24 | 24 | 167 | 231 | 0 | 0 | 0 |

changed_case 是 D 在大小写处理改变后分词发生变化的词数。lost_at_50 为按词首位置模拟 50 子词截断的受影响标注数，仅用于有监督的训练与 NER Dev。实际读取完整问题，未使用滑窗，未丢失监督实体。旧 reader 的默认值 50 未用于正式训练。按完整 XLM-R ID 串唯一映射两套 Dev 顺序。生成原文用非空 tokens 索引和半开字符区间回切，sentence_id 字段取题号。见 gen_alignment.jsonl、industrial_alignment.jsonl。
