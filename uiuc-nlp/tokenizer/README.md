# Tokenizer — UIUC-NLP (subtask2, 第1名)

Base 是 `facebook/bart-large` 的 tokenizer（4 个文件），特殊标签在运行时由 `../constants.py` 的 `SPECIAL_TOKENS` 追加，不单独保存。

## 加载（与 `train.py` 一致）

```python
from transformers import AutoTokenizer
import sys; sys.path.insert(0, "..")   # 指向 uiuc-nlp/
import constants

tok = AutoTokenizer.from_pretrained("tokenizer/")   # 本目录
tok.add_tokens(constants.SPECIAL_TOKENS)            # 追加 30 个 NL4Opt 标签
```

## vocab 大小

- bart-large 基础 vocab = 50265
- SPECIAL_TOKENS 名义上 30 个，但 `ONE_TOKEN='ONE'` 已存在于 bart 词表（ID 16646），`add_tokens` 只真正新增 29 个
- 实际 vocab = 50265 + 29 = **50294**
- 对应 `best-checkpoint.mdl` 中 `resize_token_embeddings` 之后的维度，加载权重时二者必须一致，否则报 size mismatch。

## 文件来源

`facebook/bart-large` HF 缓存 `models--facebook--bart-large/snapshots/cb48c1365bd826bd521f650dc2e0940aee54720c`。
