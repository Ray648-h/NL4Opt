"""Report measured training, alignment and inference outcomes without reading parameter tensors."""
from pathlib import Path
import json,csv,datetime,re
R=Path(__file__).resolve().parents[2]
D=R/'experiments/phase13'
A=D/'deberta'
def read(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(p.open()))
def put(name,text):
    for root in (R,R/'phase10/NL4Opt'):
        (root/'docs'/('PHASE13_'+name+'.md')).write_text(text.strip()+'\n')
def md(data,cols):
    def line(xs):return '| '+' | '.join(xs)+' |'
    return '\n'.join([line(cols),line(['---']*len(cols))]+[line([str(r[k]) for k in cols]) for r in data])
c=read(A/'config.yaml')
history=rows(A/'training_log.csv')
best=min(history,key=lambda r:float(r['dev_loss']))
peak=max(history,key=lambda r:float(r['f1']))
log=(A/'train.log').read_text()
dates=[datetime.datetime.fromisoformat(x) for x in re.findall(r'(?m)^\d{4}-\d\d-\d\dT\S+',log)]
wall=(dates[-1]-dates[0]).total_seconds() if len(dates)>=2 else 'unknown'
put('DEBERTA',f"""# DeBERTa-v3-large 训练

官方 [microsoft/deberta-v3-large](https://huggingface.co/microsoft/deberta-v3-large/tree/{c['revision']}) 固定版本 {c['revision']}。服务器直连超时，经 hf-mirror.com 传输，按官方 API 元数据核验两个 Git blob 和两个 LFS 文件。预训练 pytorch_model.bin SHA-256 为 dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5。未沿用其他编码器权重。配置与摘要见 deberta/config.yaml、source.json、dl.log、inputs.sha256 和 best.sha256。

[DeBERTa](https://arxiv.org/abs/2006.03654) 分离内容与位置表示。[DeBERTaV3](https://arxiv.org/abs/2111.09543) 使用替换词检测预训练。这里对官方 24 层、1024 隐藏维编码器全量微调，保留大小写，首子词 → Dropout 0.1 → Linear(1024,13) → 兼容 CRF。CRF 似然在 float32 中计算，BIO 禁止转移用于 Viterbi 和后续边缘概率。对照沿用 XLM-R 原训练结果，两种模型的训练粒度和预处理不同，不能把差异全部归于编码器。

RTX 4090，PyTorch 2.6.0，CUDA 12.4，Transformers 4.46.3，BF16，batch 16，seed 42。AdamW 学习率分别 1e-5 和 5e-5，weight decay 0.01，线性预热 10%，梯度裁剪 1，最多 15 轮，Dev loss 连续 3 轮未改善则停。真实训练两题反传、更新、保存、strict=True 重载，完成实体导出及 Dev 两题评分。正式训练重新从预训练权重初始化。

**最低 Dev loss** 在第 {best['epoch']} 轮，loss {float(best['dev_loss']):.4f}，词级 F1 {100*float(best['f1']):.2f}%。**最高 Dev F1** 在第 {peak['epoch']} 轮，为 {100*float(peak['f1']):.2f}%，只作补充。逐类 P/R/F1 见 training_log.csv。

合计 {len(history)} 轮，各轮记录时间总计 {sum(float(r['seconds']) for r in history):.1f} 秒，含验证和最佳模型写入，不含每轮末尾 last.pt 保存。脚本墙钟 {wall} 秒，包含冒烟、初始化、全部保存与导出。两者差额不能全部归于训练。训练进程 CUDA 峰值 {max(float(r['peak_MiB']) for r in history):.1f} MiB。多任务共享 GPU，时间不作独占硬件基准。

{md([{k:round(float(r[k]),5) for k in ['epoch','train_loss','dev_loss','f1','peak_MiB','seconds']} for r in history],['epoch','train_loss','dev_loss','f1','peak_MiB','seconds'])}
""")
a=read(A/'alignment.json')
put('TOKEN_ALIGNMENT',f"""# 跨分词器对齐

X 为既有 XLM-R，逐词小写，PAD 1 包裹题目且两个哨兵在 CRF 中有效，批内补位无效。D 为 DeBERTa，保留大小写，特殊 ID 为 {c['special']}。Fast 转换因 sentencepiece 生成代码 7.36.1 与 protobuf 5.29.6 冲突，改用官方 Slow tokenizer。逐词切分并显式记录词编号，按 tokenizer 构建 CLS/SEP，attention_mask 排除 PAD。CRF 只处理首子词，续片和特殊位置无额外标签。未修改共享环境。

{md([dict(split=s,**v) for s,v in a.items()],['split']+list(a['dev']))}

changed_case 是 D 在大小写处理改变后分词发生变化的词数。lost_at_50 为按词首位置模拟 50 子词截断的受影响标注数，仅用于有监督的训练与 NER Dev。实际读取完整问题，未使用滑窗，未丢失监督实体。旧 reader 的默认值 50 未用于正式训练。按完整 XLM-R ID 串唯一映射两套 Dev 顺序。生成原文用非空 tokens 索引和半开字符区间回切，sentence_id 字段取题号。见 gen_alignment.jsonl、industrial_alignment.jsonl。
""")
w=read(A/'weights.json')
put('ENSEMBLE',f"""# 双模型集成

[VTCC-NLP](https://arxiv.org/abs/2212.07219) 使用 XLM-R、BART 和 DeBERTa-V3。本项目只融合 XLM-R 与 DeBERTa，BART 用于下游生成。检索思路参考 [StructShot](https://aclanthology.org/2020.emnlp-main.516/) 和 [kNN-NER](https://arxiv.org/abs/2203.17103)，采用本项目的完整短语候选和结构化打分。

分别在两个原生序列上用起止分数、转移和 BIO 约束做 log-space forward-backward。XLM-R 边缘分布取词首，D 原生词级；按完整词表面、题号、字符位置对齐。分布以 λ 加权 XLM-R、1−λ 加权 D，取 log 后仅用合法 BIO 约束解码。不会叠加第二次学习转移。小序列穷举核对边缘分布；分别重放单模型原标签与原跨度，逐题验证。未将不同子词序号或隐藏向量直接平均。

D2 等权。D3 从 0.25、0.5、0.75 中按同一 NER Dev 词级精确跨度 F1 选 λ={w['selected']}，只做权重选择，未做概率校准。扫描结果 {w['word_F1']}。D1、D2 的导出边缘分布交给 F1、F2 进行词级结构重排。Dev 选参成绩不能外推成独立测试提升。
""")
