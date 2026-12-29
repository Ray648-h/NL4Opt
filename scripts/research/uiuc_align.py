from pathlib import Path
import json,torch,ast
root=Path(__file__).resolve().parents[2]
d=root/'experiments/phase11/uiuc11'
read=lambda f:json.loads(f.read_text())
src=d/'uiuc-nlp'
a,b,c=[read(d/(k+'.json')) for k in ('fast','slow','mac')]
assert a['ordered']==b['ordered']==c['ordered'] and a['files']==b['files']==c['files']
ck=torch.load(root/'assets/checkpoints/uiuc/best-checkpoint.mdl',weights_only=True,map_location='cpu',mmap=True)
cfg=ck['config']
log=ast.literal_eval((src/'train_console.log').open().readline().split('Config: ')[1])
assert cfg==log
remote=read(src/'configs/remote_11gb.json')
assert all(cfg[k]==v for k,v in remote.items())
shape=list(ck['model']['bert.model.shared.weight'].shape)
assert shape==[a['final'],1024]
report=dict(commit='2da37532ac4b9ab8162e6002790fd2db67746272',training_commit='unknown',training_runtime='unknown',keys=list(ck),vocabs='absent' if 'vocabs' not in ck else str(ck['vocabs'])[:200],config=cfg,train_log_config_equal=True,remote_config_subset=True,embedding=shape,fast=a,slow=b,mac=c,probes_equal=a['probes']==b['probes'])
(d/'tokenizer_alignment.json').write_text(json.dumps(report,indent=2))
md=f"""# UIUC 分词器核验
直接用 AutoTokenizer 读取仅有 model_max_length 的本地目录会得到通用后端，缺失 BOS/PAD/EOS 角色，参考解码器构造时报 NoneType。显式指定 BartTokenizerFast 离线读取相同文件，校验基础角色 0/1/2/3/50264。没有新增基础符号。
采用合作仓库 2da37532 的离线文件。相对 9faffe11 仅新增 tokenizer 目录，训练和推理代码无差异。训练 commit 及实际依赖版本 unknown。权重配置与 train_console.log 首行一致，覆盖 remote_11gb.json 全部字段。顶层 {list(ck)}，vocabs={report['vocabs']}。

train.py 和 test.py 按 constants.py 原序一次 add_tokens。基础 50265，30 个字符串无重复，ONE 原有 ID 16646，所以净增 29。Fast {a['version']} 返回 {a['returned']}，Slow {b['version']} 返回 {b['returned']}。两个后端与本机逐项 ID 一致，均逐项单 token 编码并解码回原字符串。探针编码完全相同为 {report['probes_equal']}。实际生成遵循 Fast 路径。README 的 50295 未扣除已有词。没有重排或 resize。无训练时独立 ID 快照，证据来自原代码、词表与权重共同核对。

|序号|标签|原始 ID（空表示不存在）|追加后 ID|
|---|---|---|---|
"""
for i,row in enumerate(a['ordered'],1):
    md+=f"|{i}|"+chr(96)+row['token']+chr(96)+f"|{row['before'] or ''}|{row['after']}|\n"
(d/'tokenizer_alignment.md').write_text(md)
print(list(ck),report['probes_equal'])
