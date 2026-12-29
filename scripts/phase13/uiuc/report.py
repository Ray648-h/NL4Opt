"""Offline paired analysis on completed, checksummed UIUC results."""
import csv,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[3]
E=R/'experiments/phase13'
D=E/'end_to_end'
J=E/'joint_ablation'
J.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def lines(p):return {v['problem_id']:v for v in map(json.loads,p.read_text().splitlines())}
def save(p,data):
    if not data:return
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def spans(r):return {(x['start'],x['end'],x['label']) for x in r['spans']}
gold=lines(R/'experiments/phase11/uiuc11/inputs/A3.jsonl')
summary={}
paired=[]
identity=None
for done in sorted(D.glob('*/done.json')):
    d=done.parent
    k=d.name
    a=read(done)
    assert a['input']==hashlib.sha256((E/'inputs'/(a['name']+'.jsonl')).read_bytes()).hexdigest()
    if k.startswith('I'):continue
    cfg=read(d/'config.json')
    code=a['code'].copy()
    infer=code.pop('infer13.py')
    valid={hashlib.sha256(Path(__file__).with_name('infer13.py').read_bytes()).hexdigest()}
    if k in ('context','P3','P4','S4'):valid.add(hashlib.sha256((D/'audit/infer13_v1.py').read_bytes()).hexdigest())
    assert infer in valid
    key=[code,a['model'],a['tokenizer']]+[cfg[x] for x in ['training','bart','defaults']]
    if identity is None:identity=key
    assert identity==key
    m=read(d/'metrics.json')
    n=read(d/'uiuc_metrics.json')
    g=read(d/'grammar.json')
    assert bool(g['calls'])==(k in ['B3','B4'])
    c=read(d/'official_cases.json')
    pred=lines(d/'predictions.jsonl')
    assert len(c)==len(pred)==99
    summary[k]=dict(method=k,source=a['name'],beams=cfg['generation']['num_beams'],official=m['accuracy'],native=n['accuracy'],native_parse=sum(bool(row['direction']) for row in read(d/'uiuc_cases.json').values())/99,obj=m['objectives'],constraints=m['constraints'],full=m['full'],strict_XML=m['syntax_rate'],nonempty_objective=m['parse_rate'],invalid_xml=sum(not x['syntax'] for x in c.values()),empty_text=m['empty'],seconds=m['seconds'],**g)
    for ref in (['B1']+(['B3','B2'] if k=='B4' else []) if k.startswith('B') else ['D0']):
        if ref==k or not (D/ref/'done.json').exists():continue
        base=lines(D/ref/'predictions.jsonl')
        rb=read(D/ref/'official_cases.json')
        for p,x in pred.items():
            assert x['document']==base[p]['document']==gold[p]['document']
            b,t,h=map(spans,[base[p],x,gold[p]])
            r=dict(ref=ref,method=k,pid=p,changed=int(b!=t),enhanced_changed=int(x['enhanced']!=base[p]['enhanced']),xml_changed=int(x['raw_xml']!=base[p]['raw_xml']),added=str(sorted(t-b)),removed=str(sorted(b-t)))
            for label in ['VAR','CONST_DIR','OBJ_NAME','PARAM','OBJ_DIR','LIMIT']:
                for metric,u,v in [('TP',t&h,b&h),('FP',t-h,b-h)]:r[label+metric]=sum(z[2]==label for z in u)-sum(z[2]==label for z in v)
            for z in ['objective','matched','full','fp','fn']:r[z]=c[p][z]-rb[p][z]
            r['error_delta']=r['fp']+r['fn']
            paired.append(r)
save(D/'metrics.csv',list(summary.values()))
save(D/'paired.csv',paired)
save(J/'beam.csv',[x for k,x in summary.items() if k.startswith('B')])
def table(rows,cols):
    def line(v):return '| '+' | '.join(v)+' |'
    def fmt(x):return f'{x:.4f}' if type(x)==float else str(x)
    return '\n'.join([line(cols),line(['---']*len(cols))]+[line([fmt(r[c]) for c in cols]) for r in rows])
if not summary:quit()
text="""# Phase 13 UIUC 端到端与联合消融

同一批 99 道 Generation Dev，官方声明分母 390，目标 99、约束 291。official 为 Phase 10 统一口径，native 为 UIUC 原生评分。strict_XML 要求 XML 可解析且顶层均为声明，native_parse 按上游统计原生目标方向非空比例，nonempty_objective 为统一解析器得到非空目标的比例。valid 是按 tokenizer ID 去掉批填充后通过语法机并正确结束的题数。seconds 为推理阶段墙钟时间，含额外监测，可能与训练并行，不能用作纯解码速度基准。

""" + table(list(summary.values()),'method source beams official native obj constraints full strict_XML native_parse nonempty_objective invalid_xml valid empty_text seconds'.split())
text+="""

## 解码控制与审计

先固定 B2/B4 取 F1，只有 F1 的输入文件与 D0 逐字节相同才用 P3。未根据联合得分反向选择。全部使用冻结 Copy BART-large，词表 50294。B1–B4 为 4 beams，batch 8，最大长度 511，early_stopping=False，不采样，length_penalty 继承 Transformers 5.20.2 默认 1.0（原始配置 None，由生成配置全局默认值补全）。其他方法重新运行 greedy，batch 16。所有预测仅传入文本、题号和实体，Gold 仅供独立评分。每个结果的 done.json 记录输入、脚本、tokenizer 与权重哈希，未复用历史 greedy。

审计上游 42696949 的 grammar_state、constrained_decode 和 evaluate_decode，后者的 beam=4 及硬掩码配置用于本次对照。保留 Phase 11 的数据和双评分接口。实际调用 TextMappingModel.generate → bert.generate，在 B3/B4 传入计数包装后的 GrammarConstrainedLogitsProcessor，penalty=None；仅缓存语法状态允许集合。masked 为硬掩码使原本有限的候选分数变为负无穷的累计个数，ratio 为其占处理前有限候选的比例，剔除末位 PAD 的 beam。该比例不等同于自由生成的错误率。上游 DEAD 默认放行，此处检测到活动前缀 DEAD 或非末步没有有限候选立即报错。首轮 B3 到第 510 步强制 EOS 与语法冲突时监测停止，正式复跑保留上游负无穷掩码，不在最大长度处解禁任何词。empty 是没有有限候选的 beam 行数，末步仍交由 Transformers 的 beam 完成逻辑收尾。两版监测仅末步异常检查不同，不影响自由生成，不允许静默回退。padded 只作日志计数，calls 为 processor 实际调用次数。

"""+table(list(summary.values()),'method calls finite masked ratio dead empty padded'.split())
for k in ('B3','B4'):
    if k in summary:
        v=summary[k]
        bad=[pid for pid,r in lines(D/k/'predictions.jsonl').items() if not r['grammar_valid']]
        text+=f"\n\n{k} 调用 {v['calls']} 次，末步 {v['empty']} 个 beam 行没有可用候选。未通过语法验证的问题为 {bad or '无'}，其中空预测 {v['empty_text']} 条，均保留原始评分。\n"
if set('B1 B2 B3 B4'.split())<=summary.keys():
    a,b,c,d=[summary['B'+str(i)]['official'] for i in range(1,5)]
    effects=dict(ner=b-a,grammar=c-a,joint=d-a,interaction=d-c-b+a)
    (J/'effects.json').write_text(json.dumps(effects,indent=2))
    text+=f"""

## 官方声明准确率差异

普通解码下更换 NER 为 {(b-a)*100:+.3f} 个百分点，原 NER 上启用语法约束为 {(c-a)*100:+.3f}，联合变化为 {(d-a)*100:+.3f}。交互 B4−B3−B2+B1 为 {(d-c-b+a)*100:+.3f} 个百分点。语法接受只说明形式合法，无法保证系数或变量正确。
"""
groups=[]
for ref,k in sorted(set((r['ref'],r['method']) for r in paired)):
    rr=[r for r in paired if r['ref']==ref and r['method']==k]
    groups.append(dict(ref=ref,method=k,better=sum(r['error_delta']<0 for r in rr),worse=sum(r['error_delta']>0 for r in rr),**{z:sum(r[z] for r in rr) for z in ['changed','enhanced_changed','xml_changed','VARTP','CONST_DIRTP','OBJ_NAMETP','objective','matched','full']}))
if groups:
    text+='\n\n## 配对结果\n\n按题记录实体集合变化、增强文本变化、输出 XML 变化和 FP+FN 改善或恶化。TP 为与 Generation Gold 字符跨度及类别完全一致的数量净变化。目标、匹配约束与整题正确为净增量。逐题核查见 paired.csv。\n\n'+table(groups,list(groups[0]))
    save(D/'delta.csv',groups)
text+='\n\nPhase 12 单类 Oracle 分别修复 CONST_DIR、OBJ_NAME、VAR 时带来 +3.59、+3.33、+2.56 个百分点。这些使用了 Gold 干预，且只在 greedy 下测量，不能相加，也不能当作联合生成的实测收益。\n'
text+='\n## 逐题例子\n\n'
for ref,k in sorted(set((r['ref'],r['method']) for r in paired)):
    rr=[r for r in paired if r['ref']==ref and r['method']==k]
    for flag,word in ((1,'损失'),(-1,'改善')):
        rr2=[r for r in rr if r['error_delta']*flag>0]
        if not rr2:continue
        r=max(rr2,key=lambda x:abs(x['error_delta']))
        text+=f"- {ref} → {k} {word}，题号 {r['pid']}，FP+FN 变化 {r['error_delta']:+d}，正确约束变化 {r['matched']:+d}，目标正确变化 {r['objective']:+d}，VAR、CONST_DIR、OBJ_NAME 的正确跨度变化分别为 {r['VARTP']:+d}、{r['CONST_DIRTP']:+d}、{r['OBJ_NAMETP']:+d}。\n"
for folder in [R/'docs',R/'phase10/NL4Opt/docs']:(folder/'PHASE13_JOINT_ABLATION.md').write_text(text)
