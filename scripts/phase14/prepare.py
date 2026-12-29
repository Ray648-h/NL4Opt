import sys,json,hashlib
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'phase10/NL4Opt/industrial'))
import input_verbalizer as V
D=R/'experiments/phase14'
D.mkdir(exist_ok=True)
split=json.loads((R/'experiments/phase11/splits/frozen.json').read_text())
review=R/'experiments/phase13_preflight/reviewed'
gold={}
for k in ('train','dev'):
    counts=Counter()
    for r in map(json.loads,(review/f'industrial_{k}_reviewed.jsonl').read_text().splitlines()):
        assert r['human_verified'] and r['annotation_status']=='HUMAN_RULE_CONFIRMED'
        assert r['split']==k and r['problem_id'].split('_',1)[1] in split[k]
        gold[r['problem_id']]=r
        counts.update(s['label'] for s in r['spans'])
        V.tokenize(r['document'],r['spans'])
    print(k,counts)
def convert(pid,text,k):
    a=V.verbalize(text)
    src=gold[pid]['spans'] if k!='test' else []
    t,y=V.tokenize(text,src)
    s=V.project(src,a) if src else []
    v,z=V.tokenize(a['document'],s)
    return dict(problem_id=pid,split=k,original=text,**a),dict(problem_id=pid,split=k,original=[text,t,y],adapter=[a['document'],v,z],projected=s)
for p,x in gold.items():convert(p,x['document'],x['split'])
assert len(gold)==14
if '--freeze' in sys.argv:
    digest=hashlib.sha256(Path(V.__file__).read_bytes()).hexdigest()
    lock=D/'adapter.sha256'
    if lock.exists():assert lock.read_text()==digest
    else:lock.write_text(digest)
    with (D/'adapter.jsonl').open('w') as f,(D/'data.jsonl').open('w') as g:
        for row in map(json.loads,(R/'experiments/phase12/I0_uiuc.jsonl').read_text().splitlines()):
            p=row['problem_id'];text=row['document']
            k,=[k for k in ['train','dev','test'] if p.split('_',1)[1] in split[k]]
            if k!='test':assert text==gold[p]['document']
            a,b=convert(p,text,k)
            print(json.dumps(a),file=f);print(json.dumps(b),file=g)
            print(p,len(b['adapter'][1]),len(b['projected']),a['document'][:68])
