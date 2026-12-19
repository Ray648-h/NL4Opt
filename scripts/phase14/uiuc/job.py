import os,sys,time,subprocess,json,hashlib,shutil
from pathlib import Path as P
U=P.home()/'phase11/uiuc11'
for n in ['uiuc-nlp','official','best-checkpoint.mdl','tokenizer_alignment.json','bart-config.json','dev.jsonl']:
    if not P(n).exists():P(n).symlink_to(U/n)
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
        return h.hexdigest()
def hashes(paths):return {str(p):sha(p) for p in sorted(paths) if p.is_file()}
model=sha(P('best-checkpoint.mdl'))
assert model=='37ee9411f52eb1747742f47348de372baa24cb08d4e13c0c3311f75d7f0c4b3c'
tokenizer=hashes(P('uiuc-nlp/tokenizer').glob('*'))
code=hashes([P('infer.py'),U/'uiuc_eval.py',U/'uiuc_token.py',P('bart-config.json'),*P('uiuc-nlp').glob('*.py'),*P('official').glob('*.py'),*P('improvements').glob('*.py')])
def src(k):return P('inputs/'+k+'.jsonl')
def run(k):
    name=k
    ind=k in ['original','adapter','mixed']
    assert ind or k in ['seed123','seed2026']
    root=P.home()/'phase14'
    if ind:
        shutil.copyfile(root/src(k),src(k))
    else:
        import torch
        assert (root/k/'done').is_file()
        data=torch.load(P.home()/'phase12/results/gen.pt',weights_only=True,map_location='cpu',mmap=True)['rows']
        preds=list(map(json.loads,(root/k/'gen.jsonl').read_text().splitlines()))
        assert len(preds)==len(data)==99
        with src(k).open('w') as out:
            for x,p in zip(data,preds):
                assert x['pid']==p['pid'] and x['words']==p['words']
                doc=x['document']
                assert all(doc[t['start']:t['end']]==t['text'] for t in p['spans'])
                print(json.dumps(dict(problem_id=x['pid'],document=doc,spans=p['spans'])),file=out)
    stage='industrial' if ind else 'A4'
    key=dict(name=name,input=sha(src(name)),model=model,tokenizer=tokenizer,code=code,job=k)
    d=P('results')/k
    done=d/'done.json'
    if done.exists() and json.loads(done.read_text())==key:return
    if d.exists():d.rename(P('old-'+k+str(time.time_ns())))
    d.mkdir(parents=True)
    print(time.ctime(),k,name)
    with (d/'run.log').open('w') as log:
        for args in [['infer.py',stage,str(d),name]]+[[str(U/'uiuc_eval.py'),stage,str(d),mode] for mode in (['uiuc'] if ind else ['official','uiuc'])]:
            print(args,file=log,flush=True)
            subprocess.run([sys.executable,'-u',*args],check=True,stdout=log,stderr=subprocess.STDOUT)
    done.write_text(json.dumps(key,indent=2))
    print((d/'metrics.json').read_text(),(d/'grammar.json').read_text())
for k in sys.argv[1:]:run(k)
assert sha(P('best-checkpoint.mdl'))==model
