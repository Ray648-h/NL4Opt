from pathlib import Path
import json,sys,hashlib
root=Path(__file__).resolve().parents[2]
exp=root/'experiments/phase11'
out=exp/'uiuc11/inputs'
out.mkdir(parents=True,exist_ok=True)
def read(p):return [json.loads(s) for s in p.read_text().splitlines()]
def save(name,rows,n):
    assert len(rows)==len({x['problem_id'] for x in rows})==n
    for row in rows:
        assert set(row)=={'problem_id','document','spans'}
        for s in row['spans']:
            assert 0<=s['start']<s['end']<=len(row['document'])
            if name!='A3':assert row['document'][s['start']:s['end']]==s['text']
    (out/(name+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
gold=[dict(problem_id=k,document=x['document'],spans=x['spans']) for r in read(root/'third_party/nl4opt-competition/generation_data/dev.jsonl') for k,x in r.items()]
def pred(path):
    for x in read(path):
        expected='e87cf043f2b75e2624e461c410bde3315b901f411ddd84a242c0c0b4beb2c36c' if path.name=='dev.jsonl' else '6776abe51bc6dd75e7ac46e6dcf537cfdbd280d8f0bbf32ad81aead80f3e4939'
        assert x['model']['checkpoint_sha256']==expected
        yield dict(problem_id=x['problem_id'],document=x['document'],spans=x['entities'])
a4=list(pred(root/'experiments/phase10/cloud/ner_cloud/dev.jsonl'))
assert [(x['problem_id'],x['document']) for x in gold]==[(x['problem_id'],x['document']) for x in a4]
save('A3',gold,99)
save('A4',a4,99)
save('industrial',list(pred(exp/'runs/NER/1797500004/predictions.jsonl')),24)
