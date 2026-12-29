"""Read-only audit, launched in the existing GPU environment without a model forward pass."""
from train13 import *
tokenizer=AutoTokenizer.from_pretrained('model',local_files_only=True,use_fast=False)
samples={}
for split in ['train','dev','gen','industrial']:
    rows=read(split)
    report=dict(words=0,changed_case=0,unknown_pieces=0,over_50_x=0,over_50_d=0,
                max_subwords_d=0,max_subwords_x=0,lost_at_50_x=0,lost_at_50_d=0,actual_lost=0)
    for x in rows:
        words=x['words']
        first=[i for i,b in enumerate(x['first']) if b]
        assert len(words)==len(first)
        seq=[];d=[];ids=[]
        for i,w in enumerate(words):
            d.append(len(seq)+1)
            a=tokenizer.encode(w,add_special_tokens=False)
            b=tokenizer.encode(w.lower(),add_special_tokens=False)
            report['changed_case']+=int(a!=b)
            report['unknown_pieces']+=a.count(tokenizer.unk_token_id)
            assert a
            seq.extend(a);ids.extend([i]*len(a))
        enc=tokenizer.build_inputs_with_special_tokens(seq)
        assert len(enc)<=512 and ids[-1]==len(words)-1 and set(ids)==set(range(len(words)))
        report['words']+=len(words)
        for model,index,n in [('x',first,len(x['ids'])),('d',d,len(enc))]:
            report['max_subwords_'+model]=max(report['max_subwords_'+model],n)
            report['over_50_'+model]+=int(n>50)
            if split in ('train','dev'):
                labels=[tags[x['gold'][i]] for i in first]
                report['lost_at_50_'+model]+=sum(index[j]>50 for (i,j),t in extract_spans(labels).items() if t!='O')
        if split in ('gen','industrial'):
            offset=[t for t in x['tokens'] if t['text'].strip()]
            assert len(offset)==len(words)
            assert all(w==x['document'][v['start']:v['end']] for w,v in zip(words,offset))
    samples[split]=report
print(json.dumps(samples,indent=2))
Path('deberta/alignment.json').write_text(json.dumps(samples,indent=2))
