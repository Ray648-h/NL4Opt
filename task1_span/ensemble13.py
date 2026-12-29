"""Constrained forward-backward marginals, word fusion and BIO-only decoding."""
from neighbors import *
import itertools
def marginals(e,p):
    start,t,end=p
    f=[start+e[0]]
    for v in e[1:]:
        f.append(torch.logsumexp(f[-1][:,None]+t,0)+v)
    b=[end]
    for v in e[1:].flip(0):
        b.append(torch.logsumexp(t+(b[-1]+v)[None,:],1))
    prob=(torch.stack(f)+torch.stack(b[::-1])).softmax(-1)
    assert torch.isfinite(prob).all() and torch.allclose(prob.sum(-1),torch.ones(len(e)),atol=1e-5)
    return prob
def test_fb():
    torch.manual_seed(42)
    p=torch.randn(3),torch.randn(3,3),torch.randn(3)
    e=torch.randn(4,3)
    ys=torch.tensor(list(itertools.product(range(3),repeat=4)))
    s=p[0][ys[:,0]]+p[-1][ys[:,-1]]+p[1][ys[:,:-1],ys[:,1:]].sum(1)+e[torch.arange(4),ys].sum(1)
    ref=torch.einsum('i,ijk->jk',s.softmax(0),torch.nn.functional.one_hot(ys,3).float())
    assert torch.allclose(ref,marginals(e,p),atol=1e-6)
def run():
    test_fb()
    torch.set_num_threads(1)
    directory=D/'deberta'
    model=params(torch.load(directory/'crf.pt',weights_only=True))
    orig=load('crf')
    legal=tuple(torch.where(torch.isfinite(v),0.,v) for v in orig)
    target={tuple(x['ids']):spans(project(x,x['gold'])) for x in load('dev')}
    weights=[.25,.5,.75]
    for split,prefix in [('gen','D'),('industrial','I')]:
        start=time.perf_counter()
        rows=load(split)
        raw=read(directory/(split+'.jsonl'))
        assert len(rows)==len(raw)
        trials=defaultdict(list);stats=defaultdict(Counter);mapping=[]
        for x,r in zip(rows,raw):
            assert x['pid']==r['pid'] and x['words']==r['words']
            words=[v for v in x['tokens'] if v['text'].strip()]
            assert len(words)==len(x['words'])==sum(x['first'])==len(r['tags'])
            for i,(w,v) in enumerate(zip(x['words'],words)):
                assert w==v['text']==x['document'][v['start']:v['end']]
                mapping.append(dict(problem_id=x['pid'],sentence_id=x['pid'],word_index=i,char_start=v['start'],char_end=v['end'],word=w))
            e=torch.tensor(r['probs']).clamp_min(1e-30).log()
            one=[tags.index(t) for t in r['tags']]
            assert paths(e,1,model)[0][0].tolist()==one
            xa=marginals(x['e'],orig)[torch.tensor(x['first'])]
            db=marginals(e,model)
            assert xa.shape==db.shape
            for w in ['orig','single']+weights:
                if w=='orig':
                    y=list(project(x,x['base']));prob=xa
                elif w=='single':y=one;prob=db
                else:
                    prob=w*xa+(1-w)*db
                    y=paths(prob.clamp_min(1e-30).log(),1,legal)[0][0].tolist()
                ent=export(x,y)
                if w=='single':assert ent==r['spans']
                trials[w].append(dict(pid=x['pid'],words=x['words'],tags=[tags[z] for z in y],probs=prob.tolist(),spans=ent))
                if prefix=='D':
                    a=spans(y);b=target[tuple(x['ids'])]
                    stats[w].update(tp=len(a&b),total=len(a)+len(b))
        if prefix=='D':
            scores={str(w):2*v['tp']/v['total'] for w,v in stats.items()}
            best=max(weights,key=lambda w:scores[str(w)])
            (directory/'weights.json').write_text(json.dumps(dict(word_F1=scores,selected=best),indent=2))
            print(scores,best)
        dump(directory/(split+'_alignment.jsonl'),mapping)
        for i,w in enumerate(['orig','single',.5,best]):
            if prefix=='I' and i==3:continue
            name=prefix+str(i)
            inputs=[dict(problem_id=x['pid'],document=x['document'],spans=v['spans']) for x,v in zip(rows,trials[w])]
            if i==0:
                assert inputs==read(old/(('N0' if prefix=='D' else 'I0')+'_uiuc.jsonl'))
            else:
                dump(directory/(name+'.jsonl'),trials[w])
                dump(D/'inputs'/(name+'.jsonl'),inputs)
        print(split,time.perf_counter()-start)
if __name__=='__main__':run()
