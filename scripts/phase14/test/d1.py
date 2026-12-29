from rerank import *
from ensemble13 import marginals
import train13 as t
torch.set_num_threads(1)
p=t.home/'phase13'
ck=p/'deberta/best_by_dev_loss.pt'
assert hashlib.sha256(ck.read_bytes()).hexdigest()=='51640cc1e6f5f098dbf9a8f39e3aa2c958cfd393ff3a7fb863bfe6e47d05fbf6'
t.tok=t.AutoTokenizer.from_pretrained(str(p/'model'),use_fast=False,local_files_only=True)
t.net=t.Ner(str(p/'model'))
t.net.load_state_dict(torch.load(ck,mmap=True,weights_only=True,map_location='cpu'),strict=True)
t.net.cuda().eval()
X=load('gen')
_,_,out=t.predict([t.encode(x['words'],[12]*len(x['words'])) for x in X])
crf=params(t.net.crf.state_dict())
crf=tuple(a.cpu() for a in crf)
ev,_,_=votes()
legal=tuple(torch.where(a.isfinite(),0.,a) for a in load('crf'))
pred=[]
for x,(seq,prob) in zip(X,out):
 e=marginals(prob.clamp_min(1e-30).log(),crf).clamp_min(1e-12).log()
 y,s=paths(e,50,legal)
 cand={}
 for w,v in zip(y.tolist(),s.tolist()):cand.setdefault(frozenset(spans(w)),(v,w,w,False))
 a=select(x,cand,ev[x['pid']],'context')
 pred.append(dict(problem_id=x['pid'],document=x['document'],spans=export(x,cand[a][2])))
assert len(pred)==289
dump(D/'inputs/F1.jsonl',pred)
