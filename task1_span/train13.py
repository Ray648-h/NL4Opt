"""Phase 13 word CRF. Run from ~/phase13 with the original NL4Opt environment."""
import json,time,random,math,os,csv,hashlib
from pathlib import Path
from functools import lru_cache
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer,AutoModel,get_linear_schedule_with_warmup
from model.crf_compat import ConditionalRandomField,allowed_transitions
from utils.reader_utils import get_ner_reader,extract_spans
from utils.metric import SpanF1
from core import decode
from e2e.bio import bio_tags_to_spans
from phase10_predict_entities import _restore_whitespace_tags
home=Path.home()
cache=home/'phase12/results'
repo=home/'nl4opt/NL4Opt'
D=Path('deberta')
D.mkdir(exist_ok=True)
cfg=dict(seed=42,backbone=os.getenv('BACKBONE','microsoft/deberta-v3-large'),lower=os.getenv('LOWER','0')=='1',batch=16,epochs=15,patience=3,encoder_lr=1e-5,head_lr=5e-5,weight_decay=.01,warmup=.1,clip=1.,selection='min_dev_loss',precision='bf16/CRF fp32')
tags=list(json.loads((cache/'memory_bank/label_mapping.json').read_text()))
def save(obj,name):
    p=D/name
    torch.save(obj,p.with_suffix('.tmp'))
    p.with_suffix('.tmp').replace(p)
def read(kind):
    return torch.load(cache/(kind+'.pt'),map_location='cpu',weights_only=True,mmap=True)['rows']
def make_crf():
    return ConditionalRandomField(13,constraints=allowed_transitions('BIO',dict(enumerate(tags))))
class Ner(nn.Module):
    def __init__(self,path):
        super().__init__()
        self.enc=AutoModel.from_pretrained(path,local_files_only=True)
        self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(self.enc.config.hidden_size,13))
        self.crf=make_crf()
    def forward(self,b):
        def pad(k,val=0):return pad_sequence([x[k] for x in b],batch_first=True,padding_value=val).cuda()
        ids=pad('ids',tok.pad_token_id)
        pos=pad('first')
        mask=pos>0
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.enc(input_ids=ids,attention_mask=ids.ne(tok.pad_token_id)).last_hidden_state
            e=self.head(h[torch.arange(len(b),device='cuda')[:,None],pos]).float()
        return -self.crf(e,pad('gold',12),mask)/len(b),e,mask
@lru_cache(None)
def pieces(word):
    return tok.encode(word.lower() if cfg['lower'] else word,add_special_tokens=False)
def encode(words,y):
    ids=[];first=[]
    for w in words:
        v=pieces(w)
        assert v and tok.pad_token_id not in v,w
        first.append(len(ids)+1)
        ids.extend(v)
    seq=tok.build_inputs_with_special_tokens(ids)
    assert seq[1:-1]==ids and seq[0]==tok.cls_token_id and seq[-1]==tok.sep_token_id and len(seq)<=512
    return dict(ids=torch.tensor(seq),first=torch.tensor(first),gold=torch.tensor(y))
def dataset(split):
    return [encode(f[0],[tags.index(y) for y in f[-1]]) for f,_ in get_ner_reader(str(repo/'task1/data'/split/(split+'.txt')))]
def batches(data):
    for i in range(0,len(data),cfg['batch']):yield data[i:i+cfg['batch']]
def entities(x,seq):
    return bio_tags_to_spans(x['document'],x['tokens'],_restore_whitespace_tags(x['tokens'],seq))[0]
@torch.inference_mode()
def predict(data):
    net.eval()
    total=0;out=[];metric=SpanF1()
    for b in batches(data):
        loss,e,mask=net(b)
        total+=loss.item()*len(b)
        paths=decode(net.crf,e,mask).cpu()
        for r,x,p in zip(b,paths,e.softmax(-1).cpu()):
            n=len(r['first'])
            seq=[tags[i] for i in x[:n]]
            metric([extract_spans(seq)],[extract_spans([tags[i] for i in r['gold']])])
            out.append((seq,p[:n]))
    return total/len(data),metric.get_metric(),out
def step(b):
    net.train()
    opt.zero_grad(set_to_none=True)
    loss,_,_=net(b)
    norm=None
    loss.backward()
    norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    assert torch.isfinite(loss) and norm>0
    opt.step()
    return loss.detach()
def setup():
    global net,opt
    torch.manual_seed(42);random.seed(42)
    net=Ner(path).cuda()
    opt=torch.optim.AdamW([dict(params=net.enc.parameters(),lr=cfg['encoder_lr']),dict(params=net.head.parameters(),lr=cfg['head_lr']),dict(params=net.crf.parameters(),lr=cfg['head_lr'])],weight_decay=.01,fused=True)
def export():
    net.load_state_dict(torch.load(D/'best_by_dev_loss.pt',map_location='cpu',weights_only=True,mmap=True),strict=True)
    for split in ['gen','industrial']:
        rows=read(split)
        data=[encode(x['words'],[12]*len(x['words'])) for x in rows]
        start=time.monotonic()
        _,_,out=predict(data)
        print('predict',split,time.monotonic()-start)
        with (D/(split+'.jsonl')).open('w') as f:
            for x,(seq,p) in zip(rows,out):
                assert len(seq)==len(x['words']) and torch.isfinite(p).all()
                print(json.dumps(dict(pid=x['pid'],words=x['words'],tags=seq,probs=p.tolist(),spans=entities(x,seq))),file=f)
if __name__=='__main__':
    torch.set_num_threads(2)
    assert Path('verified').read_text()==json.load(open('source.json'))['sha']
    path='model' if cfg['backbone']=='microsoft/deberta-v3-large' else cfg['backbone']
    tok=AutoTokenizer.from_pretrained(path,use_fast=False,local_files_only=True)
    cfg['special']={k:getattr(tok,k+'_token_id') for k in ['pad','cls','sep','bos','eos','unk']}
    cfg['revision']=Path('verified').read_text()
    config=D/'config.yaml'
    if config.exists():assert json.loads(config.read_text())==cfg
    config.write_text(json.dumps(cfg,indent=2))
    print(cfg)
    train,dev=dataset('train'),dataset('dev')
    assert (len(train),len(dev))==(713,99)
    lengths={s:dict(max_words=max(len(r['first']) for r in a),max_pieces=max(len(r['ids']) for r in a),exceed50=sum(len(r['ids'])>50 for r in a),lost=0) for s,a in [('train',train),('dev',dev)]}
    print(lengths)
    (D/'lengths.json').write_text(json.dumps(lengths))
    if not (D/'last.pt').exists():
        setup()
        print('smoke',step(train[:2]).item())
        save(net.state_dict(),'smoke.pt')
        print(net.load_state_dict(torch.load(D/'smoke.pt',weights_only=True,map_location='cpu',mmap=True),strict=True))
        x=read('gen')[0]
        loss,met,out=predict([encode(x['words'],[12]*len(x['words']))])
        print('smoke spans',len(entities(x,out[0][0])),predict(dev[:2])[:2])
        del net,opt
        torch.cuda.empty_cache()
    setup()
    total=math.ceil(len(train)/cfg['batch'])*cfg['epochs']
    sched=get_linear_schedule_with_warmup(opt,round(total*.1),total)
    history=[];best=math.inf;maxf=-1;wait=0
    if (D/'last.pt').exists():
        z=torch.load(D/'last.pt',map_location='cpu',mmap=True,weights_only=True)
        net.load_state_dict(z['state'],strict=True);opt.load_state_dict(z['opt']);sched.load_state_dict(z['scheduler'])
        random.setstate(z['random']);torch.set_rng_state(z['cpu']);torch.cuda.set_rng_state(z['cuda'])
        history,best,maxf,wait=z['progress']
    for epoch in range(len(history)+1,16):
        if wait>=3:break
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        data=list(train);random.shuffle(data)
        losses=[]
        for i,b in enumerate(batches(data)):
            losses.append(step(b));sched.step()
            if i%15==0:print(epoch,i,losses[-1].item(),time.monotonic()-start)
        loss,metrics,_=predict(dev)
        f=metrics['micro@F1']
        if loss<best:
            best=loss;wait=0
            save(net.state_dict(),'best_by_dev_loss.pt')
        else:wait+=1
        if f>maxf:
            maxf=f;save(net.state_dict(),'best_by_dev_f1.pt')
        row=dict(epoch=epoch,train_loss=torch.stack(losses).mean().item(),dev_loss=loss,f1=f,peak_MiB=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-start,**metrics)
        history.append(row);print(row)
        with (D/'training_log.csv').open('w') as log:
            w=csv.DictWriter(log,fieldnames=list(row));w.writeheader();w.writerows(history)
        save(dict(state=net.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict(),random=random.getstate(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),progress=(history,best,maxf,wait)),'last.pt')
    export()
    print('complete')
