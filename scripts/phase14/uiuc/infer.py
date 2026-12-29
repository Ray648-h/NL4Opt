"""GPU inference. Only opens sanitized input files. No gold scoring imports."""
import json,time,sys,os,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import torch,transformers
from uiuc_token import get_tokenizer
from data import LPMappingDataset
from model import TextMappingModel,CopyConditionalGeneration
from transformers import BartConfig
from collections import Counter

stage=sys.argv[1]
d=Path(sys.argv[2])
name=sys.argv[3]
rows=list(map(json.loads,Path('inputs',name+'.jsonl').read_text().splitlines()))
if stage=='smoke':rows=rows[:1]
assert len(rows)=={'A3':99,'A4':99,'industrial':24,'smoke':1}[stage]
assert all(set(x)=={'problem_id','spans','document'} for x in rows)
tok,a=get_tokenizer()
assert a['ordered']==json.loads(Path('tokenizer_alignment.json').read_text())['fast']['ordered']
start=time.perf_counter()
ck=torch.load('best-checkpoint.mdl',weights_only=True,map_location='cpu',mmap=True)
cfg=NS(**ck['config'])
assert cfg.enrich_ner and cfg.use_copy and not cfg.per_declaration
assert len(tok)==ck['model']['bert.model.shared.weight'].shape[0]==50294
torch.manual_seed(cfg.seed)
torch.cuda.set_device(0)
torch.backends.cudnn.enabled=False
base=json.loads(Path('bart-config.json').read_text())
assert base['vocab_size']==a['initial'] and base['forced_bos_token_id']==tok.bos_token_id
bart=BartConfig.from_dict(base,vocab_size=len(tok),attn_implementation='eager')
bart.name_or_path=cfg.bert_model_name
model=TextMappingModel(cfg)
model.bert=CopyConditionalGeneration(bart)
# Transformers 5 drops generation-only fields when constructing BartConfig.
model.bert.generation_config.forced_bos_token_id=base['forced_bos_token_id']
assert model.bert.generation_config.forced_bos_token_id==0
model.bert._k=cfg.k
print(model.load_state_dict(ck['model'],strict=True))
del ck
model.cuda().eval()
torch.cuda.synchronize()
load=time.perf_counter()-start
sys.path.insert(0,str(Path.cwd()))
from improvements.constrained_decode import build_constrained_processor,is_grammar_valid
from improvements.grammar_state import GrammarStateMachine
from functools import lru_cache
proc=build_constrained_processor(tok,model)
proc.grammar.allowed_ids=lru_cache(None)(proc.grammar.allowed_ids)
audit=Counter(calls=0,dead=0,padded=0,masked=0,finite=0,empty=0)
constrained=stage=='industrial'
class Measure:
    def __call__(self,input_ids,scores):
        audit['calls']+=1
        active=input_ids[:,-1]!=tok.pad_token_id
        audit['padded']+=int((~active).sum())
        before=torch.isfinite(scores)
        out=proc(input_ids,scores)
        after=torch.isfinite(out)
        audit['finite']+=int(before[active].sum())
        audit['masked']+=int((before & ~after)[active].sum())
        empty=int((active & ~after.any(1)).sum())
        audit['empty']+=empty
        if empty:print('empty at forced EOS',input_ids.size(1),audit)
        if (empty and input_ids.size(1)!=params['max_length']-1) or audit['dead']:raise RuntimeError(str(audit))
        return out
original=proc._state_for
def check(ids):
    state=original(ids)
    if state is proc.DEAD and ids[-1]!=tok.pad_token_id:audit['dead']+=1
    return state
proc._state_for=check
meter=Measure()
bs=8 if constrained else 16
params=dict(num_beams=4 if bs==8 else 1,constrained=constrained,length_penalty=model.bert.generation_config.length_penalty,max_length=cfg.max_position_embeddings-1,early_stopping=False,no_repeat_ngram_size=0,do_sample=False)
config=dict(training=vars(cfg),generation=params,defaults=model.bert.generation_config.to_dict(),bart=bart.to_dict(),
            batch_size=bs,device=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
            source='42696949',stage=stage,load_seconds=load)
(d/'config.json').write_text(json.dumps(config,indent=2,default=str))
print(params,load)
torch.cuda.reset_peak_memory_stats()
begin=time.perf_counter()
with torch.inference_mode(),(d/'predictions.jsonl').open('x') as out:
    for i in range(0,len(rows),bs):
        batch=[]
        for r in rows[i:i+bs]:
            doc=LPMappingDataset.get_document(cfg,r)
            ids=tok(doc,truncation=False).input_ids
            if len(ids)>cfg.max_length:
                print(json.dumps(dict(**r,enhanced=doc,input_ids=ids,input_length=len(ids),raw_xml='',generated_ids=[],generated_declarations=0,error='overlength',grammar_valid=False)),file=out)
                audit['overlength']+=1
            else:batch.append(r)
        if not batch:continue
        text=[LPMappingDataset.get_document(cfg,x) for x in batch]
        enc=tok(text,padding=True,truncation=False,return_tensors='pt')
        ids=enc.input_ids
        assert ids.min()>=0 and ids.max()<len(tok) and ids.size(1)<=cfg.max_length
        b=NS(input_ids=ids.cuda(),attention_masks=enc.attention_mask.cuda())
        torch.cuda.synchronize()
        t=time.perf_counter()
        seq=model.generate(b,num_beams=params['num_beams'],decoding_length=params['max_length'],logits_processor=[meter] if constrained else None)
        torch.cuda.synchronize()
        dt=time.perf_counter()-t
        assert seq.size(0)==len(batch)
        for j,z in enumerate(seq.tolist()):
            xml=tok.decode(z,skip_special_tokens=True)
            valid=is_grammar_valid(proc.grammar,[v for v in z if v!=tok.pad_token_id],proc.decoder_start)
            audit['valid']+=int(valid)
            row=dict(grammar_valid=valid,**batch[j],enhanced=text[j],input_ids=ids[j].tolist(),mask=enc.attention_mask[j].tolist(),
                     input_length=int(enc.attention_mask[j].sum()),generated_ids=z,raw_decode=tok.decode(z),raw_xml=xml,
                     batch_start=i,batch_seconds=dt,generated_declarations=xml.count('<DECLARATION>'))
            print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
        print(stage,i+len(batch),'/',len(rows),dt,flush=True)
(d/'timing.json').write_text(json.dumps(dict(seconds=time.perf_counter()-begin,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20),indent=2))

if constrained and audit['overlength']!=len(rows):assert audit['calls'] and audit['masked']
audit['ratio']=audit['masked']/max(1,audit['finite'])
(d/'grammar.json').write_text(json.dumps(audit,indent=2))
