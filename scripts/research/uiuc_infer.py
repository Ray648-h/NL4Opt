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
name='A3' if stage=='smoke' else stage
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
bs=16
params=dict(num_beams=1,max_length=cfg.max_position_embeddings-1,early_stopping=False,no_repeat_ngram_size=0,do_sample=False)
config=dict(training=vars(cfg),generation=params,defaults=model.bert.generation_config.to_dict(),bart=bart.to_dict(),
            batch_size=bs,device=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
            source='2da37532',stage=stage,load_seconds=load)
(d/'config.json').write_text(json.dumps(config,indent=2,default=str))
print(params,load)
torch.cuda.reset_peak_memory_stats()
begin=time.perf_counter()
with torch.inference_mode(),(d/'predictions.jsonl').open('x') as out:
    for i in range(0,len(rows),bs):
        batch=rows[i:i+bs]
        text=[LPMappingDataset.get_document(cfg,x) for x in batch]
        enc=tok(text,padding=True,truncation=False,return_tensors='pt')
        ids=enc.input_ids
        assert ids.min()>=0 and ids.max()<len(tok) and ids.size(1)<=cfg.max_length
        b=NS(input_ids=ids.cuda(),attention_masks=enc.attention_mask.cuda())
        torch.cuda.synchronize()
        t=time.perf_counter()
        seq=model.generate(b,num_beams=params['num_beams'],decoding_length=params['max_length'])
        torch.cuda.synchronize()
        dt=time.perf_counter()-t
        assert seq.size(0)==len(batch)
        for j,z in enumerate(seq.tolist()):
            xml=tok.decode(z,skip_special_tokens=True)
            row=dict(**batch[j],enhanced=text[j],input_ids=ids[j].tolist(),mask=enc.attention_mask[j].tolist(),
                     input_length=int(enc.attention_mask[j].sum()),generated_ids=z,raw_decode=tok.decode(z),raw_xml=xml,
                     batch_start=i,batch_seconds=dt,generated_declarations=xml.count('<DECLARATION>'))
            print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
        print(stage,i+len(batch),'/',len(rows),dt,flush=True)
(d/'timing.json').write_text(json.dumps(dict(seconds=time.perf_counter()-begin,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20),indent=2))
