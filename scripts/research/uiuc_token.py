"""Run in uiuc11 with uiuc-nlp/ from commit 2da37532."""
import sys, json, hashlib, pathlib
import transformers
from pathlib import Path
sys.path.insert(0,str(Path("uiuc-nlp").resolve()))
from constants import SPECIAL_TOKENS as tags

def get_tokenizer(slow=False):
    cls=transformers.BartTokenizer if slow else transformers.BartTokenizerFast
    folder=Path("uiuc-nlp/tokenizer")
    tok=cls.from_pretrained(str(folder.resolve()),local_files_only=True,use_fast=not slow)
    assert [tok.bos_token_id,tok.pad_token_id,tok.eos_token_id,tok.unk_token_id,tok.mask_token_id]==[0,1,2,3,50264]
    raw=json.loads((folder/'vocab.json').read_text())
    assert tok.get_vocab()==raw and len(raw)==50265
    existing={x:raw[x] for x in tags if x in raw}
    assert existing=={'ONE':16646} and len(tags)==len(set(tags))==30
    added=tok.add_tokens(tags)
    ids=tok.convert_tokens_to_ids(tags)
    assert ids==list(range(50265,50294))+[16646] and len(tok)==50294
    assert all(tok.encode(x,add_special_tokens=False)==[i] and tok.decode([i],skip_special_tokens=True)==x for x,i in zip(tags,ids))
    a=dict(version=transformers.__version__,backend=type(tok).__name__,fast=tok.is_fast,roles=tok.special_tokens_map,
        returned=added,initial=len(raw),final=len(tok),existing=existing,duplicates=[],
        ordered=[dict(token=x,before=raw.get(x),after=i) for x,i in zip(tags,ids)],
        probes={x:tok.encode(x) for x in ['ONE',' ONE','MONEY','<VAR> one </VAR>', '<DECLARATION>[times]ONE</DECLARATION>']},
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()})
    return tok,a
if __name__=='__main__':
    _,a=get_tokenizer('slow' in sys.argv)
    print(a['backend'],a['fast'],a['returned'],a['final'])
    Path(sys.argv[1]).write_text(json.dumps(a,indent=2))
