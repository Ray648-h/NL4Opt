"""Post-generation only. UIUC canonicalization and Phase 10 scoring kept separate."""
import sys,json,copy,xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
stage,folder,mode=sys.argv[1:]
d=Path(folder)
ui=mode=='uiuc'
if ui:
    from uiuc_token import get_tokenizer
    from data import LPMappingDataset
    from utils import generate_decoder_inputs_outputs
else:
    sys.path.insert(0,str(Path('official').resolve()))
import parsers,scoring
rows=list(map(json.loads,(d/'predictions.jsonl').read_text().splitlines()))
assert len(rows)==len({r['problem_id'] for r in rows})=={'smoke':1,'A3':99,'A4':99,'industrial':24}[stage]
parser=parsers.ModelOutputXMLParser(print_errors=False)
if stage!='industrial':
    gold={k:x for s in Path('dev.jsonl').read_text().splitlines() for k,x in json.loads(s).items()}
    if ui:
        tok,_=get_tokenizer()
        ds=NS(tokenizer=tok)
        dummy=NS(bert=NS(config=NS(name_or_path='facebook/bart-large',decoder_start_token_id=2)))
cases={}
forms=[]
for r in rows:
    p=r['problem_id']
    text=r['raw_xml']
    try:
        tree=ET.fromstring('<s>'+text+'</s>')
        syntax=bool(len(tree)) and all(e.tag=='DECLARATION' for e in tree)
    except ET.ParseError: syntax=False
    ref=None
    if stage!='industrial':
        x=gold[p]
        assert r['document']==x['document']
        mapping=copy.deepcopy(x['order_mapping'])
    else:mapping=None
    obj=parser.parse(text,mapping)
    ok=bool(obj.objective.terms)
    c=dict(parsed=ok,syntax=syntax,empty=not text.strip(),declarations=r['generated_declarations'],
           parsed_constraints=len(obj.constraints),direction=obj.objective.direction,variables=list(obj.objective.terms),input_length=r['input_length'])
    cases[p]=c
    if stage=='industrial':continue
    if ui:
        chunks=LPMappingDataset.create_decoder_input_chunks(ds,x)
        lab=generate_decoder_inputs_outputs(NS(decoder_input_chunks=[chunks]),tok,dummy,False,512,replace_pad_tokens=False)
        target=tok.decode(lab['decoder_labels'][0].tolist(),skip_special_tokens=True)
        ref=parsers.convert_to_canonical(parser.parse(target,copy.deepcopy(x['order_mapping'])),True)
        pred=parsers.convert_to_canonical(obj,False)
    else:
        ref=parsers.convert_to_canonical(parsers.JSONFormulationParser(print_errors=False).parse({p:x}))
        pred=parsers.convert_to_canonical(obj)
    pair=pred.objective,pred.constraints,ref.objective,ref.constraints
    forms.append(pair)
    fp,fn,n=scoring.per_example_scores(*pair)
    hits=sum(any(np.array_equal(a,b) for b in pred.constraints) for a in ref.constraints)
    c.update(fp=int(fp),fn=int(fn),matched=hits,reference_constraints=int(n-1),
             objective=int(np.array_equal(pred.objective,ref.objective)),full=int(fp+fn==0))
def total(k):return sum(x[k] for x in cases.values())
metrics=dict(stage=stage,parser=mode,problems=len(rows),parse_rate=total('parsed')/len(rows),syntax_rate=total('syntax')/len(rows),
             empty=total('empty'),generated_declarations=total('declarations'),max_input=max(c['input_length'] for c in cases.values()),
             **json.loads((d/'timing.json').read_text()))
if forms:
    metrics.update(accuracy=float(scoring.overall_score(*zip(*forms))),objectives=total('objective'),constraints=total('matched'),
                   total_constraints=total('reference_constraints'),full=total('full'),missing_by_count=total('fn'))
    if len(rows)==99:assert total('reference_constraints')==291
print(metrics)
(d/(mode+'_cases.json')).write_text(json.dumps(cases,indent=2))
(d/('metrics.json' if not ui or not forms else 'uiuc_metrics.json')).write_text(json.dumps(metrics,indent=2))
if stage=='smoke':assert total('parsed') and total('declarations') and not total('empty')
