"""Compare sealed A3/A4 runs, with optional industrial evaluation."""
from run import X,latest,read,write,table,json
from collections import Counter
from xml.etree import ElementTree as ET
d=X/'uiuc11'
def load(stage):
    folder=latest(stage).parent
    rows={x['problem_id']:x for x in map(json.loads,(folder/'predictions.jsonl').read_text().splitlines())}
    return rows,read(folder/('uiuc_cases.json' if stage=='UIUCzero' else 'official_cases.json'))
a,ca=load('A3')
b,cb=load('A4')
assert a.keys()==b.keys()
def spans(r,tag):
    return {(s['start'],s['end']) for s in r['spans'] if s['label']==tag}
stats=[]
for k in a:
    ga,gb=ca[k],cb[k]
    details={}
    for tag in ['VAR','CONST_DIR','OBJ_DIR','PARAM','LIMIT','OBJ_NAME']:
        sa,sb=spans(a[k],tag),spans(b[k],tag)
        details['miss_'+tag]=len(sa-sb)
        details['extra_'+tag]=len(sb-sa)
    delta=ga['fp']+ga['fn']-gb['fp']-gb['fn']
    stats.append(dict(problem=k,score_delta_in_hits=delta,A3_matched=ga['matched'],A4_matched=gb['matched'],
      A3_count_deficit=ga['fn'],A4_count_deficit=gb['fn'],A3_generated=ga['declarations'],A4_generated=gb['declarations'],
      A3_obj=ga['objective'],A4_obj=gb['objective'],**details))
table(d/'entity_propagation.csv',stats)
out={}
for k,f in [('all',lambda x:True),('worse',lambda x:x['score_delta_in_hits']<0),('better',lambda x:x['score_delta_in_hits']>0),('same',lambda x:x['score_delta_in_hits']==0),('lost_direction',lambda x:x['miss_CONST_DIR']>0),('no_lost_direction',lambda x:x['miss_CONST_DIR']==0)]:
    g=[r for r in stats if f(r)]
    out[k]=dict(n=len(g),totals={t:sum(r[t] for r in g) for t in stats[0] if t!='problem'},affected={t:sum(bool(r[t]) for r in g) for t in stats[0] if t.startswith('miss_')})
write(d/'entity_propagation.json',out)
print(out['worse'],out['better']['n'])
if not latest('UIUCzero'):quit()
pred,cases=load('UIUCzero')
splits=read(X/'splits/frozen.json')
records=[]
for pid,row in pred.items():
    variant,p=pid.split('_',1)
    split=next(s for s in ('train','dev','test') if p in splits[s])
    ir=read(X/'labels'/variant/(p+'.json'))
    case=cases[pid]
    domain=Counter(v[0] for v in ir['variables'].values())
    names=set(case['variables'])
    expected=set(ir['variables'])
    ops=Counter(x[0] for x in ir['rows'].values())
    direction=case['direction'].lower()==ir['sense'].lower()
    raw=row['raw_xml']
    labels=Counter(s['label'] for s in row['spans'])
    end=row['generated_ids'][1:].index(2)+2
    # Fail closed when exact, unaliased variable identity cannot be established.
    records.append(dict(problem=pid,split=split,n=len(expected),binary=domain['BINARY'],integer=domain['INTEGER'],
        continuous=domain['CONTINUOUS'],domain_unexpressible=bool(domain['BINARY']+domain['INTEGER']),
        equality_without_native_tag=ops['='],input_len=row['input_length'],input_overflow=row['input_length']>512,
        output_limit=end>=511,output_tokens=end,ner_vars=labels['VAR'],ner_obj_dir=labels['OBJ_DIR'],
        ner_const_dir=labels['CONST_DIR'],generated_obj_tag='<OBJ_DIR>' in raw,
        diagnosis='missing objective tag' if '<OBJ_DIR>' not in raw else 'invalid XML' if not case['syntax'] else 'check semantics',
        syntax=case['syntax'],parsed=case['parsed'],empty=case['empty'],direction_match=direction,
        var_names_exact=names==expected,variable_overlap=len(names&expected),predicted_vars='|'.join(sorted(names)),
        declarations=case['declarations'],reference_rows=len(ir['rows']),predicted_rows=case['parsed_constraints'],
        count_deficit=max(0,len(ir['rows'])-case['parsed_constraints']),has_domain_tag='<VAR_TYPE>' in raw,
        same_as_pair=raw==pred[('MILP' if variant=='LP' else 'LP')+'_'+p]['raw_xml']))
table(d/'industrial_compatibility.csv',records)
summary={}
for v in ['MILP','LP']:
    for split in ['all','test','train','dev']:
        group=[x for x in records if x['problem'].startswith(v+'_') and (split=='all' or x['split']==split)]
        result=dict(problems=len(group),**{k:sum(x[k] for x in group) for k in group[0] if k not in ('problem','split','predicted_vars','input_len','diagnosis')})
        result['always_binary']=result['binary']/result['n']
        result['max_input']=max(x['input_len'] for x in group)
        summary[v+'_'+split]=result
write(d/'industrial_summary.json',summary)
print(summary['MILP_test'],summary['LP_test'])
