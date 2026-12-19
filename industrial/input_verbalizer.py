"""Text-only deterministic conversion. Provenance is used by a separate label projection."""
import re
from collections import Counter
names="Alpha Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa Lambda Mu Nu Xi Omicron Pi Rho Sigma Tau Upsilon Phi Chi Psi Omega".split()
number=r'[+-]?\d+(?:\.\d+)?'
def verbalize(text):
    parts=[];align=[];aliases={};mentions=[]
    def add(s):
        parts.append(s)
    def source(a,b,replacement=None):
        pos=sum(map(len,parts))
        value=text[a:b] if replacement is None else replacement
        align.append((a,b,pos,pos+len(value)))
        add(value)
    def alias(name):
        pos=sum(map(len,parts));add(name)
        mentions.append((pos,pos+len(name)))
    def finish():
        return dict(document=''.join(parts),source_segments=align,id_to_alias=aliases,
                    alias_to_id={v:k for k,v in aliases.items()},mentions=mentions)
    if 'Option IDs in order:' not in text:
        m=re.match(r'Plan three periods at (minimum) (cost)\.',text)
        if m:
            source(*m.span(1),'Minimize');add(' ');source(*m.span(2));add(' over three periods.')
            source(m.end(),len(text))
        else:source(0,len(text))
        return finish()
    a=text.index('Option IDs in order:')
    header=text[:a].rstrip()
    m=re.search(r'Option IDs in order: (.*?)\. Unit ([^:]+): (.*?)\. (?=Requirement )',text)
    if not m:raise ValueError('unrecognized table')
    ids=m[1].split(', ')
    assert len(ids)==len(set(ids))<=len(names)
    aliases.update(zip(ids,names))
    def vals(group,i):
        assert re.fullmatch(number+r'(?:, '+number+r')*',group[i])
        out=[(group.start(i)+v.start(),group.start(i)+v.end()) for v in re.finditer(number,group[i])]
        assert len(out)==len(ids)
        return out
    objective=vals(m,3)
    rows=[];pos=m.end()
    while pos<len(text):
        q=re.compile(r'Requirement (\d+), limit ('+number+r'), contributions in option order: (.*?)\.(?: |$)').match(text,pos)
        if not q:raise ValueError(text[pos:])
        rows.append((q,vals(q,3)))
        pos=q.end()
    rules=[('Each listed requirement must be met or exceeded.','must be met or exceeded','at least'),
           ('Each listed requirement must be met exactly.','must be met exactly','exactly'),
           ('Loads must be at most the listed limits.','at most','at most')]
    cue=None
    for ending,original,relation in rules:
        if header.endswith(ending):
            header=header[:-len(ending)].rstrip()
            start=text.index(original,len(header))
            cue=(start,start+len(original),relation)
            break
    source(0,len(header))
    add(' The options are ')
    for i,name in enumerate(aliases.values()):
        if i:add(', ')
        alias(name)
    add('.')
    for name,v in zip(aliases.values(),objective):
        add(' ');alias(name)
        if m[2] in ('costs','yields'):add(' '+m[2]+' ')
        else:add(' has unit '+m[2]+' of ')
        source(*v);add(' per unit.')
    for q,vs in rows:
        add(' For requirement ');source(*q.span(1))
        if cue:
            add(', the total must be ');source(*cue);add(' ')
        else:add(', the limit is ')
        source(*q.span(2));add('. The contributions per unit in the same order are ')
        for j,v in enumerate(vs):
            if j:add(', ')
            source(*v)
        add('.')
    result=finish()
    assert Counter(re.findall(number,result['document']))==Counter(re.findall(number,text))-Counter(ids)
    return result

def project(old,info):
    out=[]
    for s in old:
        found=False
        for a,b,c,d in info['source_segments']:
            if a<=s['start']<s['end']<=b:
                if b-a==d-c:l,r=c+s['start']-a,c+s['end']-a
                else:
                    assert (a,b)==(s['start'],s['end'])
                    l,r=c,d
                out.append(dict(start=l,end=r,text=info['document'][l:r],label=s['label'],source=[s['start'],s['end']]))
                found=True
        assert found,s
    for a,b in info['mentions']:
        out.append(dict(start=a,end=b,text=info['document'][a:b],label='VAR',source='derived_alias'))
    return sorted(out,key=lambda s:s['start'])

def tokenize(text,spans=()):
    ts=[dict(text=m[0],start=m.start(),end=m.end(),id=i) for i,m in enumerate(re.finditer(number+r'%?|\w+|[^\w\s]',text))]
    y=['O']*len(ts)
    for s in spans:
        assert text[s['start']:s['end']]==s['text']
        i=next(t['id'] for t in ts if t['start']==s['start'])
        j=next(t['id'] for t in ts if t['end']==s['end'])
        assert j>=i and set(y[i:j+1])=={'O'}
        y[i:j+1]=['B-'+s['label']]+['I-'+s['label']]*(j-i)
    return ts,y
