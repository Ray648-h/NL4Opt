"""Paired official-score uncertainty and controlled contrasts."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parents[2]
D=R/'experiments/phase13'
T=D/'reports'
E=D/'end_to_end'
def load(p):return {x['method']:x for x in csv.DictReader(p.open())}
v=load(T/'visible.csv')
e=load(E/'metrics.csv')
cases={k:json.loads((E/k/'official_cases.json').read_text()) for k in e}
ids=sorted(cases['D0'])
sample=np.random.default_rng(42).integers(0,99,(5000,99))
draw={}
for m,c in cases.items():
    assert sorted(c)==ids and len(ids)==99
    num=np.array([c[p]['fp']+c[p]['fn'] for p in ids])
    denom=np.array([c[p]['reference_constraints']+1 for p in ids])
    assert denom.sum()==390 and abs(1-num.sum()/390-float(e[m]['official']))<1e-7
    draw[m]=1-num[sample].sum(1)/denom[sample].sum(1)
rows=[]
def add(m,a,b):
    low,high=np.percentile(b,[2.5,97.5])
    rows.append(dict(contrast=m,delta_pp=a*100,low=100*low,high=100*high))
def val(m):return float(e[m]['official'])
for m in e:
    ref='B1' if m.startswith('B') else 'D0'
    add(m+' - '+ref,val(m)-val(ref),draw[m]-draw[ref])
for base,method in [('D1','F1'),('D2','F2'),('D1','D3')]:
    if base in draw and method in draw:
        add(method+' - '+base,val(method)-val(base),draw[method]-draw[base])
if set(['B1','B2','B3','B4'])<=set(e):
    add('B4 - B3',val('B4')-val('B3'),draw['B4']-draw['B3'])
    add('B4 - B2',val('B4')-val('B2'),draw['B4']-draw['B2'])
    add('interaction',val('B4')-val('B3')-val('B2')+val('B1'),draw['B4']-draw['B3']-draw['B2']+draw['B1'])
    fig,ax=plt.subplots(figsize=(7,4))
    for ms,c in [(['B1','B2'],'#17577e'),(['B3','B4'],'#ce612a')]:
        a=[val(m)*100 for m in ms]
        ax.plot([0,1],a,'o-',lw=2,color=c,label='Grammar' if ms[0]=='B3' else 'Beam')
        for i,y in enumerate(a):ax.annotate(f'{ms[i]}  {y:.2f}%',(i,y),xytext=((18 if i else -18),9 if ms[0]=='B3' else -17),textcoords='offset points',ha='center',color=c)
    ax.set_xticks([0,1],['D0',e['B2']['source']])
    ax.set_ylabel('Declaration Accuracy (%)')
    ax.set_title('NL4Opt Dev  |  Matched beam width = 4')
    ax.margins(.25,.28);ax.legend(loc='upper left');fig.tight_layout()
    fig.savefig(T/'joint.png',dpi=180)
with (T/'paired_da.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,ax=plt.subplots(figsize=(8,5))
for m,r in e.items():
    if m.startswith('B'):continue
    x=float(v[m]['F1'])*100;y=val(m)*100
    ax.scatter(x,y,c='#17577e')
    ax.annotate(m,(x,y),xytext=(4,5 if m not in ['F1','F2','D3'] else -13),textcoords='offset points')
ax.set(xlabel='UIUC-visible entity F1 (%)',ylabel='Declaration Accuracy (%)',title='NL4Opt Dev  |  Greedy, 99 paired inputs')
ax.grid(alpha=.2);ax.margins(.15,.15);fig.tight_layout();fig.savefig(T/'ner_da.png',dpi=180)
print(rows)
