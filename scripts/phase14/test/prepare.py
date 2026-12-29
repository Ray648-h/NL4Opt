from pathlib import Path as P
import json,shutil
r=P('phase10/NL4Opt')
d=P('experiments/phase14/test/stage');d.mkdir(parents=True,exist_ok=True)
def edit(file,pairs):
 s=file.read_text()
 for a,b in pairs:
  assert a in s,a
  s=s.replace(a,b)
 (d/file.name).write_text(s)
for n in ['train13','ensemble13','rerank','topk_viterbi']:
 edit(r/f'task1_span/{n}.py',[])
edit(r/'task1_retrieval/core.py',[])
src=(r/'task1_retrieval/features.py').read_text()
src=src[:src.index('            info["bio_matches"]')]+'''            lines("inputs/D0.jsonl",[{k:x[k] for k in ("problem_id","document","spans")} for x in results])
'''+src[src.index('        torch.save(dict(hash=SHA, rows=cache)'):]
(d/'features.py').write_text(src.replace('D = HOME / "phase12/results"','D = HOME / "phase14test"').replace('("dev", "gen", "industrial", "train")','("gen",)').replace('old = read(paths(kind))','old = read(D/"raw.jsonl")').replace('gen=99','gen=289'))
edit(r/'task1_span/phrase.py',[('root / "experiments/phase12"','Path.home()/"phase12/results"'),('root / "experiments/phase13"','Path.home()/"phase14test"'),('old / (k + ".pt")','(D if k=="gen" else old)/(k+".pt")')])
edit(r/'task1_span/neighbors.py',[('load("gen") + load("industrial")','load("gen")')])
u=P('scripts/phase13/uiuc')
edit(u/'infer13.py',[("'A4':99","'A4':289")])
edit(u/'job.py',[(",'dev.jsonl'",""),("U/'uiuc_eval.py'","P('uiuc_eval.py')")])
edit(P('scripts/research/uiuc_eval.py'),[("'A4':99","'A4':289"),("Path('dev.jsonl')","Path('test.jsonl')")])
shutil.copytree('experiments/phase13/upstream/improvements',d/'improvements',dirs_exist_ok=True)
t=P('third_party/nl4opt-competition/generation_data/test.jsonl')
shutil.copy(t,d)
with (d/'raw.jsonl').open('w') as f:
 for line in t.open():
  [(pid,x)]=json.loads(line).items()
  print(json.dumps(dict(problem_id=pid,document=x['document'],tokens=[{k:t[k] for k in ('text','id','start','end','ws','disabled') if k in t} for t in x['tokens']])),file=f)
