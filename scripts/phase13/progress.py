from pathlib import Path
import datetime,json,csv,re
G=Path('research_guide')
D=Path('experiments/phase13')
def read(p):return json.loads(p.read_text())
def write(p,data):p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
reg=[x for x in read(G/'experiment_registry.json') if not x['id'].startswith('P13_')]
for k,cmd,path in [('preflight','python3 scripts/phase13/preflight_audit.py','reports/visible.csv'),('backbone','bash scripts/phase13/run_phase13.sh','deberta/complete'),('span','bash scripts/phase13/span.sh','span_metrics.csv'),('ensemble','bash scripts/phase13/after_train.sh','ensemble_complete'),('joint','bash scripts/phase13/uiuc/submit.sh B1 B2 B3 B4','end_to_end/B4/done.json')]:
    reg.append(dict(id='P13_'+k,status='SUCCEEDED' if (D/path).exists() else 'PENDING_VERIFICATION',command=cmd,output=str(D)))
write(G/'experiment_registry.json',reg)
with (G/'experiment_registry.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(reg[0]));w.writeheader();w.writerows(reg)
z=read(G/'progress.json');z.update(updated=datetime.datetime.now().astimezone().isoformat(),experiments=reg)
write(G/'progress.json',z)
block='<!-- phase13 -->\n## Phase 13　词级检索、双模型与语法约束\n分支 feature/task1-span-ensemble。操作见 research_guide/PHASE13_RUNBOOK.md，结果见 experiments/phase13。\n\n'
block+=' / '.join(r['id']+' '+r['status'] for r in reg[-5:])+'\n\n'
for path,key in [('reports/visible.csv','F1'),('end_to_end/metrics.csv','official')]:
    block+=('完整实体 F1 ' if key=='F1' else '统一声明准确率 ')+ '，'.join('%s %.2f%%'%(r['method'],100*float(r[key])) for r in csv.DictReader((D/path).open()) if r['method'] in 'D0 D1 D2 D3 P3 P4 context S4 F1 F2 B1 B2 B3 B4'.split())+'\n\n'
block+='Dev 结果含选参。优先核对训练、回传和联合实验完成标记，勿重复启动。工业初稿未审核，不计 F1。下文保留历史记录。\n<!-- /phase13 -->\n'
for p in [Path('START_HERE.md'),G/'CURRENT_STATUS.md',G/'NEXT_ACTIONS.md',G/'GEMINI_HANDOFF.md']:
    p.write_text(block+re.sub(r'(?s)^<!-- phase13 -->.*?<!-- /phase13 -->\n','',p.read_text()))
