"""Unit tests and local artifact checks. Integration checks require the Mac experiment cache."""
import json
import sys
from pathlib import Path
import pytest
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import topk_viterbi as vk
data=here.parents[2]/'experiments'/'phase13'
requires_run=pytest.mark.skipif(not (data/'ensemble_complete').exists(),reason='requires Phase 13 artifacts')
def records(path):
    with path.open() as f:
        for line in f:yield json.loads(line)
def test_top_k():
    vk.test_paths()
@requires_run
def test_forward_backward():
    import ensemble13
    ensemble13.test_fb()
@requires_run
def test_training_only():
    source=set()
    labels=set()
    for i,r in enumerate(records(data/'phrase_retrieval/span_metadata.jsonl')):
        assert r['embedding']==i and r['problem_id'].startswith('train-')
        source.add(r['problem_id'])
        labels.add(r['entity_type'])
        assert r['source_context'][r['char_start']:r['char_end']]==r['surface_text']
    assert len(source)==713 and len(labels)==7 and 'O' in labels
@requires_run
@pytest.mark.parametrize('prefix,n',[('D',99),('I',24)])
def test_projection(prefix,n):
    import ensemble13 as a
    cache=a.load('gen' if prefix=='D' else 'industrial')
    sent=list(records(data/'deberta'/(prefix+'1.jsonl')))
    mix=list(records(data/'deberta'/(prefix+'2.jsonl')))
    assert len(sent)==len(mix)==len(cache)==n
    for x,b,c in zip(cache,sent,mix):
        assert x['words']==b['words']==c['words']
        assert x['pid']==b['pid']==c['pid']
        assert len(b['tags'])==len(x['words'])==len(c['tags'])
        for r in (b,c):
            p=torch.tensor(r['probs'])
            assert p.shape==(len(x['words']),13)
            assert torch.allclose(p.sum(1),torch.ones(len(p)),atol=1e-5) and (p>=0).all()
            prev='O'
            for tag in r['tags']:
                if tag.startswith('I-'):assert prev in (tag,'B-'+tag[2:])
                prev=tag
            assert a.export(x,[a.tags.index(t) for t in r['tags']])==r['spans']
@requires_run
def test_model_selection():
    import csv
    with (data/'deberta/training_log.csv').open() as f:
        selected=min(csv.DictReader(f),key=lambda row:float(row['dev_loss']))
    with (data/'reports/visible.csv').open() as f:
        output=next(x for x in csv.DictReader(f) if x['method']=='D1')
    assert abs(float(selected['f1'])-float(output['F1']))<1e-8
