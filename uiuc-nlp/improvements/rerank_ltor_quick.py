"""
Quick R0-variant comparison on the ALREADY-DUMPED beam8 candidates
(results_ltor_candidates.json) — no re-decode needed.

The diagnostic showed ``grammar_valid`` is only ~0.49 for fully-correct
candidates (parse_valid is 1.0), so the R0 hard filter may be discarding
correct candidates.  This quantifies that by re-ranking the dumped candidates
under different hard filters and score functions.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import test_utils


def select_pick(e, hard_filter, score_fn):
    best = None
    for c in e['cands']:
        if hard_filter and not hard_filter(c):
            continue
        s = score_fn(c)
        if best is None or s > best[0]:
            best = (s, c)
    if best is None:
        best = (None, e['cands'][0])
    return best[1]['text']


def accuracy(picks, examples):
    gold = [e['gold'] for e in examples]
    doc = [e['doc_id'] for e in examples]
    om = [e['om'] for e in examples]
    return test_utils.collate_score_declarations(picks, gold, doc, om,
                                                 print_errors=False, per_declaration=False)


def main():
    dump = json.load(open('results_ltor_candidates.json'))
    ex = dump['8']

    # hard filters
    f_grammar_parse = lambda c: c['grammar_valid'] and c['parse_valid']
    f_parse = lambda c: c['parse_valid']
    f_none = lambda c: True

    # score functions
    s_model_legacy = lambda c: c['model_score'] + c['legacy_semantic']
    s_raw_legacy = lambda c: c['raw_score'] + c['legacy_semantic']
    s_legacy = lambda c: c['legacy_semantic']

    variants = [
        ('R0 (grammar+parse | model+legacy)', f_grammar_parse, s_model_legacy),
        ('parse-only       | model+legacy', f_parse, s_model_legacy),
        ('parse-only       | raw+legacy', f_parse, s_raw_legacy),
        ('parse-only       | legacy only', f_parse, s_legacy),
        ('no-filter        | model+legacy', f_none, s_model_legacy),
    ]

    print(f"{'variant':38} {'accuracy':>10}")
    for name, filt, score in variants:
        picks = [select_pick(e, filt, score) for e in ex]
        print(f"{name:38} {accuracy(picks, ex):>10.4f}")

    # oracle ceiling reference (best gold candidate)
    oracle = [max(e['cands'], key=lambda c: c['gold_score'])['text'] for e in ex]
    print(f"{'oracle (best gold candidate)':38} {accuracy(oracle, ex):>10.4f}")


if __name__ == '__main__':
    main()
