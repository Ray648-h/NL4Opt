"""
Learning-to-rank diagnostic — Step 1 (实验 1F).

Dump beam4 / beam8 candidates (rich *input-only* features + the gold
declaration score, used ONLY for analysis) and answer four questions:

  1. which examples gain a fully-correct candidate when going beam4 -> beam8;
  2. at what beam rank (raw generation prob order) the best correct candidate sits;
  3. why the current R0 scorer (model log-prob + legacy semantic) misses it;
  4. which candidate features actually separate correct from wrong candidates.

This feeds Step 2 (a candidate-level LTR reranker).  If a reranker is later
trained on these gold labels, it MUST split by PROBLEM (doc_id) — never split
candidates of the same problem across train/val — otherwise the model leaks the
answer through shared problem context.
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from data import LPMappingDataset
from constants import SPECIAL_TOKENS
from utils import generate_decoder_inputs_outputs
from improvements.grammar_state import GrammarStateMachine
from improvements.constrained_decode import is_grammar_valid
from improvements import rerank as R
from improvements import semantic_score as sem
import parsers
import test_utils


BEAMS = [4, 8]
FEATURES = ['model_score', 'raw_score', 'length', 'n_vars', 'n_constraints',
            'n_unique_vars', 'var_exact_cov', 'n_halluc', 'dir_consistency',
            'constraint_coverage', 'legacy_semantic', 'grammar_valid', 'parse_valid']


def candidate_features(txt, ids, raw_score, om, nl, parser, grammar, decoder_start):
    form = R.parse_candidate(txt, om, parser)
    raw_vars = sem.raw_var_names(txt)
    om = om or {}
    om_lower = {str(k).lower() for k in om}
    halluc = [v for v in raw_vars if v not in om and v.lower() not in om_lower]
    parse_valid = (form is not None and getattr(form, 'objective', None) is not None
                   and form.objective.direction != '')
    return {
        'raw_score': float(raw_score),
        'model_score': R.model_score(ids, raw_score),
        'length': len(ids),
        'grammar_valid': bool(is_grammar_valid(grammar, ids, decoder_start)),
        'parse_valid': bool(parse_valid),
        'direction': sem.gen_direction(txt),
        'n_vars': len(raw_vars),
        'n_constraints': sem.gen_constraint_count(txt),
        'n_unique_vars': len(set(raw_vars)),
        'var_exact_cov': (len(raw_vars) - len(halluc)) / max(1, len(raw_vars)),
        'n_halluc': len(halluc),
        'dir_consistency': sem.direction_consistency_score(txt, nl),
        'constraint_coverage': sem.constraint_coverage_score(txt, nl),
        'legacy_semantic': R.semantic_score(form, om),
    }


def r0_total(f):
    """R0 scorer (rerank.py): hard filter by grammar+parse, then model+legacy."""
    if not f['grammar_valid'] or not f['parse_valid']:
        return None
    return f['model_score'] + f['legacy_semantic']


def collect(model, tokenizer, dataset, config, K, args, parser, grammar, decoder_start):
    examples = []
    pad_token_id = tokenizer.pad_token_id
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=args.batch, shuffle=False,
                                collate_fn=dataset.collate_fn):
            dio = generate_decoder_inputs_outputs(batch, tokenizer, model, False,
                                                  config.max_position_embeddings,
                                                  replace_pad_tokens=False)
            batch_gold = [tokenizer.decode(x, skip_special_tokens=True)
                          for x in dio['decoder_labels']]
            ids, scores = R.generate_candidates(model, batch, K)
            B = batch.input_ids.size(0)
            for i in range(B):
                om = batch.order_mapping[i] if i < len(batch.order_mapping) else None
                nl = batch.document[i] if i < len(batch.document) else ''
                gold = batch_gold[i]
                did = batch.doc_ids[i]
                cands = []
                for k in range(K):
                    c_ids = R.strip_trailing_pads(ids[i * K + k], pad_token_id)
                    txt = tokenizer.decode(c_ids, skip_special_tokens=True)
                    f = candidate_features(txt, c_ids, scores[i * K + k], om, nl,
                                           parser, grammar, decoder_start)
                    g = test_utils.collate_score_declarations(
                        [txt], [gold], [did], [om], print_errors=False, per_declaration=False)
                    f['gold_score'] = g
                    f['gold_full'] = bool(g >= 1.0)
                    f['text'] = txt
                    cands.append(f)
                examples.append({'doc_id': did, 'om': om, 'nl': nl, 'gold': gold,
                                 'cands': cands})
    return examples


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0.0 or vy == 0.0:
        return 0.0
    return cov / (vx * vy) ** 0.5


def analyze(examples_by_beam):
    ex4, ex8 = examples_by_beam[4], examples_by_beam[8]
    assert [e['doc_id'] for e in ex4] == [e['doc_id'] for e in ex8]
    n = len(ex4)

    # --- Analysis 1: beam4 -> beam8 candidate-set gain --------------------- #
    has4 = [any(c['gold_full'] for c in e['cands']) for e in ex4]
    has8 = [any(c['gold_full'] for c in e['cands']) for e in ex8]
    gain = [ex4[i]['doc_id'] for i in range(n) if not has4[i] and has8[i]]
    lost = [ex4[i]['doc_id'] for i in range(n) if has4[i] and not has8[i]]
    both = sum(1 for i in range(n) if has4[i] and has8[i])
    neither = sum(1 for i in range(n) if not has4[i] and not has8[i])
    print('=== Analysis 1: beam4 -> beam8 candidate-set gain ===')
    print(f"beam4 has full-correct: {sum(has4)}/{n}")
    print(f"beam8 has full-correct: {sum(has8)}/{n}")
    print(f"gain (beam8 only): {len(gain)} -> {gain}")
    print(f"lost (beam4 only): {len(lost)} -> {lost}")
    print(f"both: {both}, neither: {neither}\n")

    # --- Analysis 2: beam rank of best correct candidate (beam8) ----------- #
    ranks = []
    for e in ex8:
        for k, c in enumerate(e['cands']):
            if c['gold_full']:
                ranks.append(k)
                break
    from collections import Counter
    dist = Counter(ranks)
    print('=== Analysis 2: beam rank of the best correct candidate (beam8) ===')
    for k in range(8):
        print(f"  rank {k}: {dist.get(k, 0)}")
    print(f"  mean best-correct rank: {sum(ranks)/max(1,len(ranks)):.2f} "
          f"(of {len(ranks)} examples with a correct candidate)\n")

    # --- Analysis 3: R0 misses ------------------------------------------- #
    print('=== Analysis 3: R0 misses (R0 gold < oracle gold) ===')
    miss_rows = []
    for e in ex8:
        # R0 pick = highest r0_total (fallback to candidate 0 if all filtered)
        scored = [(r0_total(c), k) for k, c in enumerate(e['cands'])
                  if r0_total(c) is not None]
        r0_k = 0 if not scored else max(scored, key=lambda x: x[0])[1]
        # oracle pick = best gold
        oracle_k = max(range(len(e['cands'])), key=lambda k: e['cands'][k]['gold_score'])
        r0_g = e['cands'][r0_k]['gold_score']
        oracle_g = e['cands'][oracle_k]['gold_score']
        # rank of the oracle-best candidate under R0 ordering
        order = sorted(range(len(e['cands'])),
                       key=lambda k: (r0_total(e['cands'][k]) is None,
                                      -(r0_total(e['cands'][k]) or -1e9)))
        oracle_r0_rank = order.index(oracle_k) + 1
        if oracle_g > r0_g + 1e-9:
            miss_rows.append((e['doc_id'], r0_g, oracle_g, oracle_r0_rank,
                              e['cands'][r0_k], e['cands'][oracle_k]))
    print(f"miss examples: {len(miss_rows)}")
    print(f"{'doc_id':14} {'r0_g':>6} {'oracle_g':>8} {'oracle_R0_rank':>14}")
    for did, r0_g, og, orank, c_r0, c_or in miss_rows:
        print(f"{did:14} {r0_g:>6.3f} {og:>8.3f} {orank:>14d}")
    # aggregate: over miss rows, which feature does the oracle candidate win on?
    if miss_rows:
        deltas = {f: [] for f in FEATURES}
        for did, r0_g, og, orank, c_r0, c_or in miss_rows:
            for f in FEATURES:
                deltas[f].append(c_or[f] - c_r0[f])
        print('\n  mean(oracle_feature - r0_feature) over miss examples '
              '(>0 => correct candidate is HIGHER on it):')
        for f in FEATURES:
            d = deltas[f]
            print(f"    {f:20} {sum(d)/len(d):+8.4f}")
    print()

    # --- Analysis 4: feature discriminativeness (all beam8 candidates) ----- #
    print('=== Analysis 4: feature vs correctness (all beam8 candidates) ===')
    allc = [c for e in ex8 for c in e['cands']]
    print(f"{'feature':20} {'mean(correct)':>14} {'mean(wrong)':>12} "
          f"{'r(gold_full)':>12} {'r(gold_score)':>13}")
    for f in FEATURES:
        corr = [c[f] for c in allc if c['gold_full']]
        wron = [c[f] for c in allc if not c['gold_full']]
        r_full = pearson([c[f] for c in allc], [1.0 if c['gold_full'] else 0.0 for c in allc])
        r_score = pearson([c[f] for c in allc], [c['gold_score'] for c in allc])
        mc = sum(corr) / max(1, len(corr))
        mw = sum(wron) / max(1, len(wron))
        print(f"{f:20} {mc:>14.4f} {mw:>12.4f} {r_full:>12.4f} {r_score:>13.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/local_8gb.json')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--data', default='data/dev.jsonl')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    config = Config.from_json_file(args.config)
    use_gpu = config.use_gpu and torch.cuda.is_available()
    if use_gpu:
        torch.cuda.set_device(args.gpu)

    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, cache_dir=config.bert_cache_dir)
    tokenizer.add_tokens(SPECIAL_TOKENS)
    model = R.load_model(config, tokenizer, args.ckpt, use_gpu, args.gpu)
    decoder_start = model.bert.config.decoder_start_token_id or tokenizer.eos_token_id
    grammar = GrammarStateMachine(tokenizer)
    parser = parsers.ModelOutputXMLParser(print_errors=False)

    dataset = LPMappingDataset(args.data, tokenizer=tokenizer, max_length=config.max_length,
                               gpu=use_gpu, enrich_ner=config.enrich_ner)
    dataset.numberize()
    if args.limit:
        dataset.data = dataset.data[:args.limit]

    examples_by_beam = {}
    for K in BEAMS:
        examples_by_beam[K] = collect(model, tokenizer, dataset, config, K, args,
                                      parser, grammar, decoder_start)

    # save candidates for the upcoming LTR step
    dump = {str(K): examples_by_beam[K] for K in BEAMS}
    with open('results_ltor_candidates.json', 'w', encoding='utf-8') as f:
        json.dump(dump, f, ensure_ascii=False)
    print(f'saved candidates to results_ltor_candidates.json '
          f'(beam4={len(examples_by_beam[4])}, beam8={len(examples_by_beam[8])} examples)\n')

    analyze(examples_by_beam)


if __name__ == '__main__':
    main()
