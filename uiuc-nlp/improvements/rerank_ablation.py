"""
Input-output semantic-consistency reranking ablation (实验 1D).

Additive to `rerank.py` (实验 1C): it reuses its candidate generation and R0
scorer, and layers the three *input-only* semantic scores from
`semantic_score.py` on top.  It does NOT overwrite `rerank.py` or its
`results_rerank_beam*.json`.

  R0 = model log-prob + legacy semantic            (== rerank.py, current 0.8692)
  R1 = R0 + S_var  (variable existence)
  R2 = R0 + S_dir  (objective direction consistency)
  R3 = R0 + S_coverage (constraint coverage)
  R4 = R0 + S_var + S_dir + S_coverage

Decision rule the user asked for:
  oracle high + rerank low  -> improve the scorer
  oracle low  + rerank low  -> improve candidate generation
so we also report two oracle ceilings:
  oracle_ceiling    = best-candidate accuracy (perfect reranker upper bound)
  oracle_has_correct = (# samples whose candidate set contains a fully-correct
                        declaration) / (# samples)   -- the new "Oracle Accuracy"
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
from model import TextMappingModel
from data import LPMappingDataset
from constants import SPECIAL_TOKENS, OBJ_DIR_MINIMIZE, OBJ_DIR_MAXIMIZE
from utils import generate_decoder_inputs_outputs
from improvements.grammar_state import GrammarStateMachine
from improvements.constrained_decode import is_grammar_valid
from improvements import rerank as rerank_mod
from improvements import semantic_score as sem
import parsers
import test_utils


# Feature name -> weight for each ablation config.  Every feature is in its
# natural scale (model log-prob is negative, the semantic scores are in [0,1]);
# because reranking only compares *relative* order, uniform weight 1.0 is a
# reasonable start and the weights are tuned on dev only.
ABLATIONS = {
    'R0': {'model': 1.0, 'legacy': 1.0},
    'R1': {'model': 1.0, 'legacy': 1.0, 'var': 1.0},
    'R2': {'model': 1.0, 'legacy': 1.0, 'dir': 1.0},
    'R3': {'model': 1.0, 'legacy': 1.0, 'cov': 1.0},
    'R4': {'model': 1.0, 'legacy': 1.0, 'var': 1.0, 'dir': 1.0, 'cov': 1.0},
}


def _passes_hard_filter(feats, ids, grammar, decoder_start):
    """Syntax/parse validity as a HARD filter (before any semantic ranking)."""
    if not is_grammar_valid(grammar, ids, decoder_start):
        return False
    form = feats.get('form')
    if form is None or getattr(form, 'objective', None) is None \
            or form.objective.direction == '':
        return False
    return True


def rerank_with_weights(cands, weights, grammar, decoder_start):
    """Rank candidates that pass the hard filter by ``sum(w_i * feat_i)``.

    ``cands`` is a list of ``(ids, score, text, feats)`` where ``feats`` is a
    dict with keys 'model', 'legacy', 'var', 'dir', 'cov', 'form'.  Returns
    ``(best_text, best_ids)``.
    """
    scored = []
    for ids, sc, txt, feats, gold_score in cands:
        if not _passes_hard_filter(feats, ids, grammar, decoder_start):
            continue
        total = sum(w * feats.get(name, 0.0) for name, w in weights.items())
        scored.append((total, txt, ids, gold_score))
    if not scored:
        # All candidates failed the hard filters: fall back to top beam (no rerank).
        ids, sc, txt, feats, gold_score = cands[0]
        scored = [(rerank_mod.model_score(ids, sc), txt, ids, gold_score)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1], scored[0][2], scored[0][3]


def dir_error_rate(pred_texts, gold_texts):
    """Fraction of examples whose objective direction differs from gold.

    Counted only over examples whose gold direction is determinable, so the
    denominator is meaningful.
    """
    err = tot = 0
    for p, g in zip(pred_texts, gold_texts):
        gd = sem.gen_direction(g)
        if gd not in (OBJ_DIR_MINIMIZE, OBJ_DIR_MAXIMIZE):
            continue
        tot += 1
        if sem.gen_direction(p) != gd:
            err += 1
    return err / max(1, tot)


def var_hallucination_rate(pred_texts, order_mappings):
    """Fraction of examples containing >=1 variable not in the input entity table."""
    n = 0
    for p, om in zip(pred_texts, order_mappings):
        om = om or {}
        om_lower = {str(k).lower() for k in om}
        if any(v not in om and v.lower() not in om_lower for v in sem.raw_var_names(p)):
            n += 1
    return n / max(1, len(pred_texts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/local_8gb.json')
    ap.add_argument('--ckpt', default=None, help='checkpoint .mdl; omit to use an untrained model')
    ap.add_argument('--data', default='data/dev.jsonl')
    ap.add_argument('--beam', type=int, default=4, help='K candidates per example')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0, help='only decode first N examples (0 = all)')
    args = ap.parse_args()

    config = Config.from_json_file(args.config)
    use_gpu = config.use_gpu and torch.cuda.is_available()
    if use_gpu:
        torch.cuda.set_device(args.gpu)

    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, cache_dir=config.bert_cache_dir)
    tokenizer.add_tokens(SPECIAL_TOKENS)

    model = rerank_mod.load_model(config, tokenizer, args.ckpt, use_gpu, args.gpu)
    decoder_start = model.bert.config.decoder_start_token_id or tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    grammar = GrammarStateMachine(tokenizer)
    parser = parsers.ModelOutputXMLParser(print_errors=False)

    dataset = LPMappingDataset(args.data, tokenizer=tokenizer, max_length=config.max_length,
                               gpu=use_gpu, enrich_ner=config.enrich_ner)
    dataset.numberize()
    if args.limit:
        dataset.data = dataset.data[:args.limit]

    K = args.beam

    # Per-example record.  ``cands`` entries are (ids, score, text, feats).
    examples = []
    greedy_texts, greedy_ids = [], []
    beam_texts = []
    gold_texts, doc_ids, order_mappings, nl_texts = [], [], [], []

    for batch in DataLoader(dataset, batch_size=args.batch, shuffle=False,
                            collate_fn=dataset.collate_fn):
        dio = generate_decoder_inputs_outputs(batch, tokenizer, model, use_gpu,
                                              config.max_position_embeddings,
                                              replace_pad_tokens=False)
        batch_gold = [tokenizer.decode(x, skip_special_tokens=True)
                      for x in dio['decoder_labels']]
        gold_texts.extend(batch_gold)
        doc_ids.extend(batch.doc_ids)
        order_mappings.extend(batch.order_mapping)
        nl_texts.extend(batch.document)

        # Greedy baseline (beam = 1).
        g_ids, _ = rerank_mod.generate_candidates(model, batch, 1)
        g_clean = [rerank_mod.strip_trailing_pads(x, pad_token_id) for x in g_ids]
        greedy_ids.extend(g_clean)
        greedy_texts.extend(tokenizer.decode(x, skip_special_tokens=True) for x in g_clean)

        # K-beam candidates, decoded once and reused by every ablation config.
        c_ids, c_scores = rerank_mod.generate_candidates(model, batch, K)
        B = batch.input_ids.size(0)
        for i in range(B):
            om = batch.order_mapping[i] if i < len(batch.order_mapping) else None
            nl = batch.document[i] if i < len(batch.document) else ''
            gold = batch_gold[i]
            did = batch.doc_ids[i]

            cands = []
            any_full_match = False
            for k in range(K):
                ids = rerank_mod.strip_trailing_pads(c_ids[i * K + k], pad_token_id)
                sc = float(c_scores[i * K + k])
                txt = tokenizer.decode(ids, skip_special_tokens=True)
                form = rerank_mod.parse_candidate(txt, om, parser)
                feats = {
                    'model': rerank_mod.model_score(ids, sc),
                    'legacy': rerank_mod.semantic_score(form, om),
                    'var': sem.var_existence_score(txt, om),
                    'dir': sem.direction_consistency_score(txt, nl),
                    'cov': sem.constraint_coverage_score(txt, nl),
                    'form': form,
                }
                gold_score = test_utils.collate_score_declarations(
                    [txt], [gold], [did], [om], print_errors=False, per_declaration=False)
                if gold_score >= 1.0:
                    any_full_match = True
                cands.append((ids, sc, txt, feats, gold_score))

            examples.append({
                'cands': cands,
                'gold': gold,
                'doc_id': did,
                'om': om,
                'nl': nl,
                'any_full_match': any_full_match,
            })
            beam_texts.append(cands[0][2])

    # ---- evaluate every strategy over the same candidates ----------------- #
    print(f"{'strategy':16} {'acc':>8} {'parse':>8} {'gram':>8} {'oracle_c':>9} "
          f"{'oracle_h':>9} {'dir_err':>9} {'var_hall':>9} {'chg':>4} {'impr':>5} {'hurt':>5}")
    out = {}
    gold_all = [e['gold'] for e in examples]
    doc_all = [e['doc_id'] for e in examples]
    om_all = [e['om'] for e in examples]

    # fixed baselines: greedy / beam top-1
    for name, texts, ids in [('greedy', greedy_texts, greedy_ids),
                             (f'beam{K}', beam_texts, [e['cands'][0][0] for e in examples])]:
        m = _metrics(texts, ids, gold_all, doc_all, om_all, parser, grammar, decoder_start)
        m['oracle_c'] = float('nan')
        m['oracle_h'] = float('nan')
        m['chg'] = 0
        m['impr'] = 0
        m['hurt'] = 0
        out[name] = m
        _print_row(name, m)

    # oracle ceilings (use gold, evaluation only)
    oracle_texts = []
    for e in examples:
        best = max(e['cands'], key=lambda c: c[4])
        oracle_texts.append(best[2])
    n_has_correct = sum(1 for e in examples if e['any_full_match'])
    oracle_c = test_utils.collate_score_declarations(
        oracle_texts, gold_all, doc_all, om_all, print_errors=False, per_declaration=False)
    oracle_h = n_has_correct / max(1, len(examples))
    _print_oracle_row('oracle', oracle_c, oracle_h)

    # ablations R0-R4
    for name, weights in ABLATIONS.items():
        texts, ids = [], []
        n_impr = n_hurt = 0
        for e in examples:
            t, i, g = rerank_with_weights(e['cands'], weights, grammar, decoder_start)
            texts.append(t)
            ids.append(i)
            base_g = e['cands'][0][4]  # beam top-1 gold score
            if g > base_g + 1e-9:
                n_impr += 1
            elif g < base_g - 1e-9:
                n_hurt += 1
        m = _metrics(texts, ids, gold_all, doc_all, om_all, parser, grammar, decoder_start)
        m['oracle_c'] = oracle_c
        m['oracle_h'] = oracle_h
        m['chg'] = sum(1 for t, b in zip(texts, beam_texts) if t != b)
        m['impr'] = n_impr
        m['hurt'] = n_hurt
        out[name] = m
        _print_row(name, m)

    # feature activity: fraction of examples where a feature actually differs
    # across the K candidates (0 = the score never discriminates within a beam).
    feat_names = ['model', 'legacy', 'var', 'dir', 'cov']
    activity = {n: 0 for n in feat_names}
    for e in examples:
        for n in feat_names:
            vals = [c[3][n] for c in e['cands']]
            if len({round(v, 6) for v in vals}) > 1:
                activity[n] += 1
    for n in feat_names:
        activity[n] /= max(1, len(examples))
    print('\nfeature activity (frac. of examples where the score differs across '
          f'the {K} candidates):')
    for n in feat_names:
        print(f"  {n:8} {activity[n]:.4f}")

    with open(f'results_rerank_ablation_beam{K}.json', 'w', encoding='utf-8') as f:
        json.dump({'beam': K, 'oracle_ceiling': oracle_c, 'oracle_has_correct': oracle_h,
                   'ablation_weights': ABLATIONS, 'feature_activity': activity,
                   'strategies': out}, f, ensure_ascii=False)


def _metrics(texts, ids, gold, doc, om, parser, grammar, decoder_start):
    acc = test_utils.collate_score_declarations(texts, gold, doc, om,
                                                print_errors=False, per_declaration=False)
    n_parse = sum(1 for t, o in zip(texts, om) if parser.parse(t, o).objective.direction != '')
    n_valid = sum(1 for i in ids if is_grammar_valid(grammar, i, decoder_start))
    return {
        'acc': acc,
        'parse': n_parse / max(1, len(texts)),
        'gram': n_valid / max(1, len(ids)),
        'dir_err': dir_error_rate(texts, gold),
        'var_hall': var_hallucination_rate(texts, om),
    }


def _print_row(name, m):
    print(f"{name:16} {m['acc']:>8.4f} {m['parse']:>8.4f} {m['gram']:>8.4f} "
          f"{m['oracle_c']:>9.4f} {m['oracle_h']:>9.4f} {m['dir_err']:>9.4f} "
          f"{m['var_hall']:>9.4f} {m['chg']:>4d} {m['impr']:>5d} {m['hurt']:>5d}")


def _print_oracle_row(name, oracle_c, oracle_h):
    print(f"{name:16} {'-':>8} {'-':>8} {'-':>8} "
          f"{oracle_c:>9.4f} {oracle_h:>9.4f} {'-':>9} {'-':>9} {'-':>4} {'-':>5} {'-':>5}")


if __name__ == '__main__':
    main()
