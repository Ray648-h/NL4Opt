"""
Candidate-diversity experiment (实验 1E): does a more diverse candidate set
raise the reranking ceiling?

The ablation (实验 1D) showed the three semantic scores are flat because
``oracle_has_correct = 0.6869`` — 31% of dev samples have NO fully-correct
candidate in the beam-4 set, so scoring cannot help those.  This driver widens
the candidate set and measures the two ceilings the user's decision rule keys on:

  oracle_h = #samples whose candidate set contains a fully-correct declaration / #samples
  oracle_c = declaration-level accuracy of the *best* candidate (perfect reranker)

and also applies the existing R0 scorer (model log-prob + legacy semantic) on
top, to see whether diversification + rerank beats the 0.8692 baseline.

Decode modes (all re-use ``rerank.py``'s copy-mechanism cache handling):
  beamK     standard beam search, K candidates
  sampleK   nucleus sampling (top_p=0.9, temperature=1.0), K samples

Note: HF >= 4.62 moved group/diverse beam search to a remote ``custom_generate``
repo requiring ``trust_remote_code=True``; we deliberately skip it (no remote
code execution) and use sampling as the high-diversity lever instead.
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
import parsers
import test_utils


DECODE_CONFIGS = [
    ('beam4',    dict(num_beams=4, num_return_sequences=4)),
    ('beam8',    dict(num_beams=8, num_return_sequences=8)),
    ('sample4',  dict(do_sample=True, num_return_sequences=4, top_p=0.9, temperature=1.0)),
    ('sample8',  dict(do_sample=True, num_return_sequences=8, top_p=0.9, temperature=1.0)),
    ('sample16', dict(do_sample=True, num_return_sequences=16, top_p=0.9, temperature=1.0)),
]


def generate_candidates(model, batch, cfg):
    """Decode ``num_return_sequences`` candidates per example in the given mode.

    The copy mechanism reads ``self._cache_input_ids`` whenever ``generate``
    calls ``forward`` with ``input_ids=None``, so that cache must match the
    batch expansion `generate` performs internally: ``num_beams`` for beam /
    diverse-beam search, ``num_return_sequences`` for sampling (num_beams=1).
    """
    num_beams = cfg.get('num_beams', 1)
    n_ret = cfg.get('num_return_sequences', num_beams)
    do_sample = cfg.get('do_sample', False)
    model.eval()
    decoding_length = model.max_position_embeddings - 1
    expand = num_beams if num_beams > 1 else n_ret
    model.bert._cache_input_ids = batch.input_ids.repeat_interleave(expand, dim=0)

    kw = dict(input_ids=batch.input_ids, attention_mask=batch.attention_masks,
              max_length=decoding_length, early_stopping=False, no_repeat_ngram_size=0,
              return_dict_in_generate=True)
    if do_sample:
        kw.update(do_sample=True, top_k=0, top_p=cfg.get('top_p', 0.9),
                  temperature=cfg.get('temperature', 1.0), num_beams=1,
                  num_return_sequences=n_ret)
    else:
        kw.update(num_beams=num_beams, num_return_sequences=n_ret)
        if cfg.get('num_beam_groups'):
            kw.update(num_beam_groups=cfg['num_beam_groups'],
                      diversity_penalty=cfg.get('diversity_penalty', 0.5))

    with torch.no_grad():
        out = model.bert.generate(**kw)
    ids = out.sequences
    scores = getattr(out, 'sequences_scores', None)
    if scores is None:
        # Sampling has no beam log-prob; fall back to rank order (earlier = higher),
        # so the R0 model-score term degrades gracefully to a weak position prior.
        scores = -torch.arange(ids.size(0), dtype=torch.float32, device=ids.device)
    return ids, scores


def rerank_r0(cands, om, parser, grammar, decoder_start):
    """R0 scorer (== rerank.py): hard filter + model log-prob + legacy semantic.

    ``cands`` entries are ``(ids, score, text, gold_score)``.  Returns
    ``(best_text, best_ids, best_gold_score)``.
    """
    scored = []
    for ids, sc, txt, g in cands:
        if not is_grammar_valid(grammar, ids, decoder_start):
            continue
        form = R.parse_candidate(txt, om, parser)
        if form is None or getattr(form, 'objective', None) is None \
                or form.objective.direction == '':
            continue
        total = R.model_score(ids, sc) + R.semantic_score(form, om)
        scored.append((total, txt, ids, g))
    if not scored:
        ids, sc, txt, g = cands[0]
        scored = [(R.model_score(ids, sc), txt, ids, g)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1], scored[0][2], scored[0][3]


def collect(model, tokenizer, dataset, config, cfg, args):
    """Decode one config over the whole dataset -> list of per-example records."""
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
            ids, scores = generate_candidates(model, batch, cfg)
            K = cfg.get('num_return_sequences', cfg.get('num_beams', 1))
            B = batch.input_ids.size(0)
            for i in range(B):
                om = batch.order_mapping[i] if i < len(batch.order_mapping) else None
                gold = batch_gold[i]
                did = batch.doc_ids[i]
                cands = []
                any_full = False
                for k in range(K):
                    c_ids = R.strip_trailing_pads(ids[i * K + k], pad_token_id)
                    sc = float(scores[i * K + k])
                    txt = tokenizer.decode(c_ids, skip_special_tokens=True)
                    g = test_utils.collate_score_declarations(
                        [txt], [gold], [did], [om], print_errors=False, per_declaration=False)
                    if g >= 1.0:
                        any_full = True
                    cands.append((c_ids, sc, txt, g))
                examples.append({'cands': cands, 'gold': gold, 'doc_id': did,
                                 'om': om, 'any_full': any_full})
    return examples


def evaluate(examples, parser, grammar, decoder_start):
    gold_all = [e['gold'] for e in examples]
    doc_all = [e['doc_id'] for e in examples]
    om_all = [e['om'] for e in examples]
    K = len(examples[0]['cands'])

    top1_texts = [e['cands'][0][2] for e in examples]
    rerank_texts, rerank_ids = [], []
    oracle_texts = []
    n_impr = n_hurt = 0
    n_unique = 0
    for e in examples:
        rt, ri, rg = rerank_r0(e['cands'], e['om'], parser, grammar, decoder_start)
        rerank_texts.append(rt)
        rerank_ids.append(ri)
        base_g = e['cands'][0][3]
        if rg > base_g + 1e-9:
            n_impr += 1
        elif rg < base_g - 1e-9:
            n_hurt += 1
        best = max(e['cands'], key=lambda c: c[3])
        oracle_texts.append(best[2])
        n_unique += len({c[2] for c in e['cands']})

    top1_acc = test_utils.collate_score_declarations(
        top1_texts, gold_all, doc_all, om_all, print_errors=False, per_declaration=False)
    rerank_acc = test_utils.collate_score_declarations(
        rerank_texts, gold_all, doc_all, om_all, print_errors=False, per_declaration=False)
    oracle_c = test_utils.collate_score_declarations(
        oracle_texts, gold_all, doc_all, om_all, print_errors=False, per_declaration=False)
    oracle_h = sum(1 for e in examples if e['any_full']) / max(1, len(examples))
    n_parse = sum(1 for t, o in zip(rerank_texts, om_all)
                  if parser.parse(t, o).objective.direction != '')
    n_valid = sum(1 for i in rerank_ids if is_grammar_valid(grammar, i, decoder_start))
    return {
        'top1_acc': top1_acc,
        'rerank_acc': rerank_acc,
        'oracle_c': oracle_c,
        'oracle_h': oracle_h,
        'unique_per_K': n_unique / (max(1, len(examples)) * K),
        'parse': n_parse / max(1, len(examples)),
        'gram': n_valid / max(1, len(examples)),
        'impr': n_impr,
        'hurt': n_hurt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/local_8gb.json')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--data', default='data/dev.jsonl')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only', default='', help='comma-separated config names to run (default: all)')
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

    only = {s for s in args.only.split(',') if s.strip()}
    configs = [c for c in DECODE_CONFIGS if not only or c[0] in only]

    print(f"{'config':10} {'K':>2} {'top1':>8} {'rerank':>8} {'oracle_c':>9} "
          f"{'oracle_h':>9} {'uniq/K':>7} {'parse':>7} {'gram':>7} {'impr':>5} {'hurt':>5}")
    out = {}
    for name, cfg in configs:
        examples = collect(model, tokenizer, dataset, config, cfg, args)
        m = evaluate(examples, parser, grammar, decoder_start)
        K = cfg.get('num_return_sequences', cfg.get('num_beams', 1))
        out[name] = {'K': K, 'cfg': cfg, **m}
        print(f"{name:10} {K:>2} {m['top1_acc']:>8.4f} {m['rerank_acc']:>8.4f} "
              f"{m['oracle_c']:>9.4f} {m['oracle_h']:>9.4f} {m['unique_per_K']:>7.3f} "
              f"{m['parse']:>7.4f} {m['gram']:>7.4f} {m['impr']:>5d} {m['hurt']:>5d}")

    with open('results_rerank_diverse.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)


if __name__ == '__main__':
    main()
