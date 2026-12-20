"""
Reranking (候选生成 + 重排序) for NL4Opt Task 2 — 实验 1C.

Additive to 实验 1B (`evaluate_decode.py`): it does NOT modify or overwrite the
greedy / beam / constrained-beam code, nor their `results_pred_*.json`.  Instead
it adds a fourth decoding strategy on top of beam search:

  1. generate K beam candidates per example (`num_return_sequences = K`);
  2. hard-filter candidates by grammar validity + XML parse success;
  3. rerank the survivors with
         S(y) = alpha * S_model(y) + gamma * S_semantic(y)
     where S_model is the length-normalized beam log-prob (`sequences_scores`)
     and S_semantic is an *input-only* score (entity coverage + objective
     direction presence);
  4. also report an *oracle* upper bound (pick the candidate that best matches
     the gold) to show the ceiling reranking could reach with a perfect
     semantic scorer.

The semantic score reads only the input's NER `order_mapping` (which entities
appear in the NL text) — it never reads the gold declaration, so the reranker
does not leak the answer into the model.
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
import parsers
import test_utils


def load_model(config, tokenizer, ckpt_path, use_gpu, gpu):
    model = TextMappingModel(config)
    model.load_bert(config.bert_model_name, cache_dir=config.bert_cache_dir, tokenizer=tokenizer)
    model.bert.resize_token_embeddings(len(tokenizer))
    if ckpt_path:
        state = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(state['model'])
    if use_gpu:
        model.cuda(device=gpu)
    return model


def generate_candidates(model, batch, beam_size):
    """Decode ``beam_size`` candidates per example.

    Returns ``(ids, scores)`` where ``ids`` is ``(B*beam_size, L)`` and
    ``scores`` is ``(B*beam_size,)`` (the raw beam log-prob of each candidate,
    grouped by example).  Mirrors ``model.generate`` (copy-mechanism cache setup,
    same search hyper-params) but additionally requests all beams and their
    scores via ``return_dict_in_generate=True``.
    """
    model.eval()
    decoding_length = model.max_position_embeddings - 1
    # The copy mechanism reads cross-attentions in ``CopyConditionalGeneration.forward``
    # and needs the encoder input ids on every decoder step; ``generate()`` expands
    # the batch by ``num_beams``, so expand the cache to match (same as model.generate).
    model.bert._cache_input_ids = batch.input_ids.repeat_interleave(beam_size, dim=0)
    with torch.no_grad():
        out = model.bert.generate(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_masks,
            max_length=decoding_length,
            early_stopping=False,
            num_beams=beam_size,
            num_return_sequences=beam_size,
            no_repeat_ngram_size=0,
            return_dict_in_generate=True,
        )
    ids = out.sequences                     # (B*K, L)
    scores = getattr(out, "sequences_scores", None)
    if scores is None:
        # Fallback for older transformers: use beam rank (index 0 = best) as a
        # rough probability proxy, so the reranker still runs.
        n = ids.size(0)
        scores = -torch.arange(n, dtype=torch.float32, device=ids.device)
    return ids, scores


def strip_trailing_pads(ids, pad_token_id):
    """Drop trailing ``<pad>`` tokens left by batch/beam padding.

    ``num_return_sequences=K`` pads every beam in the batch to the longest
    beam's length, so an early-terminated beam carries ``<pad>`` tokens after
    its ``<eos>``.  The grammar automaton rejects those pads in its terminal
    state, so without this the pads would falsely fail ``is_grammar_valid``.
    """
    ids = ids.tolist() if hasattr(ids, 'tolist') else list(ids)
    while ids and ids[-1] == pad_token_id:
        ids.pop()
    return ids


def model_score(ids, raw_score):
    """Length-normalized log-prob of one candidate (higher = better)."""
    length = max(1, len(ids))
    return float(raw_score) / length


def parse_candidate(text, order_mapping, parser):
    try:
        return parser.parse(text, order_mapping)
    except Exception:
        return None


def semantic_score(formulation, order_mapping):
    """Input-only soft score in [0, 1].

    Primary signal is *entity coverage*: the fraction of variable/parameter
    names in the declaration that actually appear in the input's NER entity
    table (``order_mapping``).  A name not in the table is a hallucinated
    entity (e.g. the "rack footprint" / "thermal load" bug seen zero-shot).
    A small bonus is given for a well-formed objective direction.
    """
    if formulation is None:
        return 0.0
    om = order_mapping or {}
    terms = []
    dir_ok = False
    if getattr(formulation, "objective", None) is not None:
        terms.extend(formulation.objective.terms.keys())
        dir_ok = formulation.objective.direction in (OBJ_DIR_MINIMIZE, OBJ_DIR_MAXIMIZE)
    for c in formulation.constraints:
        terms.extend(c.terms.keys())
    terms = [t for t in terms if t]
    if not terms:
        return 0.0
    coverage = sum(1 for t in terms if t in om) / len(terms)
    return 0.8 * coverage + 0.2 * (1.0 if dir_ok else 0.0)


def rerank(cand_ids, cand_scores, cand_texts, order_mapping, parser, grammar,
           decoder_start, alpha=1.0, gamma=1.0):
    """Hard-filter by grammar+parse, then rank survivors by
    ``alpha*S_model + gamma*S_semantic``.  Returns ``(best_text, best_ids)``.

    ``cand_ids`` are already truncated at ``<eos>`` by the caller."""
    scored = []
    for ids, sc, txt in zip(cand_ids, cand_scores, cand_texts):
        if not is_grammar_valid(grammar, ids, decoder_start):
            continue
        form = parse_candidate(txt, order_mapping, parser)
        if form is None or getattr(form, "objective", None) is None \
                or form.objective.direction == "":
            continue
        total = alpha * model_score(ids, sc) + gamma * semantic_score(form, order_mapping)
        scored.append((total, txt, ids))
    if not scored:
        # All candidates failed the hard filters: fall back to the top beam
        # (no rerank) so the strategy still emits a prediction.
        scored = [(model_score(cand_ids[0], cand_scores[0]), cand_texts[0], cand_ids[0])]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1], scored[0][2]


def oracle_best(cand_texts, gold_text, doc_id, order_mapping):
    """Upper bound: pick the candidate with the highest gold declaration score."""
    best_text = cand_texts[0]
    best_acc = -1.0
    for txt in cand_texts:
        acc = test_utils.collate_score_declarations(
            [txt], [gold_text], [doc_id], [order_mapping],
            print_errors=False, per_declaration=False)
        if acc > best_acc:
            best_acc = acc
            best_text = txt
    return best_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/remote_11gb.json')
    ap.add_argument('--ckpt', default=None, help='checkpoint .mdl; omit to use an untrained model')
    ap.add_argument('--data', default='data/dev.jsonl')
    ap.add_argument('--beam', type=int, default=4, help='K candidates per example')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0, help='only decode first N examples (0 = all)')
    ap.add_argument('--alpha', type=float, default=1.0, help='weight of S_model (beam log-prob)')
    ap.add_argument('--gamma', type=float, default=1.0, help='weight of S_semantic (input-only)')
    args = ap.parse_args()

    config = Config.from_json_file(args.config)
    use_gpu = config.use_gpu and torch.cuda.is_available()
    if use_gpu:
        torch.cuda.set_device(args.gpu)

    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, cache_dir=config.bert_cache_dir)
    tokenizer.add_tokens(SPECIAL_TOKENS)

    model = load_model(config, tokenizer, args.ckpt, use_gpu, args.gpu)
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
    names = ['greedy', f'beam{K}', f'rerank{K}', f'oracle{K}']
    pred_texts = {n: [] for n in names}
    pred_ids = {n: [] for n in names}
    gold_texts, doc_ids, order_mappings = [], [], []

    for batch in DataLoader(dataset, batch_size=args.batch, shuffle=False,
                            collate_fn=dataset.collate_fn):
        dio = generate_decoder_inputs_outputs(batch, tokenizer, model, use_gpu,
                                              config.max_position_embeddings,
                                              replace_pad_tokens=False)
        gold_texts.extend(tokenizer.decode(x, skip_special_tokens=True)
                          for x in dio['decoder_labels'])
        doc_ids.extend(batch.doc_ids)
        order_mappings.extend(batch.order_mapping)

        # Greedy baseline (beam = 1).
        g_ids, _ = generate_candidates(model, batch, 1)
        g_clean = [strip_trailing_pads(x, pad_token_id) for x in g_ids]
        pred_ids['greedy'].extend(g_clean)
        pred_texts['greedy'].extend(tokenizer.decode(x, skip_special_tokens=True)
                                    for x in g_clean)

        # K-beam candidates used by beam / rerank / oracle.
        c_ids, c_scores = generate_candidates(model, batch, K)
        B = batch.input_ids.size(0)
        for i in range(B):
            om = batch.order_mapping[i] if i < len(batch.order_mapping) else None
            ids_i = [strip_trailing_pads(c_ids[i * K + k], pad_token_id) for k in range(K)]
            sc_i = c_scores[i * K:(i + 1) * K]
            txt_i = [tokenizer.decode(x, skip_special_tokens=True) for x in ids_i]

            pred_texts[f'beam{K}'].append(txt_i[0])
            pred_ids[f'beam{K}'].append(ids_i[0])

            rt, ri = rerank(ids_i, sc_i, txt_i, om, parser, grammar, decoder_start,
                            args.alpha, args.gamma)
            pred_texts[f'rerank{K}'].append(rt)
            pred_ids[f'rerank{K}'].append(ri)

            ot = oracle_best(txt_i, gold_texts[-B + i], doc_ids[-B + i], om)
            pred_texts[f'oracle{K}'].append(ot)
            pred_ids[f'oracle{K}'].append(ids_i[0])  # ids unused for oracle metric

    # Metrics.
    out = {}
    print(f"{'strategy':12} {'accuracy':>10} {'parse_rate':>11} {'grammar_validity':>17}")
    for n in names:
        acc = test_utils.collate_score_declarations(pred_texts[n], gold_texts, doc_ids,
                                                    order_mappings, print_errors=False,
                                                    per_declaration=False)
        n_parse = sum(1 for pt, om in zip(pred_texts[n], order_mappings)
                      if parser.parse(pt, om).objective.direction != '')
        n_valid = sum(1 for ids in pred_ids[n] if is_grammar_valid(grammar, ids, decoder_start))
        m = {
            'accuracy': acc,
            'parse_rate': n_parse / max(1, len(pred_texts[n])),
            'grammar_validity': n_valid / max(1, len(pred_ids[n])),
        }
        out[n] = {'metrics': m, 'pred_texts': pred_texts[n]}
        print(f"{n:12} {m['accuracy']:>10.4f} {m['parse_rate']:>11.4f} "
              f"{m['grammar_validity']:>17.4f}")

    with open(f'results_rerank_beam{K}.json', 'w', encoding='utf-8') as f:
        json.dump({'beam': K, 'alpha': args.alpha, 'gamma': args.gamma, 'strategies': out},
                  f, ensure_ascii=False)


if __name__ == '__main__':
    main()
