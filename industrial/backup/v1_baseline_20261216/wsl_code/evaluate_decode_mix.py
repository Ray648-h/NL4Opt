"""
Compare decoding strategies for the 3rd-place (Team Long) span+attack mix (实验 1B).

Strategies:
  1. Greedy            (num_beams=1)
  2. Beam search       (num_beams=N)
  3. Constrained beam  (num_beams=N + GrammarConstrainedLogitsProcessor)

Reports, per strategy:
  - Accuracy        : NL4Opt declaration-level score of the mixed span+attack
                      predictions (test_utils_mix.collate_score_declarations)
  - Parse Rate      : fraction of documents whose mixed predictions parse to a
                      non-empty formulation
  - Grammar Validity: fraction of generated declarations fully accepted by the
                      grammar automaton and terminated cleanly at <eos>
"""
import argparse
import json
import os
import random
import re

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config_attack import Config_attack
from config_span import Config_span
from model_span import TextMappingModel_span
from model_attack import TextMappingModel_attack
from data_per_declaration_span import DeclarationMappingDataset_span
from data_per_declaration_attack import DeclarationMappingDataset_attack
from constants import SPECIAL_TOKENS
from utils import generate_decoder_inputs_outputs
import test_utils_mix as test_utils
import parsers

from grammar_state import TeamLongGrammar
from constrained_decode import build_processor, is_grammar_valid


def decode(model, tokenizer, dataset, config, num_beams, logits_processor, epoch=1000):
    """Run one model over one per-declaration dataset; return raw per-declaration lists."""
    pred_ids, pred_texts, gold_texts, doc_ids, order_mappings, documents = [], [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=config.eval_batch_size, shuffle=False,
                                collate_fn=dataset.collate_fn):
            outputs = model.predict(batch, tokenizer, epoch=epoch, num_beams=num_beams,
                                    logits_processor=logits_processor)
            dio = generate_decoder_inputs_outputs(batch, tokenizer, model, config.use_gpu,
                                                  config.max_position_embeddings)
            for i in range(len(batch.doc_ids)):
                x = outputs['decoded_ids'][i]
                pred_ids.append(x.tolist())
                # same text extraction as test_utils_mix.evaluate (pred has a
                # decoder_start `</s>` prefix; gold starts at `<s>`)
                pred_txt = tokenizer.decode(x.tolist())[4:]
                gold_txt = tokenizer.decode(dio['decoder_labels'][i].tolist())
                pred_txt, gold_txt = pred_txt[3:-4], gold_txt[3:-4]
                pred_texts.append(pred_txt)
                gold_texts.append(gold_txt)
            doc_ids.extend(batch.doc_ids)
            order_mappings.extend(batch.order_mapping)
            documents.extend(batch.document)
    model.train()
    return pred_ids, pred_texts, gold_texts, doc_ids, order_mappings, documents


def mix(span, attack):
    """Replicate test_utils_mix.evaluate's span+attack merge + post-process rules."""
    _, pred_texts_s, gold_texts_s, doc_ids_s, oms_s, docs_s = span
    _, pred_texts_c, gold_texts_c, doc_ids_c, oms_c, docs_c = attack

    id_to_idx = {}
    for i, did in enumerate(doc_ids_s):
        id_to_idx.setdefault(did, []).append(i)
    id_to_idx_c = {}
    for i, did in enumerate(doc_ids_c):
        id_to_idx_c.setdefault(did, []).append(i)

    pred_f, gold_f, doc_f, om_f, docs_f = [], [], [], [], []
    for did in id_to_idx.keys():
        for i in id_to_idx[did]:
            if 'OBJ_DIR' in pred_texts_s[i]:
                pred_f.append(pred_texts_s[i])
                gold_f.append(gold_texts_s[i])
                doc_f.append(did)
                om_f.append(oms_s[i])
                docs_f.append(docs_s[i])
        for i in id_to_idx_c[did]:
            if 'CONST_DIR' in pred_texts_c[i]:
                pred_f.append(pred_texts_c[i])
                gold_f.append(gold_texts_c[i])
                doc_f.append(did)
                om_f.append(oms_c[i])
                docs_f.append(docs_c[i])

    # rule1: wrong inequality direction
    for i, r in enumerate(pred_f):
        if 'larger' in r or 'must exceed' in r or 'need' in r or '<CONST_DIR> process </CONST_DIR>' in r:
            pred_f[i] = r.replace('LESS_OR_EQUAL', 'GREATER_OR_EQUAL')

    # rule2: fix wrong numbers
    for i, r in enumerate(pred_f):
        doc = docs_f[i]
        doc_num = re.findall(r"\d+[\.\,]?\d*", doc)
        for j, n in enumerate(doc_num):
            if n[-1] == '.' or n[-1] == ',':
                doc_num[j] = n[:-1]
        num = re.findall(r"\d+[\.\,]?\d*", r)
        for j, n in enumerate(num):
            real_value = eval(n.replace(',', ''))
            if real_value > 10 and n not in doc_num:
                best_similarity, best_match = 0, None
                for dn in doc_num:
                    sim = test_utils.similarity(dn, n)
                    if sim > best_similarity:
                        best_similarity, best_match = sim, dn
                if best_match:
                    pred_f[i] = r.replace(n, best_match)
                    num[j] = best_match

    return pred_f, gold_f, doc_f, om_f


def parse_rate(pred_f, doc_f, om_f):
    parser = parsers.ModelOutputXMLParser(print_errors=False)
    n_ok = n_docs = 0
    cur_id = None
    cur_text = ''
    cur_om = None

    def finish():
        nonlocal n_ok, n_docs
        if cur_id is None:
            return
        n_docs += 1
        try:
            if parser.parse(cur_text, cur_om).objective.direction != '':
                n_ok += 1
        except Exception:
            pass

    for pt, did, om in zip(pred_f, doc_f, om_f):
        if did != cur_id:
            finish()
            cur_id = did
            cur_text = pt
            cur_om = om
        else:
            cur_text += pt
    finish()
    return n_ok / max(1, n_docs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--checkpoint', type=str, required=True)
    ap.add_argument('--checkpoint-c', type=str, required=True)
    ap.add_argument('--test-file', type=str, default='data/dev.jsonl')
    ap.add_argument('--beam', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='only decode first N instances (0 = all)')
    ap.add_argument('--output-dir', type=str, default='results_1b')
    args = ap.parse_args()

    use_gpu = args.gpu > -1
    checkpoint = torch.load(args.checkpoint, map_location=f'cuda:{args.gpu}' if use_gpu else 'cpu')
    checkpoint_c = torch.load(args.checkpoint_c, map_location=f'cuda:{args.gpu}' if use_gpu else 'cpu')
    config = Config_span.from_dict(checkpoint['config'])
    config_c = Config_attack.from_dict(checkpoint_c['config'])
    config.test_file = args.test_file
    config_c.test_file = args.test_file
    config.gpu_device = args.gpu
    config.use_gpu = use_gpu
    config_c.gpu_device = args.gpu
    config_c.use_gpu = use_gpu

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.enabled = False
    if use_gpu:
        torch.cuda.set_device(args.gpu)

    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, cache_dir=config.bert_cache_dir)
    tokenizer_c = AutoTokenizer.from_pretrained(config_c.bert_model_name, cache_dir=config_c.bert_cache_dir)
    tokenizer.add_tokens(SPECIAL_TOKENS)
    tokenizer_c.add_tokens(SPECIAL_TOKENS)

    vocabs = {}
    test_set = DeclarationMappingDataset_span(config.test_file, max_length=config.max_length, gpu=use_gpu)
    test_set.numberize(tokenizer, vocabs)
    test_set_c = DeclarationMappingDataset_attack(config_c.test_file, max_length=config_c.max_length, gpu=use_gpu)
    test_set_c.numberize(tokenizer_c, vocabs)

    model = TextMappingModel_span(config, vocabs)
    model.load_bert(config.bert_model_name, cache_dir=config.bert_cache_dir, tokenizer=tokenizer)
    if not config.bert_model_name.startswith('roberta'):
        model.bert.resize_token_embeddings(len(tokenizer))
    model.load_state_dict(checkpoint['model'], strict=True)

    model_c = TextMappingModel_attack(config_c, vocabs)
    model_c.load_bert(config_c.bert_model_name, cache_dir=config_c.bert_cache_dir, tokenizer=tokenizer_c)
    if not config_c.bert_model_name.startswith('roberta'):
        model_c.bert.resize_token_embeddings(len(tokenizer_c))
    model_c.load_state_dict(checkpoint_c['model'], strict=True)

    if use_gpu:
        model.cuda(device=config.gpu_device)
        model_c.cuda(device=config_c.gpu_device)

    if args.limit:
        test_set.data = test_set.data[:args.limit]
        test_set_c.data = test_set_c.data[:args.limit]

    grammar = TeamLongGrammar(tokenizer)
    decoder_start = model.bert.config.decoder_start_token_id or tokenizer.eos_token_id
    constrained_span = build_processor(tokenizer, model)
    constrained_attack = build_processor(tokenizer_c, model_c)

    os.makedirs(args.output_dir, exist_ok=True)

    strategies = [
        ('greedy', 1, None, None),
        (f'beam{args.beam}', args.beam, None, None),
        (f'constrained-beam{args.beam}', args.beam, [constrained_span], [constrained_attack]),
    ]

    print(f"{'strategy':22} {'accuracy':>10} {'parse_rate':>11} {'grammar_validity':>17}")
    for name, nb, lp_s, lp_c in strategies:
        span = decode(model, tokenizer, test_set, config, nb, lp_s)
        attack = decode(model_c, tokenizer_c, test_set_c, config_c, nb, lp_c)
        pred_f, gold_f, doc_f, om_f = mix(span, attack)

        acc = test_utils.collate_score_declarations(pred_f, gold_f, doc_f, om_f, print_errors=False)
        pr = parse_rate(pred_f, doc_f, om_f)

        n_s, n_c = len(span[0]), len(attack[0])
        nv = sum(is_grammar_valid(grammar, ids, decoder_start) for ids in span[0]) + \
             sum(is_grammar_valid(grammar, ids, decoder_start) for ids in attack[0])
        gv = nv / max(1, n_s + n_c)

        m = {'accuracy': acc, 'parse_rate': pr, 'grammar_validity': gv}
        print(f"{name:22} {acc:>10.4f} {pr:>11.4f} {gv:>17.4f}")

        out = {'strategy': name, 'metrics': m,
               'pred_texts': pred_f, 'gold_texts': gold_f, 'doc_ids': doc_f}
        with open(os.path.join(args.output_dir, f'results_pred_{name}.json'), 'w') as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == '__main__':
    main()
