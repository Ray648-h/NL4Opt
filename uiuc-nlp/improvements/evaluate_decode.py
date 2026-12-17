"""
Compare decoding strategies for NL4Opt Task 2 (实验 1B).

Strategies:
  1. Greedy            (num_beams=1)
  2. Beam search       (num_beams=N)
  3. Constrained beam  (num_beams=N + GrammarConstrainedLogitsProcessor)

Reports, per strategy:
  - Accuracy        : NL4Opt declaration-level score (scoring.overall_score)
  - Parse Rate      : fraction of predictions the XML parser turns into a
                      non-empty formulation
  - Grammar Validity: fraction of predictions fully accepted by the grammar
                      automaton and terminated cleanly at <eos>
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
from constants import SPECIAL_TOKENS
from utils import generate_decoder_inputs_outputs
from improvements.grammar_state import GrammarStateMachine
from improvements.constrained_decode import build_constrained_processor, is_grammar_valid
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


def decode(model, tokenizer, dataset, config, beam_size, logits_processor, use_gpu, eval_batch):
    pred_ids, pred_texts, gold_texts, doc_ids, order_mappings = [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=eval_batch, shuffle=False,
                                collate_fn=dataset.collate_fn):
            outputs = model.predict(batch, tokenizer, beam_size=beam_size,
                                    logits_processor=logits_processor)
            pred_ids.extend(outputs['decoded_ids'].tolist())
            pred_texts.extend(tokenizer.decode(x, skip_special_tokens=True)
                              for x in outputs['decoded_ids'])

            dio = generate_decoder_inputs_outputs(batch, tokenizer, model, use_gpu,
                                                  config.max_position_embeddings,
                                                  replace_pad_tokens=False)
            gold_texts.extend(tokenizer.decode(x, skip_special_tokens=True)
                              for x in dio['decoder_labels'])
            doc_ids.extend(batch.doc_ids)
            order_mappings.extend(batch.order_mapping)
    return pred_ids, pred_texts, gold_texts, doc_ids, order_mappings


def metrics(pred_ids, pred_texts, gold_texts, doc_ids, order_mappings, grammar, decoder_start):
    acc = test_utils.collate_score_declarations(pred_texts, gold_texts, doc_ids,
                                                order_mappings, print_errors=False,
                                                per_declaration=False)
    parser = parsers.ModelOutputXMLParser(print_errors=False)
    n_parse = sum(1 for pt, om in zip(pred_texts, order_mappings)
                  if parser.parse(pt, om).objective.direction != '')
    n_valid = sum(1 for ids in pred_ids if is_grammar_valid(grammar, ids, decoder_start))
    return {
        'accuracy': acc,
        'parse_rate': n_parse / max(1, len(pred_texts)),
        'grammar_validity': n_valid / max(1, len(pred_ids)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/remote_11gb.json')
    ap.add_argument('--ckpt', default=None, help='checkpoint .mdl; omit to use an untrained model')
    ap.add_argument('--data', default='data/dev.jsonl')
    ap.add_argument('--beam', type=int, default=4)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0, help='only decode first N examples (0 = all)')
    ap.add_argument('--penalties', default='2,5', help='comma-separated soft penalties (logit subtraction) for the ablation')
    ap.add_argument('--out-dir', default='.', help='directory to write results_pred_*.json into')
    args = ap.parse_args()

    config = Config.from_json_file(args.config)
    use_gpu = config.use_gpu and torch.cuda.is_available()
    if use_gpu:
        torch.cuda.set_device(args.gpu)

    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, cache_dir=config.bert_cache_dir)
    tokenizer.add_tokens(SPECIAL_TOKENS)

    model = load_model(config, tokenizer, args.ckpt, use_gpu, args.gpu)
    decoder_start = model.bert.config.decoder_start_token_id or tokenizer.eos_token_id
    grammar = GrammarStateMachine(tokenizer)
    constrained = build_constrained_processor(tokenizer, model)

    dataset = LPMappingDataset(args.data, tokenizer=tokenizer, max_length=config.max_length,
                               gpu=use_gpu, enrich_ner=config.enrich_ner)
    dataset.numberize()
    if args.limit:
        dataset.data = dataset.data[:args.limit]

    strategies = [
        ('greedy', 1, None),
        (f'beam{args.beam}', args.beam, None),
    ]
    for p in [float(x) for x in args.penalties.split(',') if x.strip()]:
        strategies.append((f'soft-beam{args.beam}-{p:g}', args.beam,
                           [build_constrained_processor(tokenizer, model, penalty=p)]))
    strategies.append((f'constrained-beam{args.beam}', args.beam, [constrained]))

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{'strategy':22} {'accuracy':>10} {'parse_rate':>11} {'grammar_validity':>17}")
    for name, beam, lp in strategies:
        pred_ids, pred_texts, gold_texts, doc_ids, oms = decode(
            model, tokenizer, dataset, config, beam, lp, use_gpu, args.batch)
        m = metrics(pred_ids, pred_texts, gold_texts, doc_ids, oms, grammar, decoder_start)
        print(f"{name:22} {m['accuracy']:>10.4f} {m['parse_rate']:>11.4f} {m['grammar_validity']:>17.4f}")
        # stash predictions for later error analysis
        out = {'strategy': name, 'metrics': m,
               'pred_texts': pred_texts, 'gold_texts': gold_texts, 'doc_ids': doc_ids}
        with open(os.path.join(args.out_dir, f'results_pred_{name}.json'), 'w') as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == '__main__':
    main()
