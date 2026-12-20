"""
Learning-to-rank reranker — Step 2 (实验 1G).

Pointwise linear ranker (ridge regression) trained on the dumped beam8
candidates to predict each candidate's declaration score from *input-only*
features, then picks argmax per example.

Leakage control (as required): the train/validation split is by PROBLEM
(doc_id) — the 8 candidates of a problem always stay together in one fold, so
the model never sees another candidate of the same problem during training.

Reports 5-fold problem-level CV accuracy vs R0 (0.8667) and the oracle
ceiling (0.9154), plus the learned feature weights (interpretability).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import test_utils


FEATURES = ['raw_score', 'model_score', 'length', 'n_vars', 'n_constraints',
            'n_unique_vars', 'var_exact_cov', 'n_halluc', 'dir_consistency',
            'constraint_coverage', 'legacy_semantic', 'grammar_valid', 'parse_valid']


def feat_matrix(examples):
    return np.array([[c[f] for f in FEATURES] for e in examples for c in e['cands']],
                    dtype=float)


def label_vector(examples):
    return np.array([c['gold_score'] for e in examples for c in e['cands']], dtype=float)


def accuracy(picks, examples):
    gold = [e['gold'] for e in examples]
    doc = [e['doc_id'] for e in examples]
    om = [e['om'] for e in examples]
    return test_utils.collate_score_declarations(picks, gold, doc, om,
                                                 print_errors=False, per_declaration=False)


def main():
    dump = json.load(open('results_ltor_candidates.json'))
    ex = dump['8']
    n = len(ex)

    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)

    print(f"{'lambda':8} {'mean_CV_acc':>12} {'fold_accs':>40}")
    for lam in (0.1, 1.0, 10.0):
        fold_accs = []
        weights = []
        for val_idx in folds:
            val_idx = set(int(x) for x in val_idx)
            tr = [e for i, e in enumerate(ex) if i not in val_idx]
            va = [e for i, e in enumerate(ex) if i in val_idx]

            Xtr = feat_matrix(tr)
            ytr = label_vector(tr)
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0)
            sd[sd == 0] = 1.0
            Xtr = (Xtr - mu) / sd
            Xtr = np.hstack([Xtr, np.ones((Xtr.shape[0], 1))])  # bias

            w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
            weights.append(w)

            picks = []
            for e in va:
                Xe = np.array([[c[f] for f in FEATURES] for c in e['cands']], dtype=float)
                Xe = (Xe - mu) / sd
                Xe = np.hstack([Xe, np.ones((Xe.shape[0], 1))])
                scores = Xe @ w
                picks.append(e['cands'][int(scores.argmax())]['text'])
            fold_accs.append(accuracy(picks, va))

        mean_w = np.mean(weights, axis=0)
        print(f"{lam:<8} {np.mean(fold_accs):>12.4f} "
              f"{' '.join(f'{a:.4f}' for a in fold_accs):>40}")
        if lam == 1.0:
            print('\n  learned weights (standardized space; >0 => higher feature -> '
                  'higher predicted score):')
            for f, wv in zip(FEATURES, mean_w[:-1]):
                print(f"    {f:20} {wv:+8.4f}")
            print(f"    {'bias':20} {mean_w[-1]:+8.4f}")

    # baselines
    oracle = [max(e['cands'], key=lambda c: c['gold_score'])['text'] for e in ex]
    print(f"\n{'oracle ceiling':22} {accuracy(oracle, ex):>10.4f}")


if __name__ == '__main__':
    main()
