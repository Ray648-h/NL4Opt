# Model Weights Inventory

All primary model checkpoints are categorized under `weights/` with relative symlinks kept at their original experiment/asset paths so existing scripts continue to work without modification.

## 1. Task 1 — Entity Recognition (NER)

| Category | File | Size | Architecture & Description | Original Path (Symlinked) |
|---|---|---|---|---|
| **XLM-R Baseline** | `task1_ner/xlmr_baseline/best.pt` | 2.1 GB | XLM-R-large + Linear + CRF (Phase 10, 713 train, epoch 7 best) | `experiments/phase10/cloud/best.pt` |
| **XLM-R Baseline** | `task1_ner/xlmr_baseline/crf.pt` | 3.5 KB | Extracted CRF head from Phase 10 XLM-R baseline | `experiments/phase12/crf.pt` |
| **DeBERTa NL4Opt** | `task1_ner/deberta_nl4opt/seed42_best_by_dev_loss.pt` | 1.6 GB | DeBERTa-v3-large + CRF (Phase 13 primary, seed 42, min dev loss) | `experiments/phase13/deberta/best_by_dev_loss.pt` |
| **DeBERTa NL4Opt** | `task1_ner/deberta_nl4opt/seed42_best_by_dev_f1.pt` | 1.6 GB | DeBERTa-v3-large + CRF (Phase 13, seed 42, best dev F1) | `experiments/phase13/deberta/best_by_dev_f1.pt` |
| **DeBERTa NL4Opt** | `task1_ner/deberta_nl4opt/seed42_crf.pt` | 3.4 KB | Extracted CRF head from Phase 13 DeBERTa (seed 42) | `experiments/phase13/deberta/crf.pt` |
| **DeBERTa NL4Opt** | `task1_ner/deberta_nl4opt/seed123_best_by_dev_loss.pt` | 1.6 GB | DeBERTa-v3-large + CRF (Phase 14 multi-seed, seed 123) | `experiments/phase14/seed123/best_by_dev_loss.pt` |
| **DeBERTa NL4Opt** | `task1_ner/deberta_nl4opt/seed2026_best_by_dev_loss.pt` | 1.6 GB | DeBERTa-v3-large + CRF (Phase 14 multi-seed, seed 2026) | `experiments/phase14/seed2026/best_by_dev_loss.pt` |
| **DeBERTa Industrial Mixed** | `task1_ner/deberta_industrial_mixed/mixed5_best.pt` | 1.6 GB | DeBERTa-v3-large + CRF fine-tuned from seed42 on 70% NL4Opt + 30% industrial (5 problems), unified NER checkpoint | `experiments/phase14/mixed5/best.pt` |

## 2. Task 2 — LP Formulation Generation

| Category | Path | Size | Architecture & Description | Original Path (Symlinked) |
|---|---|---|---|---|
| **UIUC BART-large** | `task2_generation/uiuc_bart_large/best-checkpoint.mdl` | 1.5 GB | UIUC-NLP BART-large (primary Task 2 generator, 515 keys verified, includes `tokenizer/`, `provenance.json`, `strict_load.json`) | `assets/checkpoints/uiuc/` |
| **UIUC Archive** | `task2_generation/uiuc_bart_large/best-checkpoint.zip` | 1.4 GB | Original zip archive of `best-checkpoint.mdl` (SHA-256 verified) | `assets/checkpoints/uiuc/best-checkpoint.zip` |
| **Phase 9D Baseline** | `task2_generation/phase9d_bart_copy/phase9d_deadline_best.mdl` | 1.6 GB | Self-trained BART-base + Copy per-declaration baseline | `assets/checkpoints/task2/` |

## Notes on Non-Weight Tensors (Kept in `experiments/`)

- `experiments/phase12/{train,dev,gen,industrial}.pt` (~1.0 GB) and `*.npz` (~39 MB): extracted feature/memory-bank caches, not model weights.
- `experiments/phase13/phrase_retrieval/*.npz` (~5.2 MB): phrase-level retrieval vector caches, not model weights.
