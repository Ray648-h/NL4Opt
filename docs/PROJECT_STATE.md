# NL4Opt project state

## Phase 11 — 2026-12-17

See PHASE11_RESULTS.md for industrial data, archive replay and GPU NER.
The Mac workspace START_HERE.md and research_guide live outside Git.
Team Long generation and UIUC checkpoints remain unavailable.

Updated 2026-12-17. Cloud run supersedes the cs68 preparation notes below.

The nl4opt-cloud checkout at /home/easyai/nl4opt/NL4Opt used base 72513fa
plus synced training files from local 5925170. The run.json commit alone
identifies the base. The final predictor allows PosixPath during safe loading.
RTX 4090, Python 3.10.12, torch 2.6.0+cu124 in two venvs. nl4opt-ner used
Transformers 4.46.3, Lightning 1.9.5, TorchMetrics 0.11.4 and a local
AllenNLP-compatible top-1 CRF. nl4opt-gen used Transformers 5.20.2.
The legacy AllenNLP install has unresolved dependencies and is unused.

Cloud best under experiments/phase10/ner_cloud/checkpoints/best-epoch=6.ckpt.
Mac inference export and reports under LLM4OR/experiments/phase10/cloud/.
NER F1 0.884689. E0 0.428205 and E1 0.400000 on 99 Dev.
Next investigate missing constraint directions and variable aliases. See
PHASE10_RESULTS.md and END_TO_END_INTERFACE.md.

## Historical cs68 preparation

## Repository

- Upstream collaboration repository: `https://github.com/Ray648-h/NL4Opt`.
- Base branch: `feature/task1-reproduction`, commit
  `4d1d1846840ecffb75ea4dae3c63986c7f750729`.
- Active local-only branch: `feature/e2e-pipeline`. It has not been pushed or merged.
- Task 1 source provenance: official `nl4opt-subtask1-baseline`, commit
  `c9f212c2008dd05517af1cdc76eac37e27a872db`, Apache-2.0.
- Task 2 source/training provenance: `a5514ecd2df085cf2d6830fe0be2d6c15f591e6c`, MIT.

VIGOR-Opt remains in the separate local `LLM4OR` workspace as a frozen exploratory
artifact. It is not a required component of the Phase 10 pipeline.

## Models

### Task 1

- Architecture: XLM-R + Linear + BIO-constrained CRF.
- Checkpoint: not available.
- Locally reproduced Dev F1: not available.
- Server environment: `/data/private/s202511582006/conda/envs/nl4opt-ner`.
- Restored versions: Python 3.9.25, Torch 1.11.0+cu113, Transformers 4.18.0,
  PyTorch Lightning 1.3.8, AllenNLP 2.9.3, TorchMetrics 0.6.0,
  Protobuf 3.20.0 and TensorBoard 2.9.0.
- Current blocker: the `cs68` NVIDIA driver is unresponsive. `nvidia-smi` and a
  process importing the AllenNLP CRF enter uninterruptible `D` state. No training
  was started in this condition.

### Task 2

- Architecture: BART-base + Copy, per-declaration prompt, greedy decoding.
- Local checkpoint: `assets/checkpoints/task2/phase9d_deadline_best.mdl` in the
  parent `LLM4OR` workspace.
- Server checkpoint:
  `/data/private/s202511582006/home/phase9d/NL4Opt/output/phase9d_deadline/20261210_030554/best-checkpoint.mdl`.
- SHA-256: `9b64d74cff68b677ed3eaa15e11082a613d538158945a6736905aab1aed03c03`.
- Environment: Python 3.10.22, Torch 2.6.0+cu118, Transformers 5.20.2,
  GTX 1080 Ti.
- Preserved server Python:
  `/data/private/s202511582006/home/phase9d/.venv/bin/python`.
- Best training epoch: 23 of 30.
- Training Dev accuracy: 0.433908.
- Unmodified official JSON-Gold scorer on 99 Dev problems: 0.428205.

## Data

- Train: 713 problems.
- Dev: 99 problems.
- Test: 289 problems.
- Token-sequence alignment between Task 1 CoNLL and Task 2 JSON is 713/713 for
  Train and 99/99 for Dev after excluding explicit whitespace-only JSON tokens.
- Matching is based on normalized token sequences, not file position.

## Phase 10 code completed

- `e2e/alignment.py`: audited cross-task identity matching.
- `e2e/bio.py`: BIO conversion with half-open character spans, round-trip
  validation and explicit illegal-I repairs.
- `e2e/task2_inputs.py`: label-free predicted-trigger records and predicted
  first-occurrence variable mapping.
- `scripts/phase10_audit_alignment.py`: materialized alignment reports.
- `scripts/phase10_convert_bio.py`: structured BIO to entity/Task 2 records.
- `scripts/phase10_predict_entities.py`: Task 1 inference wrapper with structured
  JSONL output and real checkpoint provenance.
- Minimal fixes to the official Task 1 `load_model` path test and prediction
  tokenizer selection.
- Six integration unit tests pass locally and on `cs68` with CPU-only Python.
- `scripts/phase10_audit_triggers.py`: declaration/trigger cardinality and
  silent-`zip` loss audit.

## Current blockers

1. `cs68` GPU driver health must be restored by the server administrator before
   a safe Task 1 smoke or training run.
2. Task 1 has no checkpoint, so Predicted Entity and E1 are not yet runnable.
3. The Dev audit found 390 Gold declarations, 353 raw direction spans and 349
   usable direction spans. In 39 problems the counts differ. The official
   per-declaration `zip` forms only 348 pairs, silently dropping 42 declarations
   and one surplus trigger. Counts do not establish semantic alignment.
4. The existing Task 2 checkpoint accepts per-declaration trigger prompts. The
   MLPgroup all-at-once entity-enriched model is a Phase 11 retraining option, not
   a drop-in input change for the frozen checkpoint.

## Next executable sequence

1. Confirm `nvidia-smi` and a minimal Torch CUDA allocation return normally.
2. Run real two-problem Task 1 smoke with `xlm-roberta-base`.
3. Strictly reload the smoke checkpoint and run official span metrics.
4. Train Task 1 on 713 Train / 99 Dev and record per-class and micro metrics.
5. Produce structured Dev predictions with `phase10_predict_entities.py`.
6. Convert predictions to Task 2 records and run a one-sample end-to-end smoke.
7. Run all 99 Dev problems without removing missing-trigger examples.
8. Compare E0 Gold Entity and E1 Predicted Entity with the official scorer.
