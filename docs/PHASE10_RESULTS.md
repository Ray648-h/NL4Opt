# Phase 10 results

## Cloud results, 2026-12-17

XLM-R-large SHA-256 2dfa19f172412917cab174da04b46e2134811b723666965fd0aabd97caa6e23b.
Seed 42, AdamW 1e-5, batch 16, dropout 0.1, 713 Train, 99 Dev.
Early stop after 12 epochs of 25. Minimum validation loss 34.3912 at
zero-based epoch 6. SpanF1 micro P/R/F1 0.87547/0.89410/0.88469.
See metrics/version_0/metrics.csv for per-class scores. Ignore train span
metrics because Lightning shares a metric accumulator reset at validation.

Both runs used the same Phase 9D weight and greedy decoding. All raw outputs
were scored under official Gold mapping after prediction. E0 349 prompts,
261.02 s, 0.428205. E1 331 prompts, 253.56 s including grouped parsing,
0.400000. Both matched 48/99 objectives and one complete problem.
Constraint hits fell from 120 to 109 of 291. All ten declining problems
lost prompts and had missing CONST_DIR spans. 89 scores unchanged.
OBJ_DIR count stayed 99. PARAM, LIMIT and OBJ_NAME do not enter prompts.
73 predicted variable counts differ from Gold, so the official score cannot
measure standalone mapping quality. E1 had 123/331 strictly well-formed XML
records and zero grouped parser exceptions. Parser tolerance can mask errors.
The old E0 envelope filter rejected all problems and was excluded from scoring.
First sample -640645082 matched both constraints and objective [50,30].

## Historical pre-cloud status

## Completed

1. Confirmed that the official baselines do not implement an online end-to-end
   Task 1 → Task 2 pipeline.
2. Audited the MLPgroup winning implementation and found a reusable MIT-licensed
   predicted-span converter, entity enrichment, all-at-once generation and noisy
   entity experiments.
3. Created local branch `feature/e2e-pipeline` from
   `feature/task1-reproduction`; nothing was pushed or merged.
4. Created an isolated server checkout at
   `/data/private/s202511582006/home/phase10/NL4Opt`.
5. Restored the legacy Task 1 environment package versions.
6. Fixed the official Task 1 bitwise file-test bug and prediction tokenizer/model
   mismatch.
7. Implemented structured predictions, BIO conversion, label-free Task 2 input
   records and alignment reports.
8. Verified unique data alignment:
   - Train: 713/713 (1.0)
   - Dev: 99/99 (1.0)
9. Audited the 390-declaration/349-trigger discrepancy. Thirty-nine Dev problems
   have a cardinality mismatch; the official ordered `zip` retains 348 pairs,
   drops 42 declarations and drops one surplus trigger.
10. Seven Phase 10 integration tests pass locally; the first six also passed in
    the server CPU environment before the final trigger-audit test was added.

## Resource blocker

On 2026-12-16, host `cs68` (`gputest12`) accepted SSH and had 1.9 TB free on
`/data`, but the NVIDIA driver did not answer. Every `nvidia-smi` process entered
uninterruptible `D` state; importing the AllenNLP CRF also entered `D` state even
after `CUDA_VISIBLE_DEVICES` was cleared. SIGKILL could not reap these processes.

No Task 1 training was started. Starting a training job without a successful
GPU allocation gate would risk a hung job and cannot produce a trustworthy
result.

## Results not yet available

- Task 1 checkpoint: not available.
- Task 1 Dev micro-F1/per-class metrics: not run.
- Structured real Dev predictions: not run.
- First neural end-to-end sample: not run.
- E1 Predicted Entity official accuracy: not run.
- Gold-versus-Predicted gap: not available.
- Real error propagation statistics: not available.

The existing E0 Gold Entity result remains 0.428205 with the frozen 30-epoch
Task 2 checkpoint; it was produced in Phase 9D and has not been relabeled as a
Phase 10 Predicted Entity result.
