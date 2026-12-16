# Phase 11 research plan

Phase 11 starts only after E1 produces a complete 99-problem result.

## Evidence from public implementations

MLPgroup's winning approach already demonstrates the most relevant baseline:
typed entity markers around every input span, BART-large + Copy, and all-at-once
formulation generation. The repository also contains predicted-entity and noisy
entity configurations. This should be reproduced before proposing a new joint
architecture.

## P1 experiments

1. Reproduce four controlled input conditions with a compatible retrained model:
   raw document, trigger prompt, Gold full-entity highlighting and Predicted
   full-entity highlighting.
2. Compare per-declaration and all-at-once generation, with special attention to
   the 390 Gold declarations versus 349 trigger records.
3. Train with Gold, predicted and synthetic noisy spans. Use out-of-fold Task 1
   predictions for Train to avoid self-prediction leakage.
4. Stratify downstream errors by Task 1 label, boundary/type error and missing
   declaration trigger.

## P2 candidates

- CRF token marginals as real uncertainty, not Viterbi-score pseudo-probability.
- N-best constrained BIO paths and multiple entity hypotheses.
- Confidence-aware marker embeddings.
- Soft entity conditioning into the BART encoder.
- A BART token-classification auxiliary head, only after pipeline baselines show
  which entity errors dominate.

## Required claims and ablations

Any proposed joint method must report Task 1 F1, official Task 2 accuracy,
coverage, problem exact match, parse rate and compute cost. It must separate gains
from backbone size, all-at-once decoding, entity enrichment, predicted-entity
training and uncertainty handling.

VIGOR remains optional post-hoc diagnostics. It is not a training target or a
hard filter in this plan.
