# Phase 10 end-to-end integration

## Published connection mechanisms

The competition defines Task 2 as logical-form generation from detected problem
entities, but the official Task 2 baseline reads Gold `spans` from generation
JSON rather than invoking Task 1 online.

The MLPgroup winning system provides the closest reusable implementation:

- `scripts/predict_ner_spans.py` converts official Task 1 predictions into Task 2
  JSON span objects;
- `enrich_ner` inserts typed entity markers into the input document;
- its default system uses all-at-once generation rather than declaration-level
  trigger prompts;
- it publishes Gold, predicted and noisy-entity configurations and data.

Source: `https://github.com/MLPgroup/nl4opt-generation`, MIT license. Phase 10's
prediction wrapper adapts the conversion idea but adds provenance, strict offset
checks, diagnostics and a label-free output contract.

## Structured Task 1 prediction contract

Each JSONL row contains:

```json
{
  "problem_id": "string",
  "document": "original text",
  "tokens": [{"id": 0, "text": "...", "start": 0, "end": 1, "ws": true}],
  "bio_tags": ["O", "B-VAR"],
  "entities": [{
    "text": "tables",
    "start": 10,
    "end": 16,
    "token_start": 2,
    "token_end": 2,
    "type": "span",
    "label": "VAR",
    "confidence": null,
    "source": "task1_pred"
  }],
  "model": {
    "checkpoint": "...",
    "checkpoint_sha256": "...",
    "encoder_model": "xlm-roberta-base",
    "device": "cuda:0"
  },
  "prediction_status": "ok",
  "bio_repairs": []
}
```

Character offsets are left-closed/right-open and must satisfy
`document[start:end] == text`. Official Task 2 token ends remain inclusive.
Confidence is `null` until a real CRF marginal or calibrated sequence confidence
is implemented; no Viterbi score is misreported as a probability.

## BIO conversion

- `B-X` begins a new entity.
- `I-X` continues only an active entity of type `X`.
- An illegal `I-X` is deterministically repaired to `B-X` and recorded.
- `O` closes the current entity.
- Explicit whitespace-only JSON tokens receive `O`; Task 1 never sees them.

## Alignment

Task 1 CoNLL rows do not contain official problem IDs. Alignment therefore uses
the full normalized token sequence. Unicode is NFKC-normalized and zero-width
characters are removed. Explicit whitespace-only generation tokens are excluded
because the CoNLL first column cannot represent them.

Observed results:

- Train: 713/713 unique matches.
- Dev: 99/99 unique matches.
- Ambiguous matches: 0.
- File position is not used as an identity key.

Reports are stored under `experiments/phase10/alignment/`.

## Declaration/trigger cardinality audit

The Dev set contains 390 Gold declarations: 99 objectives and 291 constraints.
Its annotations contain 99 `OBJ_DIR` and 254 `CONST_DIR` spans. Four of the
constraint-direction spans have offsets but no `text`, leaving 349 usable
triggers.

This aggregate difference hides per-problem behavior. Thirty-nine problems have
different declaration and usable-trigger counts: 34 have one fewer trigger,
four have two fewer and one has one surplus trigger. Consequently, the official
loader's ordered `zip` creates 348 pairs, drops 42 declarations and drops one
surplus trigger. This is a cardinality audit only; matching counts cannot prove
that a trigger is semantically paired with the correct declaration.

The machine-readable evidence is
`experiments/phase10/trigger_audit_dev.json`.

## Variable mapping and evaluation isolation

Inference records never read Gold declarations or Gold variable mappings.
Predicted variables receive stable indices by normalized first occurrence. Exact
surface aliases share an index after Unicode/case/whitespace normalization.

The unmodified official scorer may use the Gold `order_mapping` only inside the
isolated evaluation stage. It must not be passed to Task 1, prompt construction
or neural generation.

## Frozen-checkpoint Task 2 input

For E1 the 30-epoch Task 2 model retains its training distribution:

- objective records are prompted by predicted `OBJ_DIR`;
- constraint records are prompted by predicted `CONST_DIR`;
- objective records precede constraint records;
- constraints retain document order;
- no full-entity markers are injected into the frozen checkpoint input.

Missing triggers remain explicit missing predictions. Problems are never removed
from the 99-problem scorer denominator.

Full entity highlighting and all-at-once generation require Task 2 retraining and
belong to Phase 11.

## Reproducible server handoff

The two stages intentionally use separate Python environments on `cs68`:

- Task 1: `/data/private/s202511582006/conda/envs/nl4opt-ner/bin/python`
- Task 2: `/data/private/s202511582006/home/phase9d/.venv/bin/python`

After an administrator restores the NVIDIA driver, first require both
`nvidia-smi` and a minimal Torch CUDA allocation to return normally. Then run the
Task 1 smoke/full training from the isolated checkout; do not reuse the Task 2
environment. The official default is `xlm-roberta-large`. Any
`xlm-roberta-base` run is a separately named lightweight control.

After selecting a real best checkpoint, structured Dev prediction and conversion
are:

```bash
cd /data/private/s202511582006/home/phase10/NL4Opt
TASK1_PY=/data/private/s202511582006/conda/envs/nl4opt-ner/bin/python

$TASK1_PY scripts/phase10_predict_entities.py \
  --checkpoint /absolute/path/to/best.ckpt \
  --generation-data /data/private/s202511582006/home/phase9d/NL4Opt/data/dev.jsonl \
  --output experiments/phase10/predictions/task1_dev.jsonl \
  --device cuda:0

$TASK1_PY scripts/phase10_convert_bio.py \
  --predictions experiments/phase10/predictions/task1_dev.jsonl \
  --entities-output experiments/phase10/predictions/task1_dev_entities.jsonl \
  --task2-output experiments/phase10/inputs/e1_task2_records.jsonl \
  --diagnostics-output experiments/phase10/diagnostics/adapter_dev.jsonl
```

The generated Task 2 records satisfy the Phase 9 inference contract. Run the
strict loader and greedy inference in the preserved Phase 9D environment with
the trusted checkpoint, using the existing `phase9b_smoke_test.py` first and
`phase9b_run_dev.py` second. Its official scoring function iterates all 99 Gold
rows and treats a missing problem prediction as empty; therefore a no-trigger
problem is not removed from the official denominator. Adapter diagnostics must
still be used for the separate trigger/problem coverage metrics.

```bash
TASK2_PY=/data/private/s202511582006/home/phase9d/.venv/bin/python
PHASE9=/data/private/s202511582006/home/phase9d/LLM4OR
OFFICIAL=/data/private/s202511582006/home/phase9d/NL4Opt
CHECKPOINT=$OFFICIAL/output/phase9d_deadline/20261210_030554/best-checkpoint.mdl

$TASK2_PY $PHASE9/scripts/phase9b_smoke_test.py \
  --checkpoint $CHECKPOINT --official-dir $OFFICIAL \
  --records experiments/phase10/inputs/e1_task2_records.jsonl \
  --output experiments/phase10/diagnostics/e1_smoke.json \
  --gpu 0 --trust-checkpoint-pickle

$TASK2_PY $PHASE9/scripts/phase9b_run_dev.py \
  --checkpoint $CHECKPOINT --official-dir $OFFICIAL \
  --records experiments/phase10/inputs/e1_task2_records.jsonl \
  --gold $OFFICIAL/data/dev.jsonl \
  --output-dir experiments/phase10/e1_dev \
  --gpu 0 --trust-checkpoint-pickle
```

`--trust-checkpoint-pickle` is justified only for this already hashed, locally
trained Phase 9D asset. It must not be used with an unverified checkpoint.
