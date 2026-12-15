# Subtask 1 reproduction and integration boundary

This directory is an import of the official NL4Opt Subtask 1 baseline at commit
`c9f212c2008dd05517af1cdc76eac37e27a872db`. The imported source remains under its
original Apache-2.0 license in `baseline/LICENSE`.

## Independent environment

Subtask 1 targets Python 3.9, PyTorch 1.11, Transformers 4.18, PyTorch Lightning
1.3.8 and AllenNLP 2.9.3. These versions conflict with the repository-root
Subtask 2 environment (Python 3.10+, PyTorch 2.x, Transformers 5.20.2), so use a
separate environment:

```bash
conda create -n nl4opt-task1 python=3.9.12
conda activate nl4opt-task1
pip install -r task1/baseline/requirements.txt
```

Train and evaluate from `task1/baseline`:

```bash
python train_model.py \
  --train ../data/train/train.txt \
  --dev ../data/dev/dev.txt \
  --out_dir ./trained_model \
  --model_name xlmr-base \
  --gpus 1 --epochs 25 \
  --encoder_model xlm-roberta-base \
  --batch_size 16 --lr 0.0001

python evaluate.py \
  --test ../data/dev/dev.txt \
  --out_dir ./trained_model \
  --model_name xlmr-base \
  --gpus 1 \
  --encoder_model xlm-roberta-base \
  --batch_size 16 \
  --model ./trained_model/xlmr-base/lightning_logs/version_0
```

Generated checkpoints and experiment outputs must not be committed.

## Planned Task 1 → Task 2 contract

The current import preserves the official baseline and does not yet claim an
end-to-end pipeline. The integration layer should be added outside the protected
baseline files and convert Task 1 BIO predictions into Task 2 JSON spans with:

- original document character offsets;
- labels `VAR`, `PARAM`, `LIMIT`, `CONST_DIR`, `OBJ_NAME`, and `OBJ_DIR`;
- left-closed/right-open span boundaries;
- optional confidence values;
- stable document IDs and explicit provenance (`gold` or `task1_pred`).

Task 2 experiments should report Gold Entity and Predicted Entity conditions
separately. Training-time predicted entities should use out-of-fold Task 1
predictions to avoid evaluating on memorized training examples.
