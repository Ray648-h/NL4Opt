"""Single-GPU Lightning 1.9 entry for the official NER module."""
import json
import sys
import subprocess
from pathlib import Path
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task1/baseline"))
from utils.utils import get_reader, get_tagset, create_model


class SplitMetrics(pl.Callback):
    def on_validation_start(self, trainer, model):
        model.span_f1.reset()


def main():
    out = Path("experiments/phase10/ner_cloud")
    smoke = json.loads(Path("experiments/phase10/task1_smoke/smoke_report.json").read_text())
    assert smoke["strict_reload_succeeded"] and torch.cuda.is_available()
    pl.seed_everything(42)
    tags = get_tagset("conll")
    train, dev = [get_reader(f"task1/data/{s}/{s}.txt", target_vocab=tags,
                             max_length=-1) for s in ("train", "dev")]
    assert (len(train), len(dev)) == (713, 99)
    assert max(len(x[0]) for ds in (train, dev) for x in ds) <= 512
    config = dict(batch_size=16, lr=1e-5, dropout_rate=0.1, encoder_model="xlm-roberta-large")
    model = create_model(train, dev, tags, **config)
    out.mkdir(parents=True, exist_ok=True)
    train.tokenizer.save_pretrained(out / "tokenizer")
    model.encoder.config.save_pretrained(out / "encoder")
    (out / "run.json").write_text(json.dumps(dict(**config, seed=42, epochs=25,
        effective_batch=16, tags=tags, scheduler_steps=model.total_steps,
        warmup=model.warmup_steps, commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()), indent=2))
    ck = ModelCheckpoint(dirpath=out/"checkpoints", monitor="val_loss", mode="min",
                         filename="best-{epoch}", save_last=True, save_weights_only=False)
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=25,
        logger=pl.loggers.CSVLogger(str(out), name="metrics"),
        callbacks=[SplitMetrics(), ck, EarlyStopping("val_loss", patience=5, min_delta=.001)],
        enable_progress_bar=False, log_every_n_steps=10, deterministic=True)
    last = out/"checkpoints/last.ckpt"
    trainer.fit(model, ckpt_path=str(last) if last.exists() else None)
    (out/"best.txt").write_text(ck.best_model_path)


if __name__ == "__main__":
    main()
