#!/usr/bin/env python3
"""Run a real Task 1 forward/backward/decode/save/reload GPU smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "task1" / "baseline"
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader

from utils.utils import create_model, get_reader, get_tagset


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--encoder-model", default="xlm-roberta-large")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-instances", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("Task 1 smoke requires a real CUDA device")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tags = get_tagset("conll")
    train_data = get_reader(
        file_path=args.train, target_vocab=tags, encoder_model=args.encoder_model,
        max_instances=args.max_instances, max_length=args.max_length,
    )
    dev_data = get_reader(
        file_path=args.dev, target_vocab=tags, encoder_model=args.encoder_model,
        max_instances=args.max_instances, max_length=args.max_length,
    )
    model = create_model(
        train_data=train_data, dev_data=dev_data, tag_to_id=tags,
        batch_size=args.batch_size, stage="fit", lr=args.lr,
        encoder_model=args.encoder_model, num_gpus=1,
    ).to(args.device)
    loader = DataLoader(
        train_data, batch_size=args.batch_size, collate_fn=model.collate_batch,
        shuffle=False, drop_last=False,
    )
    batch = next(iter(loader))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    result = model.perform_forward_step(tuple(
        value.to(args.device) if isinstance(value, torch.Tensor) else value for value in batch
    ))
    loss = result["loss"]
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite CRF loss: {loss.item()}")
    loss.backward()
    gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    model.eval()
    with torch.no_grad():
        predictions = [list(row) for row in model.predict_tags(batch, device=args.device)]
    checkpoint = output / "task1_smoke_state.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "encoder_model": args.encoder_model,
            "tag_to_id": tags,
            "seed": args.seed,
        },
        checkpoint,
    )
    reloaded = create_model(
        train_data=train_data, dev_data=dev_data, tag_to_id=tags,
        batch_size=args.batch_size, stage="fit", lr=args.lr,
        encoder_model=args.encoder_model, num_gpus=1,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    incompatible = reloaded.load_state_dict(payload["state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict reload failed: {incompatible}")

    report = {
        "status": "passed",
        "encoder_model": args.encoder_model,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "seed": args.seed,
        "train_instances_loaded": len(train_data),
        "dev_instances_loaded": len(dev_data),
        "batch_size": len(predictions),
        "loss": float(loss.item()),
        "gradient_norm_before_clip": gradient_norm,
        "optimizer_step_completed": True,
        "viterbi_sequences": len(predictions),
        "viterbi_token_counts": [len(row) for row in predictions],
        "span_metrics_after_forward": result["results"],
        "elapsed_seconds": elapsed,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "strict_reload_succeeded": True,
    }
    (output / "smoke_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
