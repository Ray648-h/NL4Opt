#!/usr/bin/env python3
"""Run the official Task 1 model and emit structured, label-free predictions.

The BIO-to-span conversion is adapted from MLPgroup/nl4opt-generation's
``scripts/predict_ner_spans.py`` (MIT license), with explicit offsets,
provenance, diagnostics and no copying of Gold entity spans.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List

ROOT = Path(__file__).resolve().parents[1]
TASK1_BASELINE = ROOT / "task1" / "baseline"
for path in (ROOT, TASK1_BASELINE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from e2e.bio import bio_tags_to_spans  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_examples(path: str) -> List[tuple[str, Dict[str, Any]]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            if len(raw) != 1:
                raise ValueError("each input row must contain exactly one problem")
            problem_id, content = next(iter(raw.items()))
            rows.append((str(problem_id), content))
    return rows


def _write_label_free_conll(rows: Iterable[tuple[str, Dict[str, Any]]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("-DOCSTART-\t_\t_\tO\n\n")
        for problem_id, content in rows:
            handle.write(f"# id {problem_id}\n")
            for token in content["tokens"]:
                text = str(token["text"])
                if not text.strip():
                    continue
                handle.write(f"{text}\t_\t_\tO\n")
            handle.write("\n")


def _restore_whitespace_tags(tokens: List[Dict[str, Any]], compact_tags: List[str]) -> List[str]:
    restored, compact_index = [], 0
    for token in tokens:
        if not str(token["text"]).strip():
            restored.append("O")
            continue
        if compact_index >= len(compact_tags):
            raise ValueError("Task 1 returned fewer tags than non-whitespace tokens")
        restored.append(compact_tags[compact_index])
        compact_index += 1
    if compact_index != len(compact_tags):
        raise ValueError("Task 1 returned more tags than non-whitespace tokens")
    return restored


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--generation-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    import torch
    import transformers
    import pytorch_lightning
    from torch.utils.data import DataLoader
    from utils.utils import get_reader, get_tagset, load_model

    checkpoint = Path(args.checkpoint).resolve()
    rows = _read_examples(args.generation_data)
    from model.ner_model import NERBaseAnnotator
    from pathlib import PosixPath
    with torch.serialization.safe_globals([PosixPath]):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model = NERBaseAnnotator(**payload["hyper_parameters"], stage="predict", tag_to_id=get_tagset("conll"))
    model.load_state_dict(payload["state_dict"], strict=True)
    del payload
    resolved_checkpoint = checkpoint
    model.to(args.device)
    model.eval()

    with tempfile.NamedTemporaryFile("w", suffix=".conll", encoding="utf-8", delete=False) as temporary:
        conll_path = temporary.name
    try:
        _write_label_free_conll(rows, conll_path)
        dataset = get_reader(
            file_path=conll_path,
            target_vocab=get_tagset("conll"),
            encoder_model=model.encoder_model,
            max_instances=-1,
            max_length=args.max_length,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=model.collate_batch, shuffle=False)
        predictions: List[List[str]] = []
        with torch.no_grad():
            for batch in loader:
                predictions.extend([list(tags) for tags in model.predict_tags(batch, device=args.device)])
    finally:
        Path(conll_path).unlink(missing_ok=True)

    if len(predictions) != len(rows):
        raise RuntimeError(f"problem/prediction count mismatch: {len(rows)} != {len(predictions)}")

    metadata = {
        "checkpoint": str(resolved_checkpoint),
        "checkpoint_sha256": _sha256(Path(resolved_checkpoint)),
        "encoder_model": model.encoder_model,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "pytorch_lightning": pytorch_lightning.__version__,
        "device": args.device,
        "confidence": None,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for (problem_id, content), compact_tags in zip(rows, predictions):
            tags = _restore_whitespace_tags(content["tokens"], compact_tags)
            entities, repairs = bio_tags_to_spans(content["document"], content["tokens"], tags)
            result = {
                "problem_id": problem_id,
                "document": content["document"],
                "tokens": content["tokens"],
                "bio_tags": tags,
                "entities": entities,
                "model": metadata,
                "prediction_status": "ok" if not repairs else "repaired",
                "bio_repairs": repairs,
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
