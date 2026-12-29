from __future__ import annotations

import hashlib
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping


class CheckpointStructureError(ValueError):
    pass


class CheckpointCompatibilityError(RuntimeError):
    pass


REQUIRED_CHECKPOINT_KEYS = frozenset({"model", "config", "vocabs"})


@dataclass
class OfficialModelBundle:
    model: Any
    tokenizer: Any
    config: Any
    vocabs: Mapping[str, Any]
    batch_class: Any
    device: Any
    diagnostics: Dict[str, Any]


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_file_manifest(path: str | Path) -> Dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        return {"path": str(target), "status": "missing", "size_bytes": None, "sha256": None}
    return {"path": str(target.resolve()), "status": "present", "size_bytes": target.stat().st_size,
            "sha256": sha256_file(target)}


def validate_checkpoint_structure(checkpoint: Any) -> Mapping[str, Any]:
    if not isinstance(checkpoint, Mapping):
        raise CheckpointStructureError("checkpoint must be a mapping")
    missing = REQUIRED_CHECKPOINT_KEYS - set(checkpoint)
    if missing:
        raise CheckpointStructureError(f"checkpoint missing required keys: {sorted(missing)}")
    if not isinstance(checkpoint["model"], Mapping):
        raise CheckpointStructureError("checkpoint['model'] must be a state-dict mapping")
    if not isinstance(checkpoint["config"], Mapping):
        raise CheckpointStructureError("checkpoint['config'] must be a mapping")
    if not isinstance(checkpoint["vocabs"], Mapping):
        raise CheckpointStructureError("checkpoint['vocabs'] must be a mapping")
    return checkpoint


def _shape(value: Any) -> tuple[int, ...] | None:
    shape = getattr(value, "shape", None)
    return tuple(int(x) for x in shape) if shape is not None else None


def state_dict_diagnostics(model: Any, state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    shape_mismatches = []
    for name in sorted(set(expected).intersection(state_dict)):
        expected_shape, actual_shape = _shape(expected[name]), _shape(state_dict[name])
        if expected_shape != actual_shape:
            shape_mismatches.append({"name": name, "expected": expected_shape, "actual": actual_shape})
    return {"missing_keys": missing, "unexpected_keys": unexpected,
            "shape_mismatches": shape_mismatches,
            "expected_parameter_tensors": len(expected), "checkpoint_parameter_tensors": len(state_dict)}


def strict_load_state_dict(model: Any, state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    diagnostics = state_dict_diagnostics(model, state_dict)
    if diagnostics["missing_keys"] or diagnostics["unexpected_keys"] or diagnostics["shape_mismatches"]:
        raise CheckpointCompatibilityError(f"strict state-dict preflight failed: {diagnostics}")
    try:
        result = model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise CheckpointCompatibilityError(f"strict state-dict load failed: {exc}") from exc
    post_missing = list(getattr(result, "missing_keys", []))
    post_unexpected = list(getattr(result, "unexpected_keys", []))
    if post_missing or post_unexpected:
        raise CheckpointCompatibilityError(
            f"strict loader reported missing={post_missing}, unexpected={post_unexpected}"
        )
    diagnostics["strict_load_succeeded"] = True
    return diagnostics


def _assert_import_namespace_available(official_dir: Path) -> None:
    for name in ("config", "constants", "data", "generation_bart", "model", "utils"):
        module = sys.modules.get(name)
        raw_module_file = getattr(module, "__file__", None) if module else None
        module_file = Path(raw_module_file).resolve() if raw_module_file else None
        if module_file and official_dir not in module_file.parents:
            raise CheckpointCompatibilityError(
                f"Python module name collision for {name}: already loaded from {module_file}; use a fresh process"
            )


def load_official_checkpoint(checkpoint_path: str | Path, official_dir: str | Path, *,
                             device: str = "cpu", trust_checkpoint_pickle: bool = False) -> OfficialModelBundle:
    """Build the upstream model and perform an audited strict load.

    PyTorch checkpoints may contain pickle. The caller must explicitly confirm the
    artifact is trusted; this function never falls back to strict=False.
    """
    checkpoint_target = Path(checkpoint_path)
    if not checkpoint_target.is_file():
        raise FileNotFoundError(f"Task 2 checkpoint not found: {checkpoint_target}")
    if not trust_checkpoint_pickle:
        raise PermissionError("refusing to deserialize checkpoint without trust_checkpoint_pickle=True")
    official = Path(official_dir).resolve()
    required_files = [official / name for name in ("config.py", "constants.py", "data.py", "model.py")]
    missing_files = [str(path) for path in required_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"official source directory is incomplete: {missing_files}")

    _assert_import_namespace_available(official)
    sys.path.insert(0, str(official))
    try:
        import torch
        import transformers
        from transformers import AutoTokenizer

        Config = importlib.import_module("config").Config
        special_tokens = list(importlib.import_module("constants").SPECIAL_TOKENS)
        Batch = importlib.import_module("data").Batch
        TextMappingModel = importlib.import_module("model").TextMappingModel

        try:
            checkpoint = torch.load(checkpoint_target, map_location=device, weights_only=False)
        except TypeError:  # Older PyTorch does not expose weights_only.
            checkpoint = torch.load(checkpoint_target, map_location=device)
        checkpoint = validate_checkpoint_structure(checkpoint)
        config = Config.from_dict(dict(checkpoint["config"]))
        tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, cache_dir=config.bert_cache_dir)
        base_vocab_size = len(tokenizer)
        added_tokens = tokenizer.add_tokens(special_tokens)
        special_token_ids = {token: int(tokenizer.convert_tokens_to_ids(token)) for token in special_tokens}

        model = TextMappingModel(config, checkpoint["vocabs"])
        model.load_bert(config.bert_model_name, cache_dir=config.bert_cache_dir, tokenizer=tokenizer)
        model.bert.resize_token_embeddings(len(tokenizer))
        strict_diagnostics = strict_load_state_dict(model, checkpoint["model"])
        resolved_device = torch.device(device)
        model.to(resolved_device)
        model.eval()

        input_embeddings = model.bert.get_input_embeddings().weight
        output_layer = model.bert.get_output_embeddings()
        output_embedding_size = int(output_layer.weight.shape[0]) if output_layer is not None else None
        token_hash = hashlib.sha256("\n".join(special_tokens).encode("utf-8")).hexdigest()
        diagnostics = {
            **checkpoint_file_manifest(checkpoint_target),
            "official_dir": str(official),
            "runtime_python_version": sys.version.split()[0],
            "runtime_torch_version": torch.__version__,
            "runtime_transformers_version": transformers.__version__,
            "runtime_device": str(resolved_device),
            "checkpoint_keys": sorted(checkpoint),
            "backbone": config.bert_model_name,
            "base_tokenizer_size": base_vocab_size,
            "tokenizer_size": len(tokenizer),
            "added_token_count": added_tokens,
            "special_tokens": special_tokens,
            "special_token_ids": special_token_ids,
            "special_tokens_sha256": token_hash,
            "input_embedding_size": int(input_embeddings.shape[0]),
            "output_embedding_size": output_embedding_size,
            "copy_mechanism_enabled": bool(getattr(config, "use_copy", False)),
            "per_declaration": bool(getattr(config, "per_declaration", False)),
            "prompt_enabled_in_config": bool(getattr(config, "use_prompt", False)),
            "max_length": int(config.max_length),
            "max_position_embeddings": int(config.max_position_embeddings),
            "configured_num_beams": int(config.num_beams),
            "state_dict": strict_diagnostics,
        }
        if diagnostics["input_embedding_size"] != len(tokenizer):
            raise CheckpointCompatibilityError("input embedding size does not match tokenizer size")
        if output_embedding_size is not None and output_embedding_size != len(tokenizer):
            raise CheckpointCompatibilityError("output embedding size does not match tokenizer size")
        return OfficialModelBundle(model, tokenizer, config, checkpoint["vocabs"], Batch,
                                   resolved_device, diagnostics)
    finally:
        if sys.path and sys.path[0] == str(official):
            sys.path.pop(0)
