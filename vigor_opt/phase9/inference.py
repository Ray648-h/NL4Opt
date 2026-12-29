from __future__ import annotations

from typing import Any, Dict, Mapping

from .checkpoint_loader import OfficialModelBundle
from .runtime_gate import predict_with_runtime_gate


def build_official_batch(record: Mapping[str, Any], bundle: OfficialModelBundle) -> tuple[Any, Dict[str, Any]]:
    import torch

    required = {"problem_id", "declaration_id", "document", "prompt", "order_mapping"}
    missing = required - set(record)
    if missing:
        raise ValueError(f"inference record missing fields: {sorted(missing)}")
    tokenizer, config = bundle.tokenizer, bundle.config
    prompt_ids = tokenizer.encode(str(record["prompt"]))[1:-1]
    document_ids = tokenizer([str(record["document"])], max_length=config.max_length,
                             truncation=True)["input_ids"][0]
    pad_count = int(config.max_length) - len(prompt_ids) - len(document_ids)
    if pad_count < 0:
        raise ValueError(f"prompt + document exceeds max_length for {record['declaration_id']}")
    input_ids = prompt_ids + document_ids + [tokenizer.pad_token_id] * pad_count
    attention_mask = [1] * (len(prompt_ids) + len(document_ids)) + [0] * pad_count
    batch = bundle.batch_class(
        doc_ids=[str(record["problem_id"])],
        input_ids=torch.tensor([input_ids], dtype=torch.long, device=bundle.device),
        attention_masks=torch.tensor([attention_mask], dtype=torch.float, device=bundle.device),
        decoder_input_chunks=[[]], input_tokens=[tokenizer.decode(input_ids)],
        document=[str(record["document"])], order_mapping=[dict(record["order_mapping"])],
    )
    return batch, {"prompt_token_ids": prompt_ids, "document_token_count": len(document_ids),
                   "input_token_count": len(input_ids), "padding_token_count": pad_count}


def run_greedy_declaration(record: Mapping[str, Any], bundle: OfficialModelBundle) -> tuple[Dict[str, Any], Dict[str, Any]]:
    batch, input_diagnostics = build_official_batch(record, bundle)
    output, runtime = predict_with_runtime_gate(
        bundle.model, batch, bundle.tokenizer, requested_num_beams=1,
        requested_num_candidates=1, epoch=1000,
    )
    predicted = output["decoded_ids"][0]
    token_ids = predicted.tolist()
    decoded = bundle.tokenizer.decode(token_ids)
    # Preserve the official test_utils convention and retain the full decode for audit.
    raw_xml = decoded[4:][3:-4]
    prediction = {
        "problem_id": str(record["problem_id"]),
        "declaration_id": str(record["declaration_id"]),
        "trigger_label": str(record.get("trigger_label", "")),
        "trigger_text": str(record.get("trigger_text", "")),
        "trigger_start": int(record.get("trigger_start", 0)),
        "trigger_end": int(record.get("trigger_end", 0)),
        "rank": 0,
        "raw_xml": raw_xml,
        "mean_logprob": None,
        "token_count": len(token_ids),
        "order_mapping": dict(record["order_mapping"]),
    }
    diagnostics = {**input_diagnostics, "generated_token_ids": token_ids,
                   "full_decoded_text": decoded, "raw_xml": raw_xml,
                   "runtime": runtime.to_dict(),
                   "copy_mechanism_enabled": bundle.diagnostics["copy_mechanism_enabled"]}
    return prediction, diagnostics
