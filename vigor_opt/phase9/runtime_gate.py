from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Sequence


class DecodingRuntimeError(ValueError):
    pass


@dataclass(frozen=True)
class DecodingRuntimeReport:
    requested_num_beams: int
    expected_num_beams: int
    actual_num_beams: int
    requested_num_candidates: int
    num_return_sequences: int
    unique_sequences: int
    duplicate_rate: float
    decoding_method: str
    runtime_verified: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise DecodingRuntimeError(f"{name} must be a positive integer")


def _sequence_key(value: Any) -> tuple[Any, ...] | str:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return str(value)


def validate_decoding_runtime(
    requested_num_beams: int,
    actual_num_beams: int,
    expected_num_beams: int,
    *,
    num_return_sequences: int = 1,
    requested_num_candidates: int = 1,
    sequences: Sequence[Any] | None = None,
) -> DecodingRuntimeReport:
    """Reject config/call/result mismatches at the observed generation boundary."""
    for name, value in (("requested_num_beams", requested_num_beams),
                        ("actual_num_beams", actual_num_beams),
                        ("expected_num_beams", expected_num_beams),
                        ("num_return_sequences", num_return_sequences),
                        ("requested_num_candidates", requested_num_candidates)):
        _positive_int(name, value)
    if requested_num_beams != actual_num_beams:
        raise DecodingRuntimeError(
            f"requested num_beams={requested_num_beams}, but predict/generate used {actual_num_beams}"
        )
    if expected_num_beams != actual_num_beams:
        raise DecodingRuntimeError(
            f"checkpoint config num_beams={expected_num_beams}, but generate used {actual_num_beams}"
        )
    if requested_num_candidates > num_return_sequences:
        raise DecodingRuntimeError(
            f"requested {requested_num_candidates} candidates, but model returned {num_return_sequences}"
        )
    keys = [_sequence_key(item) for item in sequences] if sequences is not None else []
    unique = len(set(keys)) if keys else num_return_sequences
    duplicate_rate = 1.0 - unique / num_return_sequences
    if requested_num_candidates > unique:
        raise DecodingRuntimeError(
            f"requested {requested_num_candidates} distinct candidates, but only {unique} are unique"
        )
    method = "greedy" if actual_num_beams == 1 else "beam_search"
    return DecodingRuntimeReport(requested_num_beams, expected_num_beams, actual_num_beams,
                                 requested_num_candidates, num_return_sequences, unique,
                                 duplicate_rate, method)


def predict_with_runtime_gate(model: Any, batch: Any, tokenizer: Any, *,
                              requested_num_beams: int, requested_num_candidates: int = 1,
                              epoch: int = 1000) -> tuple[Dict[str, Any], DecodingRuntimeReport]:
    """Trace the model-level generate call without modifying upstream source."""
    original_generate = model.generate
    observed: Dict[str, Any] = {}

    def traced_generate(*args: Any, **kwargs: Any) -> Any:
        if "num_beams" in kwargs:
            observed["num_beams"] = kwargs["num_beams"]
        elif len(args) > 1:
            observed["num_beams"] = args[1]
        else:
            raise DecodingRuntimeError("generate call did not expose num_beams")
        return original_generate(*args, **kwargs)

    model.generate = traced_generate
    try:
        output = model.predict(batch, tokenizer, epoch=epoch)
    finally:
        model.generate = original_generate
    if "num_beams" not in observed:
        raise DecodingRuntimeError("predict did not call the traced generate boundary")
    sequences = output.get("decoded_ids")
    if sequences is None:
        raise DecodingRuntimeError("predict output has no decoded_ids")
    batch_size = int(batch.input_ids.shape[0])
    sequence_count = int(sequences.shape[0])
    if batch_size < 1 or sequence_count % batch_size:
        raise DecodingRuntimeError("generated sequence count is incompatible with batch size")
    per_input = sequence_count // batch_size
    report = validate_decoding_runtime(
        requested_num_beams, int(observed["num_beams"]), int(model.num_beams),
        num_return_sequences=per_input, requested_num_candidates=requested_num_candidates,
        sequences=list(sequences),
    )
    return output, report
