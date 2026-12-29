"""Phase 8 adapters for official NL4Opt data and Task 2 integration."""

from .official_data import OfficialExample, iter_official_examples
from .task2_adapter import adapt_candidate_envelope, build_task2_inference_records

__all__ = ["OfficialExample", "iter_official_examples", "adapt_candidate_envelope",
           "build_task2_inference_records"]
