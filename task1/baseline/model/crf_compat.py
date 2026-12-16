"""Minimal AllenNLP 2.9.3-compatible CRF for the NL4Opt baseline.

This module preserves the parameter names, log-likelihood, BIO constraints and
top-1 Viterbi behavior used by ``allennlp.modules.ConditionalRandomField``.
It avoids importing AllenNLP's unrelated NLP/cloud dependency graph, whose
legacy Torch/Python pins are incompatible with RTX 4090 runtimes.

The implementation is adapted from AllenNLP 2.9.3, Apache License 2.0:
https://github.com/allenai/allennlp/blob/v2.9.3/allennlp/modules/conditional_random_field.py
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import torch


VITERBI_DECODING = Tuple[List[int], float]


def allowed_transitions(constraint_type: str, labels: Dict[int, str]) -> List[Tuple[int, int]]:
    """Return allowed tag, start and end transitions for a BIO label map."""
    if constraint_type != "BIO":
        raise ValueError(f"only BIO constraints are supported, got {constraint_type!r}")
    num_labels = len(labels)
    start_tag, end_tag = num_labels, num_labels + 1
    labels_with_boundaries = list(labels.items()) + [(start_tag, "START"), (end_tag, "END")]
    allowed: List[Tuple[int, int]] = []
    for from_index, from_label in labels_with_boundaries:
        from_tag = from_label if from_label in {"START", "END"} else from_label[0]
        from_entity = "" if from_label in {"START", "END", "O"} else from_label[1:]
        for to_index, to_label in labels_with_boundaries:
            to_tag = to_label if to_label in {"START", "END"} else to_label[0]
            to_entity = "" if to_label in {"START", "END", "O"} else to_label[1:]
            if _bio_transition_allowed(from_tag, from_entity, to_tag, to_entity):
                allowed.append((from_index, to_index))
    return allowed


def _bio_transition_allowed(from_tag: str, from_entity: str, to_tag: str, to_entity: str) -> bool:
    if to_tag == "START" or from_tag == "END":
        return False
    if from_tag == "START":
        return to_tag in {"O", "B"}
    if to_tag == "END":
        return from_tag in {"O", "B", "I"}
    return to_tag in {"O", "B"} or (
        to_tag == "I" and from_tag in {"B", "I"} and from_entity == to_entity
    )


class ConditionalRandomField(torch.nn.Module):
    """Linear-chain CRF with AllenNLP-compatible state and top-1 decoding."""

    def __init__(
        self,
        num_tags: int,
        constraints: List[Tuple[int, int]] | None = None,
        include_start_end_transitions: bool = True,
    ) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.transitions = torch.nn.Parameter(torch.empty(num_tags, num_tags))
        constraint_mask = torch.full((num_tags + 2, num_tags + 2), 1.0)
        if constraints is not None:
            constraint_mask.zero_()
            for source, destination in constraints:
                constraint_mask[source, destination] = 1.0
        self._constraint_mask = torch.nn.Parameter(constraint_mask, requires_grad=False)
        self.include_start_end_transitions = include_start_end_transitions
        if include_start_end_transitions:
            self.start_transitions = torch.nn.Parameter(torch.empty(num_tags))
            self.end_transitions = torch.nn.Parameter(torch.empty(num_tags))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.xavier_normal_(self.transitions)
        if self.include_start_end_transitions:
            torch.nn.init.normal_(self.start_transitions)
            torch.nn.init.normal_(self.end_transitions)

    def _input_likelihood(self, logits: torch.Tensor, mask: torch.BoolTensor) -> torch.Tensor:
        batch_size, sequence_length, num_tags = logits.size()
        mask = mask.transpose(0, 1).contiguous()
        logits = logits.transpose(0, 1).contiguous()
        alpha = logits[0]
        if self.include_start_end_transitions:
            alpha = alpha + self.start_transitions.view(1, num_tags)
        for index in range(1, sequence_length):
            inner = (
                alpha.view(batch_size, num_tags, 1)
                + logits[index].view(batch_size, 1, num_tags)
                + self.transitions.view(1, num_tags, num_tags)
            )
            updated = torch.logsumexp(inner, dim=1)
            alpha = torch.where(mask[index].view(batch_size, 1), updated, alpha)
        if self.include_start_end_transitions:
            alpha = alpha + self.end_transitions.view(1, num_tags)
        return torch.logsumexp(alpha, dim=1)

    def _joint_likelihood(
        self, logits: torch.Tensor, tags: torch.Tensor, mask: torch.BoolTensor
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = logits.shape
        logits = logits.transpose(0, 1).contiguous()
        tags = tags.transpose(0, 1).contiguous()
        mask = mask.transpose(0, 1).contiguous()
        score: Union[float, torch.Tensor]
        score = self.start_transitions.index_select(0, tags[0]) if self.include_start_end_transitions else 0.0
        for index in range(sequence_length - 1):
            current_tag, next_tag = tags[index], tags[index + 1]
            transition_score = self.transitions[current_tag.view(-1), next_tag.view(-1)]
            emit_score = logits[index].gather(1, current_tag.view(batch_size, 1)).squeeze(1)
            score = score + transition_score * mask[index + 1] + emit_score * mask[index]
        last_tag_index = mask.sum(0).long() - 1
        last_tags = tags.gather(0, last_tag_index.view(1, batch_size)).squeeze(0)
        if self.include_start_end_transitions:
            score = score + self.end_transitions.index_select(0, last_tags)
        last_input_score = logits[-1].gather(1, last_tags.view(-1, 1)).squeeze(1)
        return score + last_input_score * mask[-1]

    def forward(
        self, inputs: torch.Tensor, tags: torch.Tensor, mask: torch.BoolTensor | None = None
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool, device=inputs.device)
        else:
            mask = mask.to(torch.bool)
        return torch.sum(self._joint_likelihood(inputs, tags, mask) - self._input_likelihood(inputs, mask))

    def viterbi_tags(
        self, logits: torch.Tensor, mask: torch.BoolTensor | None = None, top_k: int | None = None
    ) -> Union[List[VITERBI_DECODING], List[List[VITERBI_DECODING]]]:
        if top_k not in (None, 1):
            raise ValueError("the compatibility CRF currently supports top_k=1 only")
        flatten_output = top_k is None
        if mask is None:
            mask = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
        paths: List[List[VITERBI_DECODING]] = []
        for emissions, sequence_mask in zip(logits.detach(), mask.detach()):
            emissions = emissions[sequence_mask]
            path, score = self._viterbi_one(emissions)
            paths.append([(path, float(score.item()))])
        return [row[0] for row in paths] if flatten_output else paths

    def _viterbi_one(self, emissions: torch.Tensor) -> Tuple[List[int], torch.Tensor]:
        num_tags = self.num_tags
        transition_mask = self._constraint_mask[:num_tags, :num_tags]
        transitions = self.transitions.detach().masked_fill(transition_mask == 0, -10000.0)
        score = emissions[0]
        if self.include_start_end_transitions:
            start_mask = self._constraint_mask[num_tags, :num_tags]
            score = score + self.start_transitions.detach().masked_fill(start_mask == 0, -10000.0)
        backpointers: List[torch.Tensor] = []
        for emission in emissions[1:]:
            candidates = score.view(num_tags, 1) + transitions
            score, best_previous = candidates.max(dim=0)
            score = score + emission
            backpointers.append(best_previous)
        if self.include_start_end_transitions:
            end_mask = self._constraint_mask[:num_tags, num_tags + 1]
            score = score + self.end_transitions.detach().masked_fill(end_mask == 0, -10000.0)
        best_score, best_last = score.max(dim=0)
        path = [int(best_last.item())]
        for backpointer in reversed(backpointers):
            path.append(int(backpointer[path[-1]].item()))
        path.reverse()
        return path, best_score
