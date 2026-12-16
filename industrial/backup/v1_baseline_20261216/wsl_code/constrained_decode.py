"""
Grammar-constrained decoding for the Team Long (3rd-place) span+attack models.

Provides a :class:`GrammarConstrainedLogitsProcessor` that masks out every token
that cannot legally continue the current declaration prefix, and helpers that
build one for the span and attack models. It plugs into the existing
``TextMappingModel_span/attack.generate`` via the ``logits_processor`` argument,
so the copy mechanism is untouched.

The automaton state is derived from the *token* prefix (not decoded text), which
matters because closed-set values (``LESS_OR_EQUAL``, constraint types, ``[is]``,
``[for]``, ``[TIMES]``) span several subword tokens.
"""
import torch
from transformers import LogitsProcessor

from grammar_state import TeamLongGrammar


class GrammarConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(self, grammar: TeamLongGrammar, decoder_start_token_id: int):
        self.grammar = grammar
        self.decoder_start = decoder_start_token_id
        self.vocab_size = grammar.vocab_size
        self._mask_cache = {}

    def _state_for(self, ids):
        # ids is a python list of token ids for one beam, including decoder_start.
        prefix = ids[1:] if (ids and ids[0] == self.decoder_start) else ids
        return self.grammar.state_from_prefix(prefix)

    def _disallow_mask(self, state):
        """Boolean mask of shape (vocab_size,) with True = disallow."""
        if state not in self._mask_cache:
            allowed = self.grammar.allowed_ids(state)
            m = torch.ones(self.vocab_size, dtype=torch.bool)
            for t in allowed:
                m[t] = False
            self._mask_cache[state] = m
        return self._mask_cache[state]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for i in range(input_ids.shape[0]):
            state = self._state_for(input_ids[i].tolist())
            disallow = self._disallow_mask(state).to(scores.device)
            scores[i] = scores[i].masked_fill(disallow, -float('inf'))
        return scores


def build_processor(tokenizer, model) -> GrammarConstrainedLogitsProcessor:
    """Build a grammar-constrained logits processor for the given model/tokenizer."""
    grammar = TeamLongGrammar(tokenizer)
    decoder_start = model.bert.config.decoder_start_token_id
    if decoder_start is None:
        decoder_start = tokenizer.eos_token_id  # BART default
    return GrammarConstrainedLogitsProcessor(grammar, decoder_start)


def is_grammar_valid(grammar: TeamLongGrammar, token_ids, decoder_start: int) -> bool:
    """True if a full generated sequence (incl. decoder_start + trailing eos) is
    accepted by the grammar *and* terminates cleanly."""
    ids = list(token_ids)
    if ids and ids[0] == decoder_start:
        ids = ids[1:]
    ok, _, state, _ = grammar.walk(ids)
    return ok and state.name == 'end'
