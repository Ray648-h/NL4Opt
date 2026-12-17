"""
Grammar-constrained decoding for NL4Opt Task 2.

Provides a :class:`GrammarConstrainedLogitsProcessor` that masks out every token
that cannot legally continue the current declaration prefix, and a helper that
builds one from a tokenizer + model config. It plugs straight into the existing
``TextMappingModel.generate`` via the ``logits_processor`` argument, so the copy
mechanism is untouched.

The automaton state is derived from the *token* prefix (not decoded text), which
matters because closed-set values (``minimize``, ``LESS_OR_EQUAL``, constraint
types) and ``[TIMES]`` span several subword tokens.
"""
import torch
from transformers import LogitsProcessor

from improvements.grammar_state import GrammarStateMachine


class GrammarConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(self, grammar: GrammarStateMachine, decoder_start_token_id: int, penalty: float = None):
        self.grammar = grammar
        self.decoder_start = decoder_start_token_id
        self.vocab_size = grammar.vocab_size
        self.penalty = penalty
        self._mask_cache = {}

    #: sentinel state meaning "prefix has already left the grammar" (reachable
    #: only under soft decoding, where illegal tokens are allowed at a penalty).
    DEAD = object()

    def _state_for(self, ids):
        # ids is a python list of token ids for one beam, including decoder_start.
        prefix = ids[1:] if (ids and ids[0] == self.decoder_start) else ids
        try:
            return self.grammar.state_from_prefix(prefix, self.decoder_start)
        except (ValueError, AssertionError):
            return self.DEAD

    def _disallow_mask(self, state):
        """Boolean mask of shape (vocab_size,) with True = disallow."""
        if state is self.DEAD:
            return torch.zeros(self.vocab_size, dtype=torch.bool)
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
            if self.penalty is None:
                scores[i] = scores[i].masked_fill(disallow, -float('inf'))
            else:
                scores[i] = scores[i] - disallow.float() * self.penalty
        return scores


def build_constrained_processor(tokenizer, model, penalty: float = None) -> GrammarConstrainedLogitsProcessor:
    """Build a grammar-constrained logits processor for the given model/tokenizer.

    ``penalty=None`` gives hard masking (illegal tokens -> -inf); a finite value
    gives soft decoding (illegal tokens -> logit - penalty)."""
    grammar = GrammarStateMachine(tokenizer)
    decoder_start = model.bert.config.decoder_start_token_id
    if decoder_start is None:
        decoder_start = tokenizer.eos_token_id  # BART default
    return GrammarConstrainedLogitsProcessor(grammar, decoder_start, penalty=penalty)


def is_grammar_valid(grammar: GrammarStateMachine, token_ids, decoder_start: int) -> bool:
    """True if a full generated sequence (incl. decoder_start + trailing eos) is
    accepted by the grammar *and* terminates cleanly."""
    ids = list(token_ids)
    if ids and ids[0] == decoder_start:
        ids = ids[1:]
    ok, _, state, _ = grammar.walk(ids)
    return ok and state.name == 'end'
