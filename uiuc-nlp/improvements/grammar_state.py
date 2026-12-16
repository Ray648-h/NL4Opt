"""
Token-level grammar state machine for NL4Opt Task 2 declaration format.

The gold target sequence has the shape
    [decoder_start] <s> <DECLARATION> ... </DECLARATION> (<DECLARATION> ... </DECLARATION>)* <eos>
where each declaration is a linear sequence of:
  - structural tags (single special tokens),
  - closed-set values (subword sequences, e.g. `` minimize `` / `` LESS_OR_EQUAL ``),
  - free-text fields (VAR names, PARAM numbers, OBJ_NAME, LIMIT, CONST_DIR).

Closed-set sequences are derived with the *same* function the training data uses
(``utils.token2sub_tokens``) and with the *same* surrounding spaces that
``utils.format_typed_mention`` inserts, so the state machine accepts exactly the
gold token sequences.
"""
from dataclasses import dataclass, field
from typing import Tuple, Dict, List, Optional, FrozenSet

from constants import (
    START_OF_TEMPLATE, END_OF_TEMPLATE,
    START_OF_VAR, END_OF_VAR,
    START_OF_PARAM, END_OF_PARAM,
    START_OF_LIMIT, END_OF_LIMIT,
    START_OF_OBJ_DIR, END_OF_OBJ_DIR,
    START_OF_OBJ_NAME, END_OF_OBJ_NAME,
    START_OF_CONST_DIR, END_OF_CONST_DIR,
    START_OF_CONST_TYPE, END_OF_CONST_TYPE,
    START_OF_OPERATOR, END_OF_OPERATOR,
    OBJ_DIR_MINIMIZE, OBJ_DIR_MAXIMIZE,
    TYPE_UPPER_BOUND, TYPE_LOWER_BOUND,
    TYPE_SUM_CONST, TYPE_LINEAR_CONST,
    TYPE_RATIO_CONST, TYPE_XBY_CONST, TYPE_XY_CONST,
    SPECIAL_TOKENS, ONE_TOKEN,
)
from parsing_utils.constants import LT, GT
from utils import token2sub_tokens


@dataclass(frozen=True)
class GState:
    """A single state of the grammar automaton."""
    name: str = 'bos'
    # number of tokens already matched inside a fixed subword sequence (trie states)
    matched: Tuple[int, ...] = ()
    # resolved constraint type (set when a `[TYPE]` sequence completes)
    const_type: str = ''
    # number of fully completed declarations (gates the final <eos>)
    n_decls: int = 0


class GrammarStateMachine:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.vocab_size = len(tokenizer)

        def one(s):
            ids = token2sub_tokens(tokenizer, s)
            assert len(ids) == 1, f"expected single token for {s!r}, got {ids}"
            return ids[0]

        def seq(s):
            return tuple(token2sub_tokens(tokenizer, s))

        # --- structural tags (all single special tokens) ---
        self.t_decl_s = one(START_OF_TEMPLATE)
        self.t_decl_e = one(END_OF_TEMPLATE)
        self.t_var_s = one(START_OF_VAR)
        self.t_var_e = one(END_OF_VAR)
        self.t_param_s = one(START_OF_PARAM)
        self.t_param_e = one(END_OF_PARAM)
        self.t_limit_s = one(START_OF_LIMIT)
        self.t_limit_e = one(END_OF_LIMIT)
        self.t_objdir_s = one(START_OF_OBJ_DIR)
        self.t_objdir_e = one(END_OF_OBJ_DIR)
        self.t_objname_s = one(START_OF_OBJ_NAME)
        self.t_objname_e = one(END_OF_OBJ_NAME)
        self.t_constdir_s = one(START_OF_CONST_DIR)
        self.t_constdir_e = one(END_OF_CONST_DIR)
        self.t_consttype_s = one(START_OF_CONST_TYPE)
        self.t_consttype_e = one(END_OF_CONST_TYPE)
        self.t_operator_s = one(START_OF_OPERATOR)
        self.t_operator_e = one(END_OF_OPERATOR)

        self.t_bos = tokenizer.bos_token_id
        self.t_eos = tokenizer.eos_token_id
        self.t_pad = tokenizer.pad_token_id

        # --- closed-set value sequences (surrounding spaces as in format_typed_mention) ---
        self.objdir_seqs = {
            OBJ_DIR_MINIMIZE: seq(f" {OBJ_DIR_MINIMIZE} "),
            OBJ_DIR_MAXIMIZE: seq(f" {OBJ_DIR_MAXIMIZE} "),
        }
        self.operator_seqs = {
            LT: seq(f" {LT} "),
            GT: seq(f" {GT} "),
        }
        self.consttype_seqs = {
            TYPE_UPPER_BOUND: seq(f" {TYPE_UPPER_BOUND} "),
            TYPE_LOWER_BOUND: seq(f" {TYPE_LOWER_BOUND} "),
            TYPE_SUM_CONST: seq(f" {TYPE_SUM_CONST} "),
            TYPE_LINEAR_CONST: seq(f" {TYPE_LINEAR_CONST} "),
            TYPE_RATIO_CONST: seq(f" {TYPE_RATIO_CONST} "),
            TYPE_XBY_CONST: seq(f" {TYPE_XBY_CONST} "),
            TYPE_XY_CONST: seq(f" {TYPE_XY_CONST} "),
        }
        self.seq_is = seq(" [is] ")
        self.seq_for = seq(" [for] ")
        self.seq_times = seq(" [TIMES] ")

        # --- free-text fields: name -> (closer token id, post state name) ---
        self.free_states = {
            'obj_name': (self.t_objname_e, 'obj_is'),
            'obj_term_var': (self.t_var_e, 'obj_term_times'),
            'obj_term_param': (self.t_param_e, 'obj_term_or_end'),
            'const_dir': (self.t_constdir_e, 'const_operator_open'),
            'const_limit': (self.t_limit_e, 'const_type_open'),
            'tail_var': (self.t_var_e, 'const_end'),
            'tail_linear_var': (self.t_var_e, 'tail_linear_times'),
            'tail_linear_param': (self.t_param_e, 'tail_linear_or_end'),
            'tail_xby_var1': (self.t_var_e, 'tail_xby_times'),
            'tail_xby_param': (self.t_param_e, 'tail_xby_is'),
            'tail_xby_var2': (self.t_var_e, 'const_end'),
            'tail_xy_var1': (self.t_var_e, 'tail_xy_is'),
            'tail_xy_var2': (self.t_var_e, 'const_end'),
        }

        # --- single-token states: name -> (token id, post state name) ---
        self.single_states = {
            'bos': (self.t_bos, 'decl_start'),
            'obj_dir_close': (self.t_objdir_e, 'obj_name_open'),
            'obj_name_open': (self.t_objname_s, 'obj_name'),
            'obj_term_param_open': (self.t_param_s, 'obj_term_param'),
            'const_operator_open': (self.t_operator_s, 'operator'),
            'const_operator_close': (self.t_operator_e, 'const_limit_or_type'),
            'const_type_open': (self.t_consttype_s, 'const_type'),
            'tail_var_open': (self.t_var_s, 'tail_var'),
            'tail_linear_param_open': (self.t_param_s, 'tail_linear_param'),
            'tail_xby_var1_open': (self.t_var_s, 'tail_xby_var1'),
            'tail_xby_param_open': (self.t_param_s, 'tail_xby_param'),
            'tail_xby_var2_open': (self.t_var_s, 'tail_xby_var2'),
            'tail_xy_var1_open': (self.t_var_s, 'tail_xy_var1'),
            'tail_xy_var2_open': (self.t_var_s, 'tail_xy_var2'),
        }

        # --- fixed subword-sequence (trie) states ---
        # name -> (dict of sequences keyed by label (None for a single sequence), post state name)
        # `post` is None for 'const_type': its continuation depends on the resolved type.
        self.trie_states = {
            'obj_dir': (self.objdir_seqs, 'obj_dir_close'),
            'operator': (self.operator_seqs, 'const_operator_close'),
            'const_type': (self.consttype_seqs, None),
            'obj_is': ({None: self.seq_is}, 'obj_term_or_end'),
            'obj_term_times': ({None: self.seq_times}, 'obj_term_param_open'),
            'tail_for': ({None: self.seq_for}, 'tail_var_open'),
            'tail_linear_is': ({None: self.seq_is}, 'tail_linear_or_end'),
            'tail_linear_times': ({None: self.seq_times}, 'tail_linear_param_open'),
            'tail_xby_times': ({None: self.seq_times}, 'tail_xby_param_open'),
            'tail_xby_is': ({None: self.seq_is}, 'tail_xby_var2_open'),
            'tail_xy_is': ({None: self.seq_is}, 'tail_xy_var2_open'),
        }

        # --- forbidden tokens inside free text (everything structural except ONE) ---
        forbidden = {self.t_bos, self.t_eos, self.t_pad}
        for s in SPECIAL_TOKENS:
            if s == ONE_TOKEN:
                continue
            for tid in token2sub_tokens(tokenizer, s):
                forbidden.add(tid)
        self.forbidden_free = frozenset(forbidden)
        self._free_cache: Dict[int, Tuple[int, ...]] = {}

    # ------------------------------------------------------------------ #
    #  public API
    # ------------------------------------------------------------------ #
    def reset(self) -> GState:
        return GState('bos')

    def free_allowed(self, closer: int) -> Tuple[int, ...]:
        if closer not in self._free_cache:
            allowed = [i for i in range(self.vocab_size)
                       if i not in self.forbidden_free or i == closer]
            self._free_cache[closer] = tuple(allowed)
        return self._free_cache[closer]

    def allowed_ids(self, st: GState) -> FrozenSet[int]:
        name = st.name
        if name == 'end':
            return frozenset([self.t_eos])
        if name == 'const_type_close':
            return frozenset([self.t_consttype_e])
        if name in self.single_states:
            return frozenset([self.single_states[name][0]])
        if name in self.free_states:
            return frozenset(self.free_allowed(self.free_states[name][0]))
        if name in self.trie_states:
            seqs, _ = self.trie_states[name]
            k = len(st.matched)
            nxt = {s[k] for s in seqs.values() if len(s) > k and s[:k] == st.matched}
            return frozenset(nxt)
        if name == 'decl_start':
            ids = [self.t_decl_s]
            if st.n_decls >= 1:
                ids.append(self.t_eos)
            return frozenset(ids)
        if name == 'decl_first':
            return frozenset([self.t_objdir_s, self.t_constdir_s])
        if name in ('obj_term_or_end', 'tail_linear_or_end', 'const_end'):
            return frozenset([self.t_decl_e]) if name == 'const_end' \
                else frozenset([self.t_var_s, self.t_decl_e])
        if name == 'const_limit_or_type':
            return frozenset([self.t_limit_s, self.t_consttype_s])
        raise ValueError(f"unknown state {name}")

    def step(self, st: GState, tok: int) -> GState:
        name = st.name
        # closing a declaration always bumps the counter
        if tok == self.t_decl_e and name in ('obj_term_or_end', 'tail_linear_or_end', 'const_end'):
            return GState('decl_start', n_decls=st.n_decls + 1)

        if name == 'end':
            return st
        if name == 'const_type_close':
            assert tok == self.t_consttype_e
            return self._tail_state(st.const_type, st.n_decls)
        if name in self.single_states:
            tid, post = self.single_states[name]
            assert tok == tid
            return GState(post, const_type=st.const_type, n_decls=st.n_decls)
        if name in self.free_states:
            closer, post = self.free_states[name]
            if tok == closer:
                return GState(post, const_type=st.const_type, n_decls=st.n_decls)
            return st  # self-loop: continue free text
        if name in self.trie_states:
            seqs, post = self.trie_states[name]
            new_matched = st.matched + (tok,)
            completed = False
            label = None
            for lab, s in seqs.items():
                if s == new_matched:
                    completed = True
                    label = lab
                    break
            if completed:
                if name == 'const_type':
                    return GState('const_type_close', const_type=label, n_decls=st.n_decls)
                return GState(post, n_decls=st.n_decls)
            return GState(name, matched=new_matched, const_type=st.const_type, n_decls=st.n_decls)
        if name == 'decl_start':
            if tok == self.t_decl_s:
                return GState('decl_first', n_decls=st.n_decls)
            if tok == self.t_eos and st.n_decls >= 1:
                return GState('end')
            raise ValueError(f"illegal token {tok} in state {name}")
        if name == 'decl_first':
            if tok == self.t_objdir_s:
                return GState('obj_dir', n_decls=st.n_decls)
            if tok == self.t_constdir_s:
                return GState('const_dir', n_decls=st.n_decls)
            raise ValueError(f"illegal token {tok} in state {name}")
        if name in ('obj_term_or_end', 'tail_linear_or_end'):
            if tok == self.t_var_s:
                return GState('obj_term_var' if name == 'obj_term_or_end' else 'tail_linear_var',
                              n_decls=st.n_decls)
            raise ValueError(f"illegal token {tok} in state {name}")
        if name == 'const_end':
            raise ValueError(f"illegal token {tok} in state {name}")
        if name == 'const_limit_or_type':
            if tok == self.t_limit_s:
                return GState('const_limit', n_decls=st.n_decls)
            if tok == self.t_consttype_s:
                return GState('const_type', n_decls=st.n_decls)
            raise ValueError(f"illegal token {tok} in state {name}")
        raise ValueError(f"unknown state {name}")

    def _tail_state(self, const_type: str, n_decls: int) -> GState:
        if const_type == TYPE_SUM_CONST:
            return GState('const_end', n_decls=n_decls)
        if const_type in (TYPE_UPPER_BOUND, TYPE_LOWER_BOUND, TYPE_RATIO_CONST):
            return GState('tail_for', n_decls=n_decls)
        if const_type == TYPE_LINEAR_CONST:
            return GState('tail_linear_is', n_decls=n_decls)
        if const_type == TYPE_XBY_CONST:
            return GState('tail_xby_var1_open', n_decls=n_decls)
        if const_type == TYPE_XY_CONST:
            return GState('tail_xy_var1_open', n_decls=n_decls)
        raise ValueError(f"unknown constraint type {const_type}")

    # ------------------------------------------------------------------ #
    #  helpers for validation / decoding
    # ------------------------------------------------------------------ #
    def state_from_prefix(self, prefix: List[int], decoder_start: int) -> GState:
        """Run the automaton over `prefix` (already excluding decoder_start)."""
        st = self.reset()
        for tok in prefix:
            st = self.step(st, tok)
        return st

    def walk(self, seq: List[int]):
        """Validate a full semantic sequence. Returns (ok, index_of_first_error, state, bad_tok)."""
        st = self.reset()
        for i, tok in enumerate(seq):
            if tok not in self.allowed_ids(st):
                return False, i, st, tok
            st = self.step(st, tok)
        return True, len(seq), st, None
