"""
Token-level grammar state machine for the Team Long (3rd-place) span+attack
declaration format (实验 1B, constrained decoding).

Span model emits one objective:
    <s> <DECLARATION> <OBJ_DIR> dir </OBJ_DIR> <OBJ_NAME> name </OBJ_NAME>
        ([is] ( <VAR> v </VAR> [TIMES] <PARAM> p </PARAM> )+)? </DECLARATION> </s>

Attack model emits one constraint:
    <s> <DECLARATION> <CONST_DIR> dir </CONST_DIR>
        <OPERATOR> op </OPERATOR> [ <LIMIT> lim </LIMIT> ]
        <CONST_TYPE> [TYPE] </CONST_TYPE> <tail> </DECLARATION> </s>

where ``op`` is the closed set {LESS_OR_EQUAL, GREATER_OR_EQUAL}, ``[TYPE]`` is
one of the 7 constraint types, and ``<tail>`` depends on the type (see
``_tail_state``). ``dir`` / ``name`` / ``v`` / ``p`` / ``lim`` are free text.

NOTE: ``<OBJ_NAME>`` / ``</OBJ_NAME>`` / ``<PARAM>`` / ``</PARAM>`` are NOT in
``SPECIAL_TOKENS`` (the teamlong authors never added them), so they tokenize to
MULTIPLE subword tokens.  All other structural tags are single added tokens.
The automaton therefore treats those four tags as fixed subword sequences
(trie states for the open tags, multi-token "closer" sequences for the close
tags), while everything else is a single token.
"""
from dataclasses import dataclass
from typing import Tuple, Dict, List, FrozenSet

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
    START_OF_VAR_TYPE, END_OF_VAR_TYPE,
    TYPE_UPPER_BOUND, TYPE_LOWER_BOUND,
    TYPE_SUM_CONST, TYPE_LINEAR_CONST,
    TYPE_RATIO_CONST, TYPE_XBY_CONST, TYPE_XY_CONST,
    TYPE_INTEGER, TYPE_BINARY, TYPE_CONTINUOUS,
    SPECIAL_TOKENS, ONE_TOKEN,
)
from utils import token2sub_tokens

# closed-set operator values used by the teamlong format (not special tokens)
LESS_OR_EQUAL = "LESS_OR_EQUAL"
GREATER_OR_EQUAL = "GREATER_OR_EQUAL"


@dataclass(frozen=True)
class GState:
    """A single state of the grammar automaton."""
    name: str = 'bos'
    # number of tokens already matched inside a fixed subword sequence (trie states)
    matched: Tuple[int, ...] = ()
    # resolved constraint type (set when a `[TYPE]` sequence completes)
    const_type: str = ''


class TeamLongGrammar:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.vocab_size = len(tokenizer)

        def one(s):
            ids = token2sub_tokens(tokenizer, s)
            assert len(ids) == 1, f"expected single token for {s!r}, got {ids}"
            return ids[0]

        def seq(s):
            return tuple(token2sub_tokens(tokenizer, s))

        # --- single-token structural tags (all in SPECIAL_TOKENS) ---
        self.t_decl_s = one(START_OF_TEMPLATE)
        self.t_decl_e = one(END_OF_TEMPLATE)
        self.t_var_s = one(START_OF_VAR)
        self.t_var_e = one(END_OF_VAR)
        self.t_limit_s = one(START_OF_LIMIT)
        self.t_limit_e = one(END_OF_LIMIT)
        self.t_objdir_s = one(START_OF_OBJ_DIR)
        self.t_objdir_e = one(END_OF_OBJ_DIR)
        self.t_constdir_s = one(START_OF_CONST_DIR)
        self.t_constdir_e = one(END_OF_CONST_DIR)
        self.t_consttype_s = one(START_OF_CONST_TYPE)
        self.t_consttype_e = one(END_OF_CONST_TYPE)
        self.t_operator_s = one(START_OF_OPERATOR)
        self.t_operator_e = one(END_OF_OPERATOR)
        self.t_vartype_s = one(START_OF_VAR_TYPE)
        self.t_vartype_e = one(END_OF_VAR_TYPE)

        # --- multi-token structural tags (NOT in SPECIAL_TOKENS) ---
        self.objname_s = seq(START_OF_OBJ_NAME)   # <OBJ_NAME>
        self.objname_e = seq(END_OF_OBJ_NAME)     # </OBJ_NAME>
        self.param_s = seq(START_OF_PARAM)        # <PARAM>
        self.param_e = seq(END_OF_PARAM)          # </PARAM>

        self.t_bos = tokenizer.bos_token_id
        self.t_eos = tokenizer.eos_token_id
        self.t_pad = tokenizer.pad_token_id

        # --- closed-set value sequences (same surrounding spaces as format_typed_mention) ---
        self.operator_seqs = {
            LESS_OR_EQUAL: seq(f" {LESS_OR_EQUAL} "),
            GREATER_OR_EQUAL: seq(f" {GREATER_OR_EQUAL} "),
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
        self.vartype_seqs = {
            TYPE_INTEGER: seq(f" {TYPE_INTEGER} "),
            TYPE_BINARY: seq(f" {TYPE_BINARY} "),
            TYPE_CONTINUOUS: seq(f" {TYPE_CONTINUOUS} "),
        }
        self.seq_is = seq(" [is] ")
        self.seq_for = seq(" [for] ")
        self.seq_times = seq(" [TIMES] ")

        # --- free-text fields: name -> (closer token sequence, post state name) ---
        self.free_states = {
            'obj_dir': ((self.t_objdir_e,), 'obj_name_open'),
            'vardecl_var': ((self.t_var_e,), 'vardecl_type_open'),
            'obj_name': (self.objname_e, 'obj_name_end'),
            'obj_term_var': ((self.t_var_e,), 'obj_term_times'),
            'obj_term_param': (self.param_e, 'obj_term_or_end'),
            'const_dir': ((self.t_constdir_e,), 'const_operator_open'),
            'const_limit': ((self.t_limit_e,), 'const_type_open'),
            'tail_var': ((self.t_var_e,), 'const_end'),
            'tail_linear_var': ((self.t_var_e,), 'tail_linear_times'),
            'tail_linear_param': (self.param_e, 'tail_linear_or_end'),
            'tail_xby_var1': ((self.t_var_e,), 'tail_xby_times'),
            'tail_xby_param': (self.param_e, 'tail_xby_is'),
            'tail_xby_var2': ((self.t_var_e,), 'const_end'),
            'tail_xy_var1': ((self.t_var_e,), 'tail_xy_is'),
            'tail_xy_var2': ((self.t_var_e,), 'const_end'),
        }

        # --- single-token states: name -> (token id, post state name) ---
        self.single_states = {
            'bos': (self.t_bos, 'decl_start'),
            'decl_start': (self.t_decl_s, 'decl_first'),
            'const_operator_open': (self.t_operator_s, 'operator'),
            'const_operator_close': (self.t_operator_e, 'const_limit_or_type'),
            'const_type_open': (self.t_consttype_s, 'const_type'),
            'tail_var_open': (self.t_var_s, 'tail_var'),
            'tail_xby_var1_open': (self.t_var_s, 'tail_xby_var1'),
            'tail_xby_var2_open': (self.t_var_s, 'tail_xby_var2'),
            'tail_xy_var1_open': (self.t_var_s, 'tail_xy_var1'),
            'tail_xy_var2_open': (self.t_var_s, 'tail_xy_var2'),
            'vardecl_type_open': (self.t_vartype_s, 'vardecl_type'),
        }

        # --- fixed subword-sequence (trie) states ---
        self.trie_states = {
            'obj_name_open': ({None: self.objname_s}, 'obj_name'),
            'obj_term_param_open': ({None: self.param_s}, 'obj_term_param'),
            'tail_linear_param_open': ({None: self.param_s}, 'tail_linear_param'),
            'tail_xby_param_open': ({None: self.param_s}, 'tail_xby_param'),
            'operator': (self.operator_seqs, 'const_operator_close'),
            'const_type': (self.consttype_seqs, None),
            'vardecl_type': (self.vartype_seqs, None),
            'obj_is': ({None: self.seq_is}, 'obj_term_or_end'),
            'obj_term_times': ({None: self.seq_times}, 'obj_term_param_open'),
            'tail_for': ({None: self.seq_for}, 'tail_var_open'),
            'tail_linear_is': ({None: self.seq_is}, 'tail_linear_or_end'),
            'tail_linear_times': ({None: self.seq_times}, 'tail_linear_param_open'),
            'tail_xby_times': ({None: self.seq_times}, 'tail_xby_param_open'),
            'tail_xby_is': ({None: self.seq_is}, 'tail_xby_var2_open'),
            'tail_xy_is': ({None: self.seq_is}, 'tail_xy_var2_open'),
        }

        # --- branch states: name -> [(token, next GState)] ---
        # Used where a state proceeds via a single token OR begins a trie sequence
        # (entered with its first token already matched).
        self.branch_states = {
            'obj_name_end': [
                (self.t_decl_e, GState('decl_end')),
                (self.seq_is[0], GState('obj_is', matched=(self.seq_is[0],))),
            ],
            'tail_linear_end': [
                (self.t_decl_e, GState('decl_end')),
                (self.seq_is[0], GState('tail_linear_is', matched=(self.seq_is[0],))),
            ],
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

    def free_allowed(self, closer_first: int) -> Tuple[int, ...]:
        if closer_first not in self._free_cache:
            allowed = [i for i in range(self.vocab_size)
                       if i not in self.forbidden_free or i == closer_first]
            self._free_cache[closer_first] = tuple(allowed)
        return self._free_cache[closer_first]

    def allowed_ids(self, st: GState) -> FrozenSet[int]:
        name = st.name
        if name in ('end', 'decl_end'):
            return frozenset([self.t_eos])
        if name == 'const_type_close':
            return frozenset([self.t_consttype_e])
        if name == 'vardecl_type_close':
            return frozenset([self.t_vartype_e])
        if name == 'vardecl_end':
            return frozenset([self.t_decl_e])
        if name.startswith('close:'):
            closer_seq = self.free_states[name[6:]][0]
            return frozenset([closer_seq[len(st.matched)]])
        if name in self.single_states:
            return frozenset([self.single_states[name][0]])
        if name in self.branch_states:
            return frozenset(tok for tok, _ in self.branch_states[name])
        if name in self.free_states:
            return frozenset(self.free_allowed(self.free_states[name][0][0]))
        if name in self.trie_states:
            seqs, _ = self.trie_states[name]
            k = len(st.matched)
            nxt = {s[k] for s in seqs.values() if len(s) > k and s[:k] == st.matched}
            return frozenset(nxt)
        if name == 'decl_first':
            return frozenset([self.t_objdir_s, self.t_constdir_s, self.t_var_s])
        if name in ('obj_term_or_end', 'tail_linear_or_end'):
            return frozenset([self.t_var_s, self.t_decl_e])
        if name == 'const_end':
            return frozenset([self.t_decl_e])
        if name == 'const_limit_or_type':
            return frozenset([self.t_limit_s, self.t_consttype_s])
        raise ValueError(f"unknown state {name}")

    def step(self, st: GState, tok: int) -> GState:
        name = st.name
        # closing the single declaration (free-text term loop done)
        if tok == self.t_decl_e and name in ('obj_term_or_end', 'tail_linear_or_end', 'const_end', 'vardecl_end'):
            return GState('decl_end')

        if name == 'end':
            return st
        if name == 'decl_end':
            assert tok == self.t_eos, f"expected eos in decl_end, got {tok}"
            return GState('end')
        if name == 'const_type_close':
            assert tok == self.t_consttype_e
            return self._tail_state(st.const_type)
        if name == 'vardecl_type_close':
            assert tok == self.t_vartype_e
            return GState('vardecl_end')
        if name.startswith('close:'):
            closer_seq, post = self.free_states[name[6:]]
            new_matched = st.matched + (tok,)
            if new_matched == closer_seq:
                return GState(post, const_type=st.const_type)
            return GState(name, matched=new_matched, const_type=st.const_type)
        if name in self.single_states:
            tid, post = self.single_states[name]
            assert tok == tid, f"expected {tid} in state {name}, got {tok}"
            return GState(post, const_type=st.const_type)
        if name in self.branch_states:
            for cand, nxt in self.branch_states[name]:
                if tok == cand:
                    return GState(nxt.name, matched=nxt.matched, const_type=st.const_type)
            raise ValueError(f"illegal token {tok} in branch state {name}")
        if name in self.free_states:
            closer_seq, post = self.free_states[name]
            if tok == closer_seq[0]:
                if len(closer_seq) == 1:
                    return GState(post, const_type=st.const_type)
                return GState(f'close:{name}', matched=(tok,), const_type=st.const_type)
            return st  # self-loop: continue free text
        if name in self.trie_states:
            seqs, post = self.trie_states[name]
            new_matched = st.matched + (tok,)
            completed = False
            matched_lab = None
            for lab, s in seqs.items():
                if s == new_matched:
                    completed = True
                    matched_lab = lab
                    break
            if completed:
                if name == 'const_type':
                    return GState('const_type_close', const_type=matched_lab)
                if name == 'vardecl_type':
                    return GState('vardecl_type_close')
                return GState(post)
            return GState(name, matched=new_matched, const_type=st.const_type)
        if name == 'decl_first':
            if tok == self.t_objdir_s:
                return GState('obj_dir')
            if tok == self.t_constdir_s:
                return GState('const_dir')
            if tok == self.t_var_s:
                return GState('vardecl_var')
            raise ValueError(f"illegal token {tok} in decl_first")
        if name in ('obj_term_or_end', 'tail_linear_or_end'):
            if tok == self.t_var_s:
                return GState('obj_term_var' if name == 'obj_term_or_end' else 'tail_linear_var')
            raise ValueError(f"illegal token {tok} in state {name}")
        if name == 'const_limit_or_type':
            if tok == self.t_limit_s:
                return GState('const_limit')
            if tok == self.t_consttype_s:
                return GState('const_type')
            raise ValueError(f"illegal token {tok} in state {name}")
        raise ValueError(f"unknown state {name}")

    def _tail_state(self, const_type: str) -> GState:
        if const_type == TYPE_SUM_CONST:
            return GState('const_end')
        if const_type in (TYPE_UPPER_BOUND, TYPE_LOWER_BOUND, TYPE_RATIO_CONST):
            return GState('tail_for')
        if const_type == TYPE_LINEAR_CONST:
            return GState('tail_linear_end')
        if const_type == TYPE_XBY_CONST:
            return GState('tail_xby_var1_open')
        if const_type == TYPE_XY_CONST:
            return GState('tail_xy_var1_open')
        raise ValueError(f"unknown constraint type {const_type}")

    # ------------------------------------------------------------------ #
    #  helpers for validation / decoding
    # ------------------------------------------------------------------ #
    def state_from_prefix(self, prefix: List[int]) -> GState:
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
