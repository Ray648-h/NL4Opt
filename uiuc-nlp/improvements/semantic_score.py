"""
Input-output semantic-consistency scoring for reranking (实验 1D).

Three *input-only* scores (never read gold):

  S_var      — generated variable references that exist in the input NER table.
  S_dir      — generated objective direction vs a rule-extracted NL direction.
  S_coverage — generated constraint count vs a rule-estimated NL constraint count.

All scores are in [0, 1].  They are meant to be ADDED on top of the R0 scorer
(``model log-prob + legacy semantic``) inside ``rerank_ablation.py``.

Why raw-text extraction (not ``parser.parse``): ``ModelOutputXMLParser.parse_entity``
fuzzy-matches every entity to the closest ``order_mapping`` key even when the
similarity is ~0, so ``term in order_mapping`` is almost always True and cannot
expose a hallucinated variable.  We therefore regex the generated ``<VAR>`` /
``<OBJ_DIR>`` / ``<CONST_DIR>`` text directly.
"""
import re

from constants import OBJ_DIR_MINIMIZE, OBJ_DIR_MAXIMIZE

# --------------------------------------------------------------------------- #
# raw-text accessors (work on both generated and gold declaration text)
# --------------------------------------------------------------------------- #
OBJ_DIR_RE = re.compile(r'<OBJ_DIR>\s*(.*?)\s*</OBJ_DIR>', re.S)
VAR_RE = re.compile(r'<VAR>\s*(.*?)\s*</VAR>', re.S)
TAG_RE = re.compile(r'</?[A-Z_]+>')


def gen_direction(text):
    """Objective direction string from a declaration, or '' if absent."""
    m = OBJ_DIR_RE.search(text or '')
    return m.group(1).strip().lower() if m else ''


def raw_var_names(text):
    """Variable names as literally written in ``<VAR>...</VAR>``."""
    return [m.strip() for m in VAR_RE.findall(text or '')]


def gen_constraint_count(text):
    """Number of constraint declarations in the generated text."""
    return (text or '').count('<CONST_DIR>')


def strip_ner_tags(text):
    """Remove the injected ``<VAR>``/``<PARAM>``/... tags from an enriched NL doc."""
    return TAG_RE.sub(' ', text or '')


# --------------------------------------------------------------------------- #
# rule-based NL objective-direction extraction
# --------------------------------------------------------------------------- #
_MAX_WORDS = {'maximize', 'maximizes', 'maximizing', 'maximized', 'maximum',
              'maximal', 'greatest', 'increase', 'increases', 'increasing', 'increased'}
_MIN_WORDS = {'minimize', 'minimizes', 'minimizing', 'minimized', 'minimum',
              'minimal', 'reduce', 'reduces', 'reducing', 'reduced',
              'decrease', 'decreases', 'decreasing', 'decreased'}


def extract_direction_from_nl(nl_text):
    """Best-effort rule extraction of the objective direction from the NL text.

    Order of precedence:
      1. "as much/many/... as possible"  -> maximize ; "as little/few/... as possible" -> minimize
      2. the first explicit max/min verb in reading order (NL4Opt states the
         objective up front, so the earliest strong signal is usually right).
    Returns 'minimize'/'maximize', or None when no confident signal exists.
    """
    t = strip_ner_tags(nl_text).lower()
    if re.search(r'as\s+(much|many|large|big|high|long|great)\s+as\s+possible', t):
        return OBJ_DIR_MAXIMIZE
    if re.search(r'as\s+(little|few|small|short|low)\s+as\s+possible', t):
        return OBJ_DIR_MINIMIZE
    for w in re.findall(r"[a-z']+", t):
        if w in _MAX_WORDS:
            return OBJ_DIR_MAXIMIZE
        if w in _MIN_WORDS:
            return OBJ_DIR_MINIMIZE
    return None


# --------------------------------------------------------------------------- #
# the three semantic scores
# --------------------------------------------------------------------------- #
def var_existence_score(gen_text, order_mapping):
    """S_var: fraction of generated variables that exist in the input entity table.

    A variable whose exact (or case-insensitive) spelling is absent from
    ``order_mapping`` is a hallucination and lowers the score.
    """
    vars_ = raw_var_names(gen_text)
    if not vars_:
        return 1.0  # no variable references -> nothing to hallucinate
    om = order_mapping or {}
    om_lower = {str(k).lower() for k in om}
    hit = sum(1 for v in vars_ if v in om or v.lower() in om_lower)
    return hit / len(vars_)


def direction_consistency_score(gen_text, nl_text):
    """S_dir: 1.0 if generated direction matches the NL direction, else 0.0.

    Returns 0.5 when either side cannot be determined (neutral, avoids the
    scorer itself making a hard wrong call on ambiguous inputs).
    """
    g = gen_direction(gen_text)
    n = extract_direction_from_nl(nl_text)
    if g not in (OBJ_DIR_MINIMIZE, OBJ_DIR_MAXIMIZE) or n is None:
        return 0.5
    return 1.0 if g == n else 0.0


# constraint-indicator hints used to estimate how many constraints the NL mentions
_CONSTRAINT_HINTS = [
    r'no more than', r'at most', r'not exceed', r'cannot exceed', r'must not exceed',
    r'at least', r'not less than', r'no less than',
    r'less than or equal', r'greater than or equal', r'equal to', r'is equal to',
    r'subject to', r'such that', r'\bwhere\b',
    r'must be', r'has to be', r'cannot be', r'must not be', r'should be',
    r'for each', r'for every', r'for all',
    r'sum of', r'total of',
]


def estimate_nl_constraints(nl_text):
    """Rough count of constraint indicators in the NL text (approximate)."""
    t = strip_ner_tags(nl_text).lower()
    return sum(len(re.findall(p, t)) for p in _CONSTRAINT_HINTS)


def constraint_coverage_score(gen_text, nl_text):
    """S_coverage: how many of the NL's (estimated) constraints are generated.

    ``min(n_gen, n_nl) / n_nl``, capped at 1.  This is a soft signal only —
    one NL constraint may legitimately split into several declarations, so the
    count is never treated as an exact match.
    """
    n_gen = gen_constraint_count(gen_text)
    n_nl = estimate_nl_constraints(nl_text)
    if n_nl == 0:
        return 1.0  # cannot estimate -> neutral
    return min(1.0, n_gen / n_nl)
