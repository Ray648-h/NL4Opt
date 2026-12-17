"""Comprehensive pre-screening inventory of the MIPLIB-NL dataset.

This is a *data-analysis-only* pass.  It does NOT train any model and does NOT
modify the original data under ``miplib_nl/``.  All outputs are written under
``results/`` as UTF-8 files.

What it produces (per the pre-screening plan):

  1. ``results/industrial_dataset_inventory.csv`` -- one row per instance,
     covering file integrity, math-model features, NL quality, multi-label
     classification and solvability.
  2. ``results/industrial_dataset_screening.md`` -- screening rules, aggregate
     statistics, anomaly notes, and a recommended 10--20 candidate shortlist.
  3. ``results/industrial_sample_candidates.csv`` -- the instances that meet the
     *basic* quality gate (ground-truth model + known optimum + NL present).

Guiding constraints honoured here:

  * never read variable types out of filenames -- everything is read from
    ``model.md`` / ``instance.json`` / ``data/*.csv``;
  * never fabricate a variable type that is not stated -- anything we cannot
    determine is recorded as ``unknown`` and flagged ``needs_manual_verification``;
  * never leak the ground-truth math model into the NL description (we only
    *read* both; the NL column stays NL-only);
  * the ground-truth model is never modified, and the original data is untouched.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
DATASET = HERE / "miplib_nl" / "dataset"
RESULTS = HERE / "results"

# --------------------------------------------------------------------------- #
# Detection patterns (extended beyond build_ir for a more complete inventory)
# --------------------------------------------------------------------------- #

_BINARY = re.compile(
    r"\\?\{\s*0\s*,\s*1\s*\\?\}|0-1|0–1|0—1|0--1|0\.\.1|0/1|\bbinary\b|\bboolean\b",
    re.IGNORECASE,
)
_INTEGER = re.compile(
    r"\binteger\b|\bintegral\b|\\mathbb\{Z\}|\\mathbb\s*Z|\\in\s*\u2124|\u2124",
    re.IGNORECASE,
)
# Explicit continuous: the word "continuous", R / R_+ sets, "real(-valued)",
# "non-negative".  NOTE: a bare "x >= 0" is *not* treated as explicit continuous
# here (it is ambiguous with integer), see _family_kind below.
_CONTINUOUS_EXPLICIT = re.compile(
    r"\bcontinuous\b|\\mathbb\{R\}|\\mathbb\s*R|\breal(-|\s)?valued\b|"
    r"\bin\s*\u211d|\u211d|\bnon-?negative\b",
    re.IGNORECASE,
)
_NONNEG_ONLY = re.compile(r"\\ge\s*0|\\geq\s*0|>=\s*0|\\ge\s*0|positive\b", re.IGNORECASE)

# Unicode math symbols -> LaTeX, so every detector below can stay LaTeX-only.
_MATH_NORMALIZE = {
    "∈": "\\in", "≥": "\\ge", "≤": "\\le", "⩾": "\\ge", "⩽": "\\le",
    "∀": "\\forall", "ℝ": "\\mathbb{R}", "ℤ": "\\mathbb{Z}",
    "∑": "\\sum", "−": "-", "–": "-", "—": "-",
    "×": "\\times", "·": "\\cdot", "√": "\\sqrt",
}


def _normalize_math(text: str) -> str:
    # Some model.md files markdown-escape every LaTeX backslash (``\\in``);
    # collapse those to single backslashes so the LaTeX-only detectors work.
    text = text.replace("\\\\", "\\")
    for k, v in _MATH_NORMALIZE.items():
        text = text.replace(k, v)
    return text

_SUMMATION = re.compile(r"\\sum|∑|\u2211")
_QUANTIFIER = re.compile(r"\\forall|for\s+all|for\s+every|for\s+each", re.IGNORECASE)
_SUBSCRIPT = re.compile(r"_\{[^}]+\}|_[A-Za-z0-9]+|\[[A-Za-z][A-Za-z0-9_]*\]")
_REFERENCE_STUB = re.compile(
    r"identical in structure to|see\s+[`']?[\w.-]+\.md|same as\s+[`']?[\w.-]+\.md",
    re.IGNORECASE,
)

# Logical / conditional relations (complex structure).
_LOGICAL = re.compile(
    r"\bif\b.{0,80}\bthen\b|\bif\b\s+and\s+only\s+if|either[-\s]or|\bdisjunction\b|"
    r"\bbig-?M\b|\bindicator\b|\bat\s+most\s+one\b|\bat\s+least\s+one\b|"
    r"\bexactly\s+one\b|\bpiecewise\b|\bconditional\b|\bimplication\b|"
    r"\\implies|\\Rightarrow|\\lor|\\land|\\mod\b|modulo|\\bmod",
    re.IGNORECASE,
)

# Nonlinear / complex-function markers.  Deliberately conservative: a bare
# ``\\cdot`` (coefficient times variable) and a ``^2`` superscript (usually a
# parameter or set, e.g. ``n^2`` / ``\\mathcal{I}^2``) are NOT markers -- they
# are almost always linear/notational.  Only unambiguous function forms are kept.
_NONLINEAR = re.compile(
    r"\\sqrt|\\log|\\ln|\\exp|\\sin|\\cos|\\tan|\\lfloor|\\lceil|\\abs|"
    r"\\left\||\|\\cdot\||\\frac|\\min_|\\max_",
    re.IGNORECASE,
)

# A numbered heading prefix, e.g. "1. Decision Variables", "### 2. Decision
# Variables", "3) Constraints", and multi-level ones like "5.5 Variable Type
# Constraints" / "5.5.1 ...".  The repeated ``\d+`` group strips every level
# so the heading text that remains can be matched against the section keys.
_HEADING_NUMBER = re.compile(r"^\s*(?:\d+\s*[.)]?\s*)+")

_VAR_TOKEN = re.compile(
    r"[A-Za-z][A-Za-z0-9]*(?:_\{[^}]*\}|_[A-Za-z0-9]+|\[[^\]]*\])?"
)


def _base_name(tok: str) -> str:
    """Strip a subscript/brace so ``x_{j,m,t}`` / ``x_j`` / ``x[seg]`` -> ``x``."""
    m = re.match(r"[A-Za-z][A-Za-z0-9]*", tok)
    return m.group(0) if m else tok


def _strip_heading(heading: str) -> str:
    h = re.sub(r"^#+\s*", "", heading.strip())
    h = _HEADING_NUMBER.sub("", h)
    h = re.sub(r"\s*\(.*\)\s*$", "", h)          # drop trailing "(0-1)" etc.
    h = re.sub(r"\s+", " ", h).strip().lower()
    return h


def _sections(text: str) -> dict[str, str]:
    """Split model.md into heading->body, tolerant of numbering prefixes.

    Returns a mapping from a small set of canonical keys to the concatenated
    body of every section whose heading matches that key.  This fixes the
    under-counting that happens when headings are written as "### 2. Decision
    Variables" instead of "## Decision Variables".
    """
    lines = text.splitlines()
    key_of: dict[str, str] = {
        "decision variables": "vars",
        "decision variable": "vars",
        "variables": "vars",
        "variable definitions": "vars",
        "variable domains": "var_domains",
        "variable type constraints": "var_domains",
        "variable types": "var_domains",
        "variable type": "var_domains",
        "integer variables": "vars",
        "continuous variables": "vars",
        "binary variables": "vars",
        "real variables": "vars",
        "constraints": "cons",
        "constraint": "cons",
        "constraint definitions": "cons",
        "core constraints": "cons",
        "objective": "obj",
        "objective function": "obj",
        "objective function minimize": "obj",
        "objective function maximize": "obj",
        "sets": "sets",
        "sets and indices": "sets",
        "sets and indexes": "sets",
    }
    buckets: dict[str, list[str]] = {}
    current = None
    current_level = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            heading = _strip_heading(line)
            key = key_of.get(heading)
            if key is not None:
                # A known section heading: start (or re-start) that bucket.
                current = key
                current_level = level
                buckets.setdefault(current, [])
            elif level <= current_level:
                # A sibling or higher heading that is NOT a section we track:
                # stop collecting for the current section (e.g. "Notes").
                current = None
                current_level = level
            # Deeper sub-headings (e.g. "5.1 ..." under "Constraints") keep
            # feeding the current section.
            continue
        if current is not None:
            buckets.setdefault(current, []).append(line)
    return {k: "\n".join(v) for k, v in buckets.items()}


_KIND_PRIORITY = {"binary": 3, "integer": 2, "continuous": 1, "unknown": 0}

_DOMAIN_KEYWORDS = {
    "integer", "binary", "boolean", "continuous", "real", "min", "max",
    "sum", "text", "mathrm", "mathbb", "in", "le", "leq", "ge", "geq",
    "forall", "left", "right", "cdot", "times", "text",
}


def _line_kind(line: str) -> str:
    """Classify one variable/domain line: binary > integer > continuous."""
    if _BINARY.search(line):
        return "binary"
    if _INTEGER.search(line):
        return "integer"
    if _CONTINUOUS_EXPLICIT.search(line):
        return "continuous"
    if re.search(r"\\le\s*[^\\]*\\le|<=[^=]*<=|\\in\s*\[", line):
        return "continuous"          # bounded real range, e.g. 0 <= x <= 1
    return "unknown"


def _paren_domain(line: str) -> str:
    """A trailing parenthesized domain in prose, e.g. ``x (Integer)``."""
    low = line.lower()
    if re.search(r"\(\s*(binary|boolean|0/1|0-1|0\s*or\s*1)\s*\)", low):
        return "binary"
    if re.search(r"\(\s*(integer|integral)\s*\)", low):
        return "integer"
    if re.search(r"\(\s*(continuous|real(-|\s)?valued)\s*\)", low):
        return "continuous"
    return "unknown"


def _var_bases(line: str) -> list[tuple[str, str]]:
    """Return ``(base_name, kind)`` pairs declared on this line.

    Names are read from math/backtick contents, never from prose.  A token is
    treated as a *variable* only when its content carries a domain marker;
    set-index mentions like ``i \\in I`` (a set, not a domain) are skipped.
    ``kind`` is one of binary/integer/continuous/nonneg/unknown.
    """
    contents = (re.findall(r"\$([^$]+)\$", line)
                + re.findall(r"\\\((.+?)\\\)", line)
                + re.findall(r"`([^`]+)`", line))
    paren = _paren_domain(line) if len(contents) == 1 else "unknown"
    pairs: list[tuple[str, str]] = []
    for content in contents:
        kind = _line_kind(content)
        if kind == "unknown" and _NONNEG_ONLY.search(content):
            kind = "nonneg"
        if kind == "unknown" and paren != "unknown":
            kind = paren          # "(Integer)" in prose right after the symbol
        if kind == "unknown":
            continue          # no domain in this content -> likely an index
        # Strip LaTeX set/command names so ``\\mathbb{Z}`` / ``\\mathcal{T}``
        # don't contribute spurious "Z"/"T" variable families.
        token_src = re.sub(
            r"\\mathbb\{[A-Za-z]\}|\\mathcal\{[^}]*\}|\\text\{[^}]*\}|"
            r"\\mathrm\{[^}]*\}",
            " ", content)
        for tok in _VAR_TOKEN.findall(token_src):
            if tok.lower() in _DOMAIN_KEYWORDS:
                continue
            pairs.append((_base_name(tok), kind))
    if not pairs:
        # No domain on the line: take the first math token as the declared name.
        for content in contents:
            token_src = re.sub(r"\\mathbb\{[A-Za-z]\}|\\mathcal\{[^}]*\}|"
                               r"\\text\{[^}]*\}|\\mathrm\{[^}]*\}", " ", content)
            toks = [t for t in _VAR_TOKEN.findall(token_src)
                    if t.lower() not in _DOMAIN_KEYWORDS]
            if toks:
                pairs.append((_base_name(toks[0]), "unknown"))
                break
    return pairs


def _merge(kind_map: dict[str, str], base: str, kind: str) -> None:
    if _KIND_PRIORITY[kind] > _KIND_PRIORITY[kind_map.get(base, "unknown")]:
        kind_map[base] = kind


def _detect_nonlinear(text: str) -> bool:
    return bool(_NONLINEAR.search(text))


def _lhs_bases(lhs: str) -> list[str]:
    """Split a comma-separated ``\\in`` left-hand side into base names.

    Handles ``x, y, z \\in \\mathbb{Z}_{\\ge 0}`` (previously only the last
    token before ``\\in`` was seen).
    """
    return [_base_name(tok.strip()) for tok in lhs.split(",") if tok.strip()]


def _extract_var_families(text: str, sections: dict[str, str]) -> tuple[Counter, int, int]:
    """Return ``(kind_counter, n_declarations, n_families)``.

    Kind assignment is best-effort and reads the *actual* model text: a family
    is binary/integer/continuous only when a domain marker is found; otherwise
    it stays ``unknown`` and is flagged for manual verification downstream.
    ``p \\in \\mathbb{R}`` inside a *Parameters* section is treated as a
    parameter, not a continuous variable.
    """
    doc_has_discrete = bool(_INTEGER.search(text)) or bool(_BINARY.search(text))
    kind_map: dict[str, str] = {}
    n_declarations = 0
    vt = r"[A-Za-z][A-Za-z0-9]*(?:_\{[^}]*\}|_[A-Za-z0-9]+|\[[^\]]*\])?"
    vtlist = vt + r"(?:\s*,\s*" + vt + r")*"
    vars_text = "\n".join(sections.get(k, "") for k in ("vars", "var_domains"))

    # (1) Bullet-declared variables inside the variable sections.
    for key in ("vars", "var_domains"):
        for line in sections.get(key, "").splitlines():
            s = line.strip()
            if not s or not re.match(r"^[-*•]", s):
                continue
            n_declarations += 1
            for base, kind in _var_bases(s):
                if kind == "nonneg":
                    kind = "continuous" if not doc_has_discrete else "unknown"
                _merge(kind_map, base, kind)

    # (2) Variable sections: ``X \\in ...`` domain statements (display blocks or
    #     inline).  Continuous is accepted here because the Parameters section
    #     is excluded from ``vars_text``.  Lines are split on ``\\quad`` so a
    #     line carrying several ``X \\in ...`` statements (e.g. flugpl's
    #     ``S_1 \\in \\mathbb{R}_+, \\quad U_t \\in \\mathbb{R}_+``) yields every
    #     variable, not just the first.
    for seg in re.split(r"\\quad|\\qquad", vars_text):
        for m in re.finditer(r"\b(" + vtlist + r")\s*\\in\s*([^\n]+)", seg):
            rhs = m.group(2)
            if _BINARY.search(rhs):
                kind = "binary"
            elif _INTEGER.search(rhs):
                kind = "integer"
            elif _CONTINUOUS_EXPLICIT.search(rhs) or re.search(r"\\?\[0\s*,\s*1\\?\]", rhs):
                kind = "continuous"
            else:
                continue             # ``i \in I`` -- a set index, not a domain
            for base in _lhs_bases(m.group(1)):
                _merge(kind_map, base, kind)

    # (3) Whole document: only *unambiguous* variable domains -- ``\{0,1\}``
    #     binary or ``[0,1]`` bounded -- so ``p \in \mathbb{R}`` parameters and
    #     integer set sizes are not misread as variables.
    for seg in re.split(r"\\quad|\\qquad", text):
        for m in re.finditer(r"\b(" + vtlist + r")\s*\\in\s*([^\n]+)", seg):
            rhs = m.group(2)
            if _BINARY.search(rhs):
                kind = "binary"
            elif re.search(r"\\?\[0\s*,\s*1\\?\]", rhs):
                kind = "continuous"
            else:
                continue
            for base in _lhs_bases(m.group(1)):
                _merge(kind_map, base, kind)

    # (4) ``X = \\begin{cases} 1 ... 0 ... \\end{cases}`` -- the standard
    #     binary-decision declaration (no ``\{0,1\}`` domain token).
    for m in re.finditer(
            r"\b(" + vt + r")\s*=\s*\\begin\{cases\}(.*?)\\end\{cases\}",
            vars_text, re.S):
        if re.search(r"\b1\b", m.group(2)) and re.search(r"\b0\b", m.group(2)):
            _merge(kind_map, _base_name(m.group(1)), "binary")

    # (5) Prose declarations "binary/integer/continuous ... variable $x$",
    #     where the domain word sits in prose just before the math symbol.
    for m in re.finditer(
            r"\b(binary|boolean|integer|integral|continuous|real)\b"
            r"[^\n$]{0,40}\$(" + vt + r")\$", vars_text, re.IGNORECASE):
        word = m.group(1).lower()
        base = _base_name(m.group(2))
        if word in ("binary", "boolean"):
            kind = "binary"
        elif word in ("integer", "integral"):
            kind = "integer"
        else:
            kind = "continuous"
        _merge(kind_map, base, kind)

    # (6) Non-negativity ``X >= 0`` (whole document, never overrides an
    #     already-assigned concrete domain).
    for m in re.finditer(r"\b(" + vt + r")\s*(\\ge|\\geq|>=)\s*0", text):
        base = _base_name(m.group(1))
        if base not in kind_map:
            kind_map[base] = "continuous" if not doc_has_discrete else "unknown"

    kinds = Counter(kind_map.values())
    return kinds, n_declarations, len(kind_map)


def _is_equality(stmt: str) -> bool:
    scrubbed = re.sub(r"\\le|\\leq|\\ge|\\geq|<=|>=|!=|=>|=<|\\neq|\\ne", " ", stmt)
    return "=" in scrubbed


def _extract_constraints(text: str, sections: dict[str, str]) -> dict[str, int]:
    """Count constraint statements.

    Statements are display-math blocks (``$$..$$`` / ``\\[..\\]``), numbered or
    bolded items, and inline operator lines.  Because ``model.md`` is
    semi-structured, this is a best-effort *statement* count (an indexed
    constraint family counts once), not an expanded-row count.
    """
    body = sections.get("cons", "")
    statements: list[str] = []
    for block in re.findall(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", body, re.S):
        statements.append(block[0] if block[0] else block[1])
    inline = re.sub(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", " ", body, flags=re.S)
    for line in inline.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.search(r"\\le|\\leq|\\ge|\\geq|<=|>=|=", s):
            statements.append(s)

    out = Counter()
    if statements:
        out["n_constraints"] = len(statements)
    elif body.strip():
        out["n_constraints"] = len([l for l in body.splitlines() if l.strip()])

    for st in statements:
        if _QUANTIFIER.search(st):
            out["indexed"] += 1
        if _is_equality(st):
            out["equality"] += 1
        elif re.search(r"\\le|\\leq|\\ge|\\geq|<=|>=|<|>", st):
            out["inequality"] += 1
        else:
            out["no_operator"] += 1
    return out


def _extract_objective(text: str, sections: dict[str, str]) -> tuple[str, str]:
    body = sections.get("obj", "") or text
    direction = "minimize"
    if re.search(r"maximize|maximum|\\max\b", body, re.IGNORECASE):
        direction = "maximize"
    elif not re.search(r"minimize|minimum|\\min\b", body, re.IGNORECASE):
        direction = "unknown"
    otype = "nonlinear" if _detect_nonlinear(sections.get("obj", "")) else "linear"
    if not sections.get("obj", ""):
        otype = "unknown"
    return direction, otype


# --------------------------------------------------------------------------- #
# NL quality (Section 3)
# --------------------------------------------------------------------------- #

def _nl_quality(nl: str, model_text: str, has_model: bool, has_cont_explicit: bool) -> dict:
    low = nl.lower()
    has_obj = bool(re.search(r"minimi[sz]e|maximi[sz]e|\\min\b|\\max\b|\bmin\b|\bmax\b", low))
    has_cons = bool(re.search(
        r"subject to|such that|\bmust\b|\bcannot\b|\bcan't\b|\bconstraint\b|"
        r"at most|at least|no more than|no less than|exactly|limited|restriction|"
        r"ensure|require", low))
    m_int = bool(re.search(r"integer|integral", low))
    m_bin = bool(re.search(r"binary|\{0,1\}|0-1", low))
    m_cont = bool(re.search(r"continuous|real(-|\s)?valued|non-?negative", low))

    issues = []
    if not nl.strip():
        issues.append("nl_empty")
    if not has_obj:
        issues.append("nl_missing_objective_keyword")
    if not has_cons:
        issues.append("nl_no_constraint_clue")

    # Domain mismatch: only flag when the NL *explicitly* states a domain that
    # the model does not contain.  Never infer a type the NL did not state.
    mismatch = "0"
    if has_model:
        if m_int and not _INTEGER.search(model_text):
            mismatch = "1"  # NL says integer, model has no integer
        elif m_bin and not _BINARY.search(model_text):
            mismatch = "1"
        elif m_cont and not has_cont_explicit:
            mismatch = "1"
    else:
        if m_int or m_bin or m_cont:
            mismatch = "待人工核验"

    return {
        "word_count": len(nl.split()),
        "has_objective": 1 if has_obj else 0,
        "has_constraint_clue": 1 if has_cons else 0,
        "mentions_integer": 1 if m_int else 0,
        "mentions_binary": 1 if m_bin else 0,
        "mentions_continuous": 1 if m_cont else 0,
        "model_domain_mismatch": mismatch,
        "issues": issues,
    }


# --------------------------------------------------------------------------- #
# Scale (Section 4 E)
# --------------------------------------------------------------------------- #

def _data_stats(instance_dir: Path) -> dict:
    data_dir = instance_dir / "data"
    n_files = n_csv = rows = bytes_ = 0
    if data_dir.is_dir():
        for f in data_dir.iterdir():
            if not f.is_file():
                continue
            n_files += 1
            bytes_ += f.stat().st_size
            if f.suffix.lower() == ".csv":
                n_csv += 1
                try:
                    with open(f, encoding="utf-8", errors="replace") as fh:
                        rows += sum(1 for _ in fh) - 1
                except Exception:
                    pass
    return {"n_data_files": n_files, "n_data_csv": n_csv,
            "data_bytes": bytes_, "data_csv_rows": rows}


# --------------------------------------------------------------------------- #
# Per-instance row
# --------------------------------------------------------------------------- #

def inventory_row(instance_dir: Path) -> dict:
    name = instance_dir.name
    ij = instance_dir / "instance.json"
    md = instance_dir / "model.md"
    sp = instance_dir / "solve.py"

    meta = {}
    json_parses = False
    if ij.exists():
        try:
            data = json.loads(ij.read_text(encoding="utf-8"))
            meta = data
            json_parses = True
        except Exception:
            json_parses = False

    parameters = meta.get("parameters", {}) or {}
    abstract = meta.get("abstract_problem", "") or ""
    files = meta.get("files", {}) or {}
    optimal_value = meta.get("optimal_value", None)

    # Substitute {placeholders} in the NL description (read-only).
    def _subst(m: re.Match) -> str:
        return str(parameters.get(m.group(1), m.group(0)))
    nl = re.sub(r"\{(\w+)\}", _subst, abstract)

    model_text = ""
    has_model = md.exists()
    if has_model:
        model_text = _normalize_math(md.read_text(encoding="utf-8", errors="replace"))

    sections = _sections(model_text) if has_model else {}

    fam_kinds, n_decl, n_fam = (_extract_var_families(model_text, sections)
                                if has_model else (Counter(), 0, 0))
    # "Has continuous variables" is derived from *extracted* continuous families,
    # not from a whole-text ``\mathbb{R}`` keyword (which mostly hits parameters).
    has_cont_explicit = fam_kinds.get("continuous", 0) > 0
    cons = _extract_constraints(model_text, sections) if has_model else Counter()
    direction, otype = _extract_objective(model_text, sections) if has_model else ("unknown", "unknown")

    dstat = _data_stats(instance_dir)
    nlq = _nl_quality(nl, model_text, has_model, has_cont_explicit)

    max_param = max((v for v in parameters.values() if isinstance(v, (int, float))),
                    default=0)

    # ---- multi-label classification ------------------------------------
    label_int = 1 if _INTEGER.search(model_text) else 0
    label_bin = 1 if _BINARY.search(model_text) else 0
    has_continuous = has_cont_explicit
    label_mixed = 1 if (label_int or label_bin) and has_continuous else 0
    label_complex = 1 if (
        bool(_SUMMATION.search(model_text))
        or bool(_QUANTIFIER.search(model_text))
        or bool(_SUBSCRIPT.search(model_text))
        or bool(_LOGICAL.search(model_text))
        or _detect_nonlinear(model_text)
        or cons.get("equality", 0) > 0
        or cons.get("n_constraints", 0) > 10
    ) else 0
    label_large = 1 if (
        dstat["data_csv_rows"] >= 5000
        or max_param >= 500
        or n_fam >= 20
        or cons.get("n_constraints", 0) >= 15
    ) else 0

    labels = []
    if label_int: labels.append("A:integer")
    if label_bin: labels.append("B:binary")
    if label_mixed: labels.append("C:mixed")
    if label_complex: labels.append("D:complex")
    if label_large: labels.append("E:large-scale")

    # ---- solvability ----------------------------------------------------
    has_opt = optimal_value is not None
    solvable_annotated = 1 if (has_model and has_opt and nl.strip()) else 0
    if not has_model:
        solve_status = "no_model_md"
    elif not has_opt:
        solve_status = "no_optimum"
    elif not nl.strip():
        solve_status = "no_nl"
    else:
        solve_status = "ok"

    # ---- manual-verification flags -------------------------------------
    verify = []
    if not has_model:
        verify.append("no_model_md")
    if has_model and fam_kinds.get("unknown", 0) > 0:
        verify.append("var_domain_unknown")
    if has_model and n_fam == 0:
        verify.append("no_detected_variables")
    if has_model and cons.get("n_constraints", 0) == 0:
        verify.append("no_detected_constraints")
    if nlq["model_domain_mismatch"] == "待人工核验":
        verify.append("nl_model_domain_unverifiable")
    if nlq["model_domain_mismatch"] == "1":
        verify.append("nl_model_domain_mismatch")
    if bool(_REFERENCE_STUB.search(model_text)):
        verify.append("reference_stub")
    if dstat["n_data_csv"] == 0 and has_model and parameters:
        verify.append("no_data_csv_inline_params")

    missing = []
    if not ij.exists(): missing.append("instance.json")
    if not has_model: missing.append("model.md")
    if not sp.exists(): missing.append("solve.py")
    if dstat["n_data_files"] == 0: missing.append("data/")

    return {
        # Section 1
        "name": name,
        "has_instance_json": 1 if ij.exists() else 0,
        "has_model_md": 1 if has_model else 0,
        "has_solve_py": 1 if sp.exists() else 0,
        "n_data_files": dstat["n_data_files"],
        "n_data_csv": dstat["n_data_csv"],
        "data_bytes_total": dstat["data_bytes"],
        "data_csv_rows_total": dstat["data_csv_rows"],
        "missing_components": ";".join(missing),
        "json_parses": 1 if json_parses else 0,
        "nl_nonempty": 1 if nl.strip() else 0,
        # Section 2
        "n_var_declarations": n_decl,
        "n_var_families": n_fam,
        "var_continuous": fam_kinds.get("continuous", 0),
        "var_integer": fam_kinds.get("integer", 0),
        "var_binary": fam_kinds.get("binary", 0),
        "var_unknown": fam_kinds.get("unknown", 0),
        "has_integer": 1 if label_int else 0,
        "has_binary": 1 if label_bin else 0,
        "has_continuous_explicit": 1 if has_cont_explicit else 0,
        "n_constraints": cons.get("n_constraints", 0),
        "n_constraint_equality": cons.get("equality", 0),
        "n_constraint_inequality": cons.get("inequality", 0),
        "n_constraint_indexed": cons.get("indexed", 0),
        "has_summation": 1 if _SUMMATION.search(model_text) else 0,
        "has_equality": 1 if cons.get("equality", 0) > 0 else 0,
        "has_indexed_sets": 1 if (_QUANTIFIER.search(model_text) or _SUBSCRIPT.search(model_text)) else 0,
        "has_logical_relation": 1 if _LOGICAL.search(model_text) else 0,
        "has_nonlinear": 1 if _detect_nonlinear(model_text) else 0,
        "has_reference_stub": 1 if _REFERENCE_STUB.search(model_text) else 0,
        "objective_direction": direction,
        "objective_type": otype,
        "n_sets": len([l for l in sections.get("sets", "").splitlines()
                       if l.strip().startswith(("-", "*", "•"))]),
        # Section 3
        "nl_word_count": nlq["word_count"],
        "nl_has_objective": nlq["has_objective"],
        "nl_has_constraint_clue": nlq["has_constraint_clue"],
        "nl_mentions_integer": nlq["mentions_integer"],
        "nl_mentions_binary": nlq["mentions_binary"],
        "nl_mentions_continuous": nlq["mentions_continuous"],
        "nl_model_domain_mismatch": nlq["model_domain_mismatch"],
        "nl_quality_issues": ";".join(nlq["issues"]),
        # Section 4
        "label_integer_A": label_int,
        "label_binary_B": label_bin,
        "label_mixed_C": label_mixed,
        "label_complex_D": label_complex,
        "label_large_scale_E": label_large,
        "labels": ";".join(labels),
        # Section 5
        "optimal_value": "" if optimal_value is None else optimal_value,
        "has_optimal_value": 1 if has_opt else 0,
        "solvable_annotated": solvable_annotated,
        "solve_status": solve_status,
        # scale + verification
        "max_param_value": max_param,
        "n_params": len(parameters),
        "needs_manual_verification": 1 if verify else 0,
        "verify_reasons": ";".join(verify),
    }


FIELD_ORDER = [
    "name",
    "has_instance_json", "has_model_md", "has_solve_py",
    "n_data_files", "n_data_csv", "data_bytes_total", "data_csv_rows_total",
    "missing_components", "json_parses", "nl_nonempty",
    "n_var_declarations", "n_var_families",
    "var_continuous", "var_integer", "var_binary", "var_unknown",
    "has_integer", "has_binary", "has_continuous_explicit",
    "n_constraints", "n_constraint_equality", "n_constraint_inequality",
    "n_constraint_indexed", "has_summation", "has_equality", "has_indexed_sets",
    "has_logical_relation", "has_nonlinear", "has_reference_stub",
    "objective_direction", "objective_type", "n_sets",
    "nl_word_count", "nl_has_objective", "nl_has_constraint_clue",
    "nl_mentions_integer", "nl_mentions_binary", "nl_mentions_continuous",
    "nl_model_domain_mismatch", "nl_quality_issues",
    "label_integer_A", "label_binary_B", "label_mixed_C",
    "label_complex_D", "label_large_scale_E", "labels",
    "optimal_value", "has_optimal_value", "solvable_annotated", "solve_status",
    "max_param_value", "n_params",
    "needs_manual_verification", "verify_reasons",
]


def run(dataset_root: Path = DATASET, results_dir: Path = RESULTS) -> list[dict]:
    results_dir.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in dataset_root.iterdir()
                  if d.is_dir() and (d / "instance.json").exists())
    rows = [inventory_row(d) for d in dirs]
    return rows


if __name__ == "__main__":
    rows = run()
    out_csv = RESULTS / "industrial_dataset_inventory.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELD_ORDER, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {out_csv} ({len(rows)} rows)")
