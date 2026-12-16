"""Fix the var-declaration grammar: after </VAR_TYPE> it must consume </DECLARATION>
before decl_end (mirrors const_end)."""
import sys

EDITS = [
    ("grammar_state.py",
     "        if name == 'vardecl_type_close':\n"
     "            return frozenset([self.t_vartype_e])\n",
     "        if name == 'vardecl_type_close':\n"
     "            return frozenset([self.t_vartype_e])\n"
     "        if name == 'vardecl_end':\n"
     "            return frozenset([self.t_decl_e])\n"),
    ("grammar_state.py",
     "        if tok == self.t_decl_e and name in ('obj_term_or_end', 'tail_linear_or_end', 'const_end'):\n"
     "            return GState('decl_end')\n",
     "        if tok == self.t_decl_e and name in ('obj_term_or_end', 'tail_linear_or_end', 'const_end', 'vardecl_end'):\n"
     "            return GState('decl_end')\n"),
    ("grammar_state.py",
     "        if name == 'vardecl_type_close':\n"
     "            assert tok == self.t_vartype_e\n"
     "            return GState('decl_end')\n",
     "        if name == 'vardecl_type_close':\n"
     "            assert tok == self.t_vartype_e\n"
     "            return GState('vardecl_end')\n"),
]


def main():
    fails = 0
    for path, old, new in EDITS:
        with open(path, encoding="utf-8") as f:
            src = f.read()
        n = src.count(old)
        if n != 1:
            print(f"[FAIL] {path}: old found {n} times")
            fails += 1
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write(src.replace(old, new))
        print(f"[OK] {path}")
    print("FAILURES", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
