# Extended-IR representation coverage

instances scanned: 223

- **old (NL4Opt declaration format) expressible**: 0
- **new (extended IR) expressible**: 143
- coverage delta: 0 -> 143

## Remaining blockers (instances still not expressible)

- `no_model_md`: 43
- `no_detected_decision_variables`: 36
- `model_md_is_reference_stub`: 1

## Notes

- This is a *structural* upper bound from `model.md` flags; it does NOT detect nonlinearity/logical constructs (products, abs/L1, Big-M aux vars), so the true expressible count is at most this.
- `new_expressible` does not mean an IR was authored — only that the five original structural blockers (binary/integer/indexed/summation/equality) no longer apply.

