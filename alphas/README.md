# alphas/

One alpha = one `<name>.py` holding exactly one subclass of `quant_engine.access.Alpha` plus one
`<name>.json` with its metadata (name, version, level, outputs, reads, anchor, sample_policy, params).
Load with `quant_engine.access.load_alpha("alphas/<name>.json")`; `alpha.spec(registry)` gives the
core `AlphaSpec` the Engine plans, falls back and commits. See `quant_engine/access/README.md`.

| Alpha | What it shows |
|---|---|
| `example_union_sum` | LT-003 §5: `a + b` over two Data Families with a declared coverage and fill |
| `example_multi_output` | LT-003 M4: multi-output `ctx.emit(series.with_values(...))` with `xs_demean` and `xs_zscore` |
