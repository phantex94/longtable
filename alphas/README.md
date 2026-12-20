# alphas/

One alpha = one `<name>.py` holding exactly one subclass of `quant_engine.access.Alpha` plus one
`<name>.json` with its metadata (name, version, level, outputs, reads, anchor, sample_policy, params).
Load with `quant_engine.access.load_alpha("alphas/<name>.json")`; `alpha.spec(registry)` gives the
core `AlphaSpec` the Engine plans, falls back and commits. See `quant_engine/access/README.md`.

| Alpha | What it shows |
|---|---|
| `example_union_sum` | LT-003 §5: `a + b` over two Data Families with a declared coverage and fill |
| [`example_multi_output`](example_multi_output.json) | Structured outputs, group and field tags, and `ctx.emit(series.with_values(...))` with `xs_demean` and `xs_zscore` |
| `multivalue/mv_active` | TC04 L1: as-of active set of `analyst/eps` committed raw with `ctx.emit_segments` (one row per forecast) |
| `multivalue/mv_direct` | TC04 L1: count / mean / median / dispersion / latest read straight from the multi-value family |
| `multivalue/mv_agg` | TC04 L2: the same aggregates on the segmented `mv_active` output (equal to `mv_direct`) |
| `multivalue/mv_spread` | TC04 L3: `mean - median` of `mv_agg` |

The TC04 alphas are loaded by name with `quant_engine.operators.multivalue.load_multivalue_alpha("mv_agg")`
(YAML parameter overrides are validated); see `quant_engine/operators/multivalue/README.md`.
