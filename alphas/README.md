# Regional alpha workspaces

Run this example from the repository root. The two YAMLs select five JP decision days and
96 instruments. They write under the current working directory.

```bash
python -m quant_engine mock dataset -c configs/mock/dataset_tiny.yaml
python -m quant_engine alpha check -c configs/alpha/workspace_tiny.yaml --dataset data/mock/dataset_tiny/base/dataset.json --alpha-dir alphas
python -m quant_engine alpha run -c configs/alpha/workspace_tiny.yaml --dataset data/mock/dataset_tiny/base/dataset.json --alpha-dir alphas
python -m quant_engine guide dictionary --store data/alpha/workspace_tiny/store/JP/alpha --tag data_source_type=short_interest
```

1. `mock dataset` publishes [dataset.json](../quant_engine/access/README.md#base-datasets) after writing the raw snapshots and daily Barra bases. A repeat keeps a matching base. To generate TW or CN, change `region` and choose a new `work_dir` in a copy of the mock YAML.
2. `alpha check` follows the named target's parents. It compares fresh full, incremental and independent stores under `work_dir/checks/`. Inspect `work_dir/alpha_check.json` for PIT dates, coverage and parity.
3. `alpha run` writes the target and its ancestors to `work_dir/store/<REGION>/alpha/`. The example produces ten fresh receipts. Repeating the command reuses the committed outputs.
4. The tag query finds both groups and three fields. [short_pressure](JP/short_pressure.json) combines DI−1 prices and short interest. [neutral_pressure](JP/neutral_pressure.json) reads only its same-day `pressure` field and the DI−2 Barra basis. The residual inherits both source tags and the selected field's momentum tag. A newly listed instrument without a risk observation gets a `NaN` residual.

The production example adds [pressure_signal](JP/pressure_signal.json), an L3 that reads
the same-day residual and emits its cross-sectional z-score. Set `alpha: pressure_signal`
in a copy of the workspace YAML to include it. See [regional submissions](../examples/README.md)
to register and run all three versions from the production manifest.

## Use an external workspace

Copy the [workspace YAML](../configs/alpha/workspace_tiny.yaml) and the paired files in [JP](JP/)
to your own project, retaining `alphas/JP/`. Supply the copy with `-c`, your `alphas/` root
with `--alpha-dir`, and the shared read-only descriptor with `--dataset`. Absolute paths work
from any directory where the engine is importable. Put `work_dir` outside both input trees.
No changes to the framework checkout or Git submodules are needed.

Each JSON `name` must match its filename and sibling Python module. Define one `Alpha` subclass
per module. Omit `region` to inherit the folder code. A conflicting region (including `DEFAULT`)
raises `AlphaMetaError`. Only the dataset's market is loaded. The engine imports trusted Python
even during `--dry-run`, validates all pairs and their declared links, and runs only the YAML
`alpha` and its dependency chain. [TW](TW/) and [CN](CN/) are empty starting points.

## Standalone fixture examples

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
