# Submit and run regional alphas

Run these commands from the framework root. The three example backends are ordinary
directories. In production each is a separate Git checkout. A shared
[registry_index.json](registry_index.json) points to those checkouts using paths
relative to the index file. No Git submodules or service are needed.

Each checkout has the following layout. `region.yaml` binds the dataset's calendar,
decision clock and ordered Barra factors. The example datasets use identity instrument
mapping, so the optional symbol master is unused.

```text
region.yaml
alphas/<L1|L2|L3>/<owner>__<name>/<version>/
    alpha.py
    alpha.json
    submission.json
production/prod_manifest.yaml
```

## Run the approved JP example

```bash
python -m quant_engine mock dataset -c configs/mock/dataset_tiny.yaml
python -m quant_engine registry sync --backend examples/mock_backend_JP examples/mock_backend_TW examples/mock_backend_CN --registry examples/registry_index.json
python -m quant_engine guide dictionary --registry examples/registry_index.json --tag economic_driver=short_interest
python -m quant_engine prod plan -c configs/prod/tiny_jp.yaml
python -m quant_engine prod backfill -c configs/prod/tiny_jp.yaml --start 2023-02-13 --end 2023-02-16
python -m quant_engine prod daily -c configs/prod/tiny_jp.yaml --date 2023-02-17
python -m quant_engine guide dictionary --store data/prod/tiny_jp/store/JP/alpha --tag economic_driver=short_interest
```

Expect twelve fresh receipts from the first four sessions and three from the final day.
Inspect [the JP manifest](mock_backend_JP/production/prod_manifest.yaml) or its equivalent
[tiny config](../configs/prod/tiny_jp.yaml). Each path in a production manifest resolves
from that manifest's directory. The two files address the same production state.

| Level | Registered version | Same-day output |
|---|---|---|
| L1 | `JP/demo__short_pressure@1` | `pressure` and `pressure_rank` from DI−1 prices and short interest |
| L2 | `JP/demo__neutral_pressure@1` | Barra residual of `pressure` against the DI−2 basis |
| L3 | `JP/demo__pressure_signal@1` | Cross-sectional z-score of the residual |

Each level commits before the next starts. The L2 Parquet scan selects the keys,
`pressure` and its provenance marks. The sibling rank column stays on disk.
The store adds the effective mode to the L2 identity, so the field in the final
query is `JP/demo__neutral_pressure@1:finite.pressure`. The registry addresses
the submitted code as `JP/demo__neutral_pressure@1.pressure`.

## Submit a new version

Use a fresh directory for this exercise. Keep the generated dataset read-only.

```bash
mkdir -p data/review/JP
cp examples/mock_backend_JP/region.yaml data/review/JP/
python -m quant_engine alpha submit --alpha alphas/JP/short_pressure.json --owner research --backend data/review/JP --registry data/review/registry_index.json --dataset data/mock/dataset_tiny/base/dataset.json --status staged
python -m quant_engine alpha promote --alpha JP/research__short_pressure@1 --backend data/review/JP --registry data/review/registry_index.json --status approved
```

The backend now contains `alphas/L1/research__short_pressure/1/` with the original
pair as `alpha.py`, `alpha.json` and a new `submission.json`. To submit a change, bump
the JSON version in the workspace. An existing version cannot be overwritten.
Submit parents first. Unqualified parent names refer to the same owner. Use
`owner__name` in the declaration and the read for a different owner's group.
When there are several versions of a same-owner parent, keep the matching sibling
JSON in the workspace. The registry records the parent version used at submission.
The manifest pins the versions used in a production or shadow run.

- Use reviewed Python only. The AST gate flags direct file I/O and dynamic loaders.
  Python executes during validation, including dry runs, without a sandbox.
  Each module is named `qe_alpha_<region>_<owner>__<name>_<version>`.
- Submission checks the region, column schemas, [controlled tags](../configs/taxonomy/tags.yaml),
  declared links and single local `Alpha` subclass. Supplying `--dataset` also checks
  the clock, ordered model and source fields and runs the existing three-way PIT
  and parity check in temporary stores. A failed parity check blocks submission.
  The check records bitwise equality separately. `--dry-run` skips computation and publication.
- The default status is `staged`. Direct submission as `approved` is supported.
  Promotion changes the submission record and index, leaving both source files intact.
  Only `staged → approved → deprecated` transitions are allowed. Optional
  `--eval-ref` and `--eval-status` record an external assessment.
- Review and commit the files in the appropriate Git checkouts. Sync one or more
  backends after checkout changes. Sync retains other regions. If interrupted between
  publishing a version and replacing the index, run sync against the backend again.
  After a tag-only edit, sync and replay to refresh the dictionary without new receipts.

## Plan, run and recover

Set `production_id`, `region`, `dataset`, `backend`, `registry` and an empty or engine-owned
`store_root` separate from the inputs. Declare all three level lists. Use exact
`alpha_id` values, one version per producer. Each L2 `inputs` list must match the
declared parent fields and selected L1 versions exactly. L3 reads the selected L2
fields and may spell them out in `inputs`. An L1 `barra_decomp.mode` sets the policy
for its Barra L2 child. Choose `finite`, `nonzero` or `padding`, or omit it to inherit
the region default.

The single-process runner applies `execution.raw_budget_mb` to every new reader.
Optional settings include `block_days` (default 20), `read_mode` (`shared_day`
by default, also `shared_rings` or `independent`) and `max_fallback_depth`.
A backfill without bounds uses all decision sessions after the required history.
Daily requires a single trading session. A staged version is allowed only for
`prod plan --allow-staged`. Execution checks approval again.

Under `<store_root>/<production_id>/`, inspect the following files.

- `prod_state.json` freezes the dataset, resolved versions, field graph and fallback depth
  before the first output commit. Match each resolved `spec_ref` and binding to
  `specs.jsonl`. The state also shows the approval status at the last plan or execution.
  Each sleeve lists the fields with that effective `economic_driver`. Its `fresh_pct` is the
  share of field-days with a fresh receipt in the latest run. A first plan has no measurements.
- `store/<REGION>/alpha/` holds Parquet, `specs.jsonl`, `receipts.jsonl` and `alpha_dictionary.json`.
  A new fallback also appends to `fallback.jsonl`. Receipts determine visibility.
- `runs/` holds the manifest text, invocation and result for each YAML job.

Re-run the same dates to reuse matching commits or resume a partially completed day.
For a shadow run, copy the manifest alongside the original, give it a new
`production_id`, select the new version and update its downstream field references.
The original store stays available for comparison. The [TW](mock_backend_TW/region.yaml)
and [CN](mock_backend_CN/region.yaml) skeletons include regional declarations.
Supply a matching base, submit local alphas and add the region's production manifest.
