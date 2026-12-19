# Engine dependencies

An import points from the caller to its dependency. A higher layer can use any lower layer, subject to the operator rule below. The Alpha levels L1, L2 and L3 describe data flow within a day and are independent of these package layers.

| Layer | Owns | May use |
|---|---|---|
| 0 · Backbone | `api`, records, calendar and PIT, catalog, alignment, planner, runtime, storage, projection, profiling, owned directories, segmented blocks, `access/` and `utils/` | Backbone |
| 1 · Lifecycle | `lifecycle/` owns sample selection, refits, candidates, pins, inference and execution order | Backbone and lifecycle |
| 2 · Operators | `operators/barra/` and `operators/multivalue/` | Backbone and the operator's own package |
| 2 · Models | `models/ridge/` and future model packages | Backbone, lifecycle and the model's own package |
| 3 · Assembly and evaluation | CLI, registry, configuration, book, chain, scale, benchmark, acceptance, evidence, report and `eval/` | All layers |

Keep shared code below all its callers. For example, `utils.execution` runs a set of groups on an Engine, while `book` constructs the specific Barra groups. The CLI registers lazy adapters in `registry.COMMANDS`. Acceptance uses `acceptance.CASES` for individual cases. The two original Access developer commands retain CLI-only `__main__` entry points that delegate to `eval/access/`.

## A combined day

1. `chain.lab_of` supplies a factory for extra L1 specs. Every Engine gets its own Barra runner with shared basis state. The lifecycle combines those specs with the configured feature groups, one prediction per series and the final mean in one `Dag`.
2. The Engine resolves raw sources through the Data Family registry, calendar and manifest. The L1 operators read through the context. The model consumes the committed feature groups at that same use day. Extra L1 groups share the planner and reads without becoming training features.
3. The fit lane advances the schedule. The infer lane can only use a model effective at the requested day. The backbone applies whole-group fallback and preserves the original provenance.

## Adding a model

Start with [the executable dummy model](../tests/test_lifecycle.py). It uses a synthetic fixture, one feature group and an expanding series. A new model can use the same path with two methods.

- `Trainer.fit(samples, request)` receives the eligible days in order. Each `TrainingRows` carries a date, aligned feature matrix, label vector and weight vector. The trainer owns row-level numerical policy. Return a `Candidate` with a Polars frame that can round-trip through Parquet. The model can choose its own columns.
- `Predictor.predict(features, model)` receives an ordered feature matrix and a copy of the pinned frame. Return one value per row. The predictor gets no Engine, training context or store. It must use the supplied snapshot and remain safe for concurrent inference.

Pass both to `Lifecycle` with the fixture, output root, family name, `TrainingConfig` and series. Use distinct series identities and bind all model parameters in the series policy. The row adapter reads the declared label and weight families' `y` and `w` fields. Use `run_full`, `run_incremental` or `run_sharded` from `quant_engine.lifecycle`. A trainer with reusable sufficient statistics can specialize `TrainingLifecycle` as Ridge does. Ridge retains its daily Gram cache, batched reads and commits, window checkpoint and canonical reduction.

### Invariants shared by both paths

- `Schedule` chooses anchors after warmup. For anchor *a*, the final eligible sample day is `prev_td(prev_td(a, 1), gap)`. Retries keep the same window and check actual availability at the new cutoff.
- The lifecycle rejects feature groups and extra L1 sources that use a declared label or weight family or a family with `sample_day_training_only` grain. This check precedes partition reads.
- Every eligible sample day *t* requires fresh, committed L1 receipts for `next_td(t, 1)`. On a partial run, the fit lane commits missing historical feature groups through the Engine before handing rows to the trainer.
- Degraded feature days are explicitly excluded. Missing training inputs block the attempt. A later cutoff can complete it without backdating the model.
- `CandidateStore` writes the model, then the effective pin. The final fit attempt commits visibility. A candidate alone cannot serve predictions. Replays validate the bound series policy and the frozen input versions.
- `ModelBook` checks manifest metadata and reads only attempts, pins and model artifacts. `InferIsolation` checks feature order before prediction. Inference never opens training partitions, prepares statistics or calls fit.

## Checking the boundary

Run `python -m pytest -q tests/test_architecture_layers.py tests/test_lifecycle.py` for the dependency rules and model example. The AST test visits every engine Python file, including package initializers, nested imports and type-only branches. New top-level modules need a layer assignment. New model and operator packages automatically receive sibling isolation.

The guard checks literal calls to `importlib.import_module`, the built-in `__import__` and `importlib.__import__`, including module and function import aliases. It resolves relative names against the explicit `package` argument for `import_module`. For `__import__`, it uses `level` and the supplied globals dictionary's `__package__`, falling back to `__name__` and the presence of `__path__`. Calls using `globals()` use the caller's package. Computed names, computed package anchors and alias reassignment require separate review.

Run `python -m pytest -q` and `python -m quant_engine acceptance -c configs/acceptance/tiny.yaml` for integration. Acceptance writes local evidence and regenerates the report in its output directory. Use a clean disposable checkout to keep prior benchmark evidence intact.
