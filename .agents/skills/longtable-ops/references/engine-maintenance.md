# Sub-Space 5: Engine Maintenance & Acceptance

Use when adding or modifying code under `quant_engine/`, adding a new operator/model/CLI command, fixing bugs, or running mandatory acceptance gates.

## 1. 4-Layer Architecture & Sibling Isolation (`docs/ARCHITECTURE_LAYERS.md`)

Imports point from caller to dependency. Alpha levels (`L1 -> L2 -> L3`) are same-day data flow and are independent of package layers.

| Layer | Owns | Allowed Imports |
|---|---|---|
| **0 · Backbone** | `__init__`, `access`, `alignment`, `api`, `catalog`, `owned`, `planner`, `profiling`, `projection`, `records`, `runtime`, `segmented`, `storage`, `temporal`, `utils` | Backbone only |
| **1 · Lifecycle** | `lifecycle` | Backbone, Lifecycle |
| **2 · Operators** | `operators/barra`, `operators/multivalue` | Backbone + own operator package ONLY (no `lifecycle`, no siblings) |
| **2 · Models** | `models/ridge`, future `models/<name>` | Backbone, Lifecycle + own model package ONLY (no siblings) |
| **3 · Assembly** | `__main__`, `acceptance`, `benchmark`, `book`, `chain`, `cli`, `config`, `eval`, `evidence`, `registry`, `report`, `scale` | All layers |

### Boundary Rules Checked by AST Guard (`tests/test_architecture_layers.py`)
- Visits every `.py` file in `quant_engine/`, including `__init__.py`, nested imports, and `TYPE_CHECKING` branches.
- Resolves literal calls to `importlib.import_module`, `__import__`, and `importlib.__import__` (including module/function aliases).
- New top-level modules **must** be explicitly assigned a layer in `tests/test_architecture_layers.py`.
- `access.bench.__main__` and `access.parity.__main__` are assigned Layer 3 entry points.
- New `operators/<name>` and `models/<name>` packages receive automatic sibling isolation.
- Shared helpers used across siblings must be sunk into Layer 0 (`quant_engine/utils/`).

### Fallback Observability (`quant_engine/utils/fallback_logging.py`, Layer 0)
- Regional events and warnings carry `region`, `model_id` and `factor_count`. Match `commit_seq` only within one `store/<region>/alpha/` directory.
- Dependency: `loguru>=0.7,<0.9` in `requirements-dev.txt` (isolated `Logger(core=Core())` sink writing to stderr; never pollutes app sinks or CLI JSON stdout).
- Contract: called only after a receipt is durable under the store lock (`OutputStore._commit_batch`). Newly committed alpha `FALLBACK` receipts emit one stderr `WARNING` and append one UTF-8 JSON line to `fallback.jsonl` beside `receipts.jsonl` (`<work_dir>/store/alpha/fallback.jsonl` for `pipeline`/`daily`/`backfill`).
- Reuse & Dask accounting: `operation()` summarizes distinct reused outputs (excluding outputs newly committed in the same call) once as `FALLBACK reuse count=N` without appending; `@fallback_logging.worker` + `gather()` merge worker counts back into the driver even for synchronous Dask.
- Hook sites: `storage.py`, `runtime.py`, `cli.py`, `chain.py`, `book.py`, `utils/execution.py`, `lifecycle/execution.py`.
- Authority invariant: `receipts.jsonl` remains the sole visibility authority; audit write failures log to stderr and replay does not backfill missing `fallback.jsonl` entries. Join events to receipts via `commit_seq`. Query recipes live in `quant_engine/README.md`.

## 2. Engineering Discipline & Code-Budget Guardrails

1. **Minimal code budget**: Target `<= 300` net LOC under `quant_engine/` and `<= 150` net LOC under `tests/` per typical feature/refactor PR; prefer extending existing modules or at most one flat helper module over multi-file mini-frameworks.
2. **Reject premature defensive hardening**: Avoid speculative crash-recovery/power-loss test suites, dual-format legacy shims for nonexistent production stores, and redundant parallel ledgers unless explicitly requested.
3. **Tiered / targeted-first verification**: Normal PRs run `python -m pytest -q -m "not slow"` on touched/new tests plus `tests/test_architecture_layers.py`, `tests/test_docs_cli.py`, and `tests/test_agent_ops.py`. Reserve full `python -m pytest -q` and `python -m quant_engine acceptance -c configs/acceptance/tiny.yaml` for Layer 0 PIT/storage core changes or milestone releases.
4. **Unified equivalence standard (`O2` closed)**: Exact semantic/key/status/mask + numeric tolerance + cross-sectional Pearson correlation (`>= 0.999999`). `bitwise_equal` is diagnostic-only; `D1` (`max_fallback_depth`) remains open.
5. **Compact ledger, projected reads & non-math tags**: Store static contracts once per `(alpha_id, spec_rev)` in `specs.json`, compact `{first, last, count, rev}` source windows and lightweight L2 parent refs in `receipts.jsonl`, prune L2/L3 parent columns via `pl.scan_parquet`, and keep controlled tags (`configs/taxonomy/tags.yaml`, `alpha_dictionary.json`) strictly outside math conflict keys so re-tagging never triggers recomputation.

## 3. Mandatory Verification Suite

Run in an isolated venv (`python -m pip install -r requirements-dev.txt`, which installs `loguru>=0.7,<0.9`):

```bash
# Layer boundaries & model lifecycle contract
python -m pytest -q tests/test_regions.py tests/barra/test_regional_basis.py
python -m pytest -q tests/test_architecture_layers.py tests/test_lifecycle.py

# CLI validation, fallback audit/replay & every command literal in all .md / .yaml docs
python -m pytest -q tests/test_cli.py tests/test_docs_cli.py
python -m pytest -q tests/test_cli.py -k timing_fallback

# Agent context, skill wiring & guide CLI
python -m pytest -q tests/test_agent_ops.py

# Fast development suite
python -m pytest -q -m "not slow"

# Full suite including multiprocess replay, end-to-end and large workloads
python -m pytest -q

# Mandatory acceptance (61/61 IDs; run in a disposable checkout or restore results/REPORT.md)
python -m quant_engine acceptance -c configs/acceptance/tiny.yaml --dry-run
python -m quant_engine access workload -c configs/access/workload_tiny.yaml --dry-run
```

## 4. Repository Hygiene & Guardrails

- **No doc/code drift**: every `python -m quant_engine <command>` literal inside any `.md` or `.yaml` file (outside `docs/archive/`, `data/`, `results/`, `docs/CHANGELOG.md`, `results/DECISIONS.md`) is executed with `--dry-run` by `tests/test_docs_cli.py`. The full suite executes selected `tiny` examples in a temporary project.
- **Ownership guard**: write only to `.quant_engine_owned` directories (`quant_engine/owned.py`); never clear non-empty unowned folders.
- **Config validation**: all parameters come from YAML validated strictly via `quant_engine/utils/config.py`; unknown/missing/mistyped fields exit `2` naming `<file>: <dotted.field>`.
- **Immutability of gates**: never modify seed data, independent reference oracles, or thresholds in `acceptance/test_matrix.csv` to make tests pass.
- **Preserve reports**: run `acceptance -c configs/acceptance/tiny.yaml` in a disposable checkout, or restore `results/REPORT.md` (`git checkout -- results/REPORT.md`) if verifying in place.
- **Unified equivalence & release gate**: `O2` is closed — unified equivalence checks semantic/mask exactness + numeric tolerance + cross-sectional Pearson (`>= 0.999999`), while `bitwise_equal` / `bitwise_ok` is diagnostic-only; strict production stays gated on `D1` (`max_fallback_depth`).
- **Clean commits**: pure Python stack including Loguru (`loguru>=0.7,<0.9`, no Rust/C/Cython); no local absolute paths, hostnames, internal board IDs, or hashes in committed files.

## 5. Supplementary Wiki (Developer Path)

Human-oriented Chinese walkthroughs (code + `docs/ARCHITECTURE_LAYERS.md` remain authoritative; Wiki lags PR #17 fallback logging): `https://github.com/phantex94/longtable/wiki` (`Developer-Architecture`, `Developer-Call-Chains`, `Developer-Extending-and-Testing`).
