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
- New `operators/<name>` and `models/<name>` packages receive automatic sibling isolation.
- Shared helpers used across siblings must be sunk into Layer 0 (`quant_engine/utils/`).

## 2. Mandatory Verification Suite

Run in proportion to the change, and run the full suite before finishing:

```bash
# Layer boundaries & model lifecycle contract
python -m pytest -q tests/test_architecture_layers.py tests/test_lifecycle.py

# CLI validation & every command literal in all .md / .yaml docs
python -m pytest -q tests/test_cli.py tests/test_docs_cli.py

# Agent context, skill wiring & guide CLI
python -m pytest -q tests/test_agent_ops.py

# Full test suite
python -m pytest -q

# Mandatory acceptance (61/61 IDs; restores results/REPORT.md if only verifying)
python -m quant_engine acceptance -c configs/acceptance/tiny.yaml --dry-run
python -m quant_engine access workload -c configs/access/workload_tiny.yaml --dry-run
```

## 3. Repository Hygiene & Guardrails

- **No doc/code drift**: every `python -m quant_engine ...` literal inside any `.md` or `.yaml` file (outside `references/`, `data/`, `results/`, `docs/CHANGELOG.md`, `results/DECISIONS.md`) is executed with `--dry-run` by `tests/test_docs_cli.py`. Cheap `tiny` examples are executed for real.
- **Ownership guard**: write only to `.quant_engine_owned` directories (`quant_engine/owned.py`); never clear non-empty unowned folders.
- **Config validation**: all parameters come from YAML validated strictly via `quant_engine/utils/config.py`; unknown/missing/mistyped fields exit `2` naming `<file>: <dotted.field>`.
- **Immutability of gates**: never modify seed data, independent reference oracles, or thresholds in `acceptance/test_matrix.csv` to make tests pass.
- **Preserve reports**: after running `acceptance -c configs/acceptance/tiny.yaml` purely as verification, restore `results/REPORT.md` (`git checkout -- results/REPORT.md`).
- **Separate release gates**: always report `parity_ok` (research tolerance) and `bitwise_ok` (strict bitwise) separately; strict production stays `NOT_APPROVED` until formal release gates close.
- **Clean commits**: pure Python stack (no Rust/C/Cython); no local absolute paths, hostnames, internal board IDs, or hashes in committed files.
