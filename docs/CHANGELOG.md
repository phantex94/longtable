# Changelog of design / plan documents

Edits here never change the business contract, acceptance thresholds or reference/; each line gives the reason.

## 2026-12-17 — LTQE-2 (S2 Barra)
- IMPLEMENTATION_PLAN.md §3: added an implementation note (where the Barra code lives, pure-Python dependency rule,
  YAML configs, acceptance command). Reason: frank's instructions of 2026-12-17 (pure Python; every parameter from
  YAML; docs match code). No contract, threshold or reference change.
- quant_engine/README.md: `AlphaSpec.anchor` may be a tuple (union axis) and `Engine.stage_ms` records per-day
  stage timings. Reason: the Barra basis needs the full risk axis while output keeps alpha ids; paired stage timings.

## 2026-12-17 — LTQE-3 (S3 Ridge)
- AGENTS.md: new section 实现约束 (pure Python; one CLI + YAML parameters; docs change with code). Reason: frank's
  instructions of 2026-12-17 govern every later implementation. No contract, threshold or reference change.
- docs/LT-TC02 §5.1: added how the listed assets map to the store's artifact kinds (fit-attempt commit marker,
  receipt `model_ref`). Reason: the schema is now implemented; readers need the real names.
- docs/LT-TC02 §10: replaced the planned `mock.generate_daily` / `benchmark_ridge.py` commands with the implemented
  ones and marked the lab/ tree as a draft. Reason: the old commands never existed.
- IMPLEMENTATION_PLAN.md §4: implementation note (module, YAML configs, acceptance command, evidence folder).
- quant_engine/README.md: operator provenance → receipt `model_ref`, `Reason.MODEL_NOT_READY` runtime fallback,
  incremental receipts index, oldest-first fallback chains, `--case ridge`. Reason: core changes made for S3.
