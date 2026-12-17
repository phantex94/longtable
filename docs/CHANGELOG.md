# Changelog of design / plan documents

Edits here never change the business contract, acceptance thresholds or reference/; each line gives the reason.

## 2026-12-17 — LTQE-2 (S2 Barra)
- IMPLEMENTATION_PLAN.md §3: added an implementation note (where the Barra code lives, pure-Python dependency rule,
  YAML configs, acceptance command). Reason: frank's instructions of 2026-12-17 (pure Python; every parameter from
  YAML; docs match code). No contract, threshold or reference change.
- quant_engine/README.md: `AlphaSpec.anchor` may be a tuple (union axis) and `Engine.stage_ms` records per-day
  stage timings. Reason: the Barra basis needs the full risk axis while output keeps alpha ids; paired stage timings.
