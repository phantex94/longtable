# Decisions, assumptions and open items

Shared log: LTQE-1 (core) writes the first entries; LTQE-2 / LTQE-3 / D append below.

## LTQE-1 — S0 + S1 core (2026-12-17)

| # | Topic | Decision | Status |
|---|---|---|---|
| D1 | `max_fallback_depth` is null in config/lab.json | No cap enforced; every receipt carries `release_gate: ["max_fallback_depth_unset"]`, so no output is release-approved until a business number is set | decided by frank; number still OPEN |
| D2 | T-09 / T-10 / T-14 scope | Core variant must PASS here; `model` / `gram` variants stay NOT_RUN, owner LTQE-3 | decided by frank |
| D3 | pyarrow | Network installs are blocked in this session; the uv cache holds pyarrow 26.0.0 for cp313 only as an unpacked archive, so it was repacked as a local wheel in the task temp folder and installed offline (26.0.0, satisfies `>=14`; requirements-dev resolves 26.0.1, not cached). Core uses Polars only. Version recorded in results/core/run_manifest.json | decided by frank; done |
| P2 | Full snapshot whose manifest time is legal but some rows carry a later `available_time` | Late rows are dropped and counted (`late_rows_dropped`); the partition stays ready | provisional, approved |
| P3 | Revision seen by later windows | As-of the current DI cutoff (r1 once known) for new outputs; committed outputs are never rewritten | provisional, approved |
| P4 | Fallback target itself QUARANTINED / not FRESH | Requested day is UNAVAILABLE with note `fallback_target_not_fresh`; a quarantined value is never carried | provisional, approved |
| P5 | Sparse source event missing after its expected availability | Still an as-of carry-in, no schedule-based fallback in S1. A known but corrupt event does cause a fallback (`corrupt_partition`); the carry-in reads up to the source's shifted file day | provisional, approved |
| P6 | Intent `task` placeholder | Written as `LTQE-1-s1-temporal-core` | decided by frank |
| P7 | results/ ownership | A creates results/DECISIONS.md and owns results/core/; B, C, D append here | approved |
| P8 | `.gitignore` edit makes its line in MANIFEST.sha256 stale | Not regenerated (seed file; no-hash rule); flagged only | approved |
| P9 | Python / venv | `.venv` in the worktree (gitignored), Python 3.13.18 via uv, installed offline from the uv cache | approved |
| P10 | Repo check | `pyproject.toml` makes `python -m pytest` run tests/ + checks/; it must be run with `.venv/bin/python` (system python3 is 3.15 without numpy) | approved |
| P11 | Corrupt partition | Detected in preflight (footer unreadable or row count differs from manifest) → `corrupt_partition`, handled like a missing partition (fallback), not quarantine | assumption |
| P12 | Parent quarantined at runtime | Child falls back with `parent_degraded` exactly like a planned parent degradation: the chain continues (depth + 1) through earlier fallbacks; UNAVAILABLE only if there is no legal predecessor | assumption |
| P13 | Training day whose L1 feature day is not FRESH (fallback, unavailable or quarantined) | `EXCLUDED` / `feature_degraded`; every required L1 is checked, the list is mandatory; the calendar slot stays, no row is reused | follows lab.json `training_fallback_policy` |
| P14 | Snapshot label and idempotency | The snapshot label defaults to the fixture folder name and must be unique per frozen manifest within one store; a committed receipt is reused only with the same operator version (else `content_conflict`) | assumption |
| P15 | Engine cache | A day computed to confirm its status is kept in memory until committed; fine at tiny/dev, to be bounded before realistic scale (D) | open for D |
| P16 | Effective vs manifest-level plans | `resolve_day` / a bare `Planner` give manifest-level plans; only `Engine.planner` confirms FRESH days by content (quarantine, runtime parent degradation) and marks plans `effective`. `resolve_training_day` refuses non-effective feature plans | assumption |
| P17 | Label absent at fit cutoff | `label_not_mature` only when a committed label exists but is not yet available; missing/corrupt keep their own reason so a fit can refuse on a data fault | assumption |
| P18 | Receipt lookup cost | `OutputStore.receipt()` re-reads receipts.jsonl on every call; fine at tiny, to be indexed before realistic scale (D) | open for D |
