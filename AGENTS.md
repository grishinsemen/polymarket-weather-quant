# AGENTS.md

Polymarket Daily Weather Quant Engine & Pro Terminal (`backend/` Python 3.11 + FastAPI + LightGBM, `frontend/` Next.js + React).

## Navigation & Standards Pointers

- **Domain vocabulary:** Read `GLOSSARY.md` before naming types, modules, API fields, or tests.
- **Experiment history & `.scratch/` R&D (mandatory before proposing ideas):** Before proposing any new brain, strategy, or execution hypothesis, read `docs/experiments/README.md` **and** check the most recent folders/reports under `.scratch/` (e.g. `.scratch/brain-v5-wn3spread/`, `.scratch/brain-v5-c2/`, `.scratch/v66-lowest-ab/`, `.scratch/v655-ab/` — sort by modification time). They contain full 90d walk-forward tables, 5m baked A/B JSONs, forensics, and already-killed branches; never re-test killed ideas without a clear paradigm change.
- **Architectural trade-offs:** Read `docs/adr/` before altering station eligibility, data sources, execution rules, or backend/frontend boundaries.
- **Runtime wiring & `app.state`:** Read `docs/architecture/runtime-wiring.md` before adding routers, background workers, or `app.state` services.
- **Code review standards:** Read `CODING_STANDARDS.md` during `/code-review` (mechanical import/SQL/env checks are enforced automatically by `backend/tests/test_09_architecture_guardrails.py`).
- **Live diagnostics:** Check `logs/backend.log` and `logs/frontend.log` when investigating local server errors.

## Verification & Environment Rules

- **Single verification command:** Run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check.ps1` (runs backend `pytest` + architecture guardrails, `tsc --noEmit`, and frontend `vitest`).
- **Windows PowerShell 5.1:** Chain commands with `;` under `$ErrorActionPreference = 'Stop'` and check `$LASTEXITCODE` (never use `&&`); pipe multi-line Python snippets via `@' ... '@ | .\.venv\Scripts\python.exe -`.
- **Subagent quota discipline:** Launch at most one heavy `self` implementer subagent at a time and commit green TDD slices frequently inside worktrees.
- **5m A/B replays (mandatory):** Run every 5m A/B replay through baked bundles in `replays/bundles/` and `replays/run_baked_ab.py`. Do not use the slow `run_replay` / `execute_replay_isolated` / `run_batch.py` for mass A/B.
  1. First check which 5-day segments and brain layers (`probs_<model>.pkl.gz`) are already baked.
  2. Only the brain is missing: add it with `replays/bake_bundle.py --bundles <dir> --add-model <model>` (orderbook layers stay untouched).
  3. A segment is missing: bake it with `replays/bake_bundle.py --start ... --end ... --models <model>`.
  4. Shortcut: `run_baked_ab.py --auto-bake` (with `--bundles` or `--start/--end`) does steps 1–3 itself.
  5. Replay-only freshness: `run_baked_ab.py` defaults to `--stale-feed-seconds 900.0` (matches the unified Dec Parquet archive cadence for `dec2_17` / `dec19`; pass `0` to keep the manifest `30s`, or `180` for `dec2_7` standalone). Starting `2026-12-22+`, clean ~60–67s Parquet cadence allows testing stricter replay thresholds. LIVE WebSocket stays `30s`; never compare runs with different `stale_feed_seconds`.
  6. After any change to the replay engine, strategy engine or executor, re-check parity (`backend/tests/test_44_baked_replay_parity.py`).

## Non-Negotiable Domain Guardrails

- **Temporal integrity:** Build ML features strictly from archived forecasts (`historical-forecast-api.open-meteo.com`) and observations with `timestamp < decision_time`, using chronological splits (`train_end < val_start < test_start`).
- **Exact station truth:** Query ensembles at ICAO runway coordinates/elevation; accept routine `METAR` observations (including `RMK` tenths) and discard `SPECI` reports.
- **Realistic paper execution:** Fill `Post-Only` maker orders only on opposing `CLOB` touch or trade-through; enforce `0.2x` Fractional Kelly, `$5` per `Bucket`, `$8` `City Exposure`, and `40%` `Intraday Cash Reserve`.
- **Sanctioned APIs only:** Use documented public endpoints (`gamma-api`, `clob`, `open-meteo`, `aviationweather.gov`, `mesonet.agron.iastate.edu`) with zero geo-restriction circumvention.

## Agent skills

### Issue tracker

Issues and specs live as local markdown files under `.scratch/<feature-slug>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default canonical triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.
