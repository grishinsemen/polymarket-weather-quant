# ADR-0004: Dedicated FastAPI Engine + Next.js Pro Terminal Architecture

- **Status:** Accepted

## Context

The system must run a continuous 24/7 ingestion, probability modeling, and paper-execution loop over live `CLOB` WebSockets and aviation weather feeds while simultaneously providing operators with a responsive, high-density trading UI (11-`Bucket` orderbook X-ray, ensemble fan charts, live `METAR` trajectory, and `Experiment Replay` comparison lab).

## Decision

1. Split the system into two decoupled tiers:
   - An asynchronous Python `FastAPI` backend (`SQLite` for operational state/orders/positions + `Parquet` for historical ML datasets and book snapshots + Telegram radar bot).
   - A standalone `Next.js` + `React` + `TypeScript` dark web terminal consuming typed REST contracts and a throttled `/ws/stream` WebSocket feed.
2. Keep backend routers thin and place domain logic in dedicated service modules (`CODING_STANDARDS.md`).

## Alternatives Considered

- **Streamlit / Dash monolith:** Rejected because blocking Python UI reruns interfere with 24/7 WebSocket ingestion and limit custom orderbook X-ray visualization.
- **Server-rendered Jinja templates:** Rejected due to poor ergonomics for real-time orderbook updates and interactive replay charts.

## Consequences

- 24/7 data ingestion and paper execution remain completely decoupled from browser sessions and UI rendering.
- Requires maintaining a typed API contract between Python and TypeScript (addressed via FastAPI OpenAPI export and CI `tsc --noEmit` + `vitest` checks).
