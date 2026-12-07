# ADR-0003: Two-Phase Maker Lifecycle Behind a Realistic PaperExecutor Seam

- **Status:** Accepted

## Context

Polymarket charges `weather_fees` to spread-crossing taker orders while passive `Post-Only` `Maker Order` quotes trade at `0%` maker fee. Additionally, Polymarket compliance geoblocks currently restrict live `POST /order` execution from `RU` while keeping public `Gamma` and `CLOB` market-data streams accessible. Operating a `$100` reference bankroll across Asian, European, and American timezones requires capital recycling without waiting for daily settlement.

## Decision

1. Model `Bucket` contracts as a two-phase intraday lifecycle: `Premarket Entry` (passive `Post-Only` maker quotes when `Edge >= 5¢`) followed by `Intraday Repricing` (taking profit on convergence or cutting exposure as live `Routine METAR` readings arrive).
2. Place all order execution behind a narrow `Executor` interface and run V1 24/7 against live `CLOB` books through a realistic `PaperExecutor` that fills passive orders **only** on opposing touch or trade-through.
3. Pair autonomous paper execution with deduplicated Telegram/Web Terminal operator signals and strictly prohibit any geo-restriction circumvention.

## Alternatives Considered

- **Immediate taker-only execution:** Rejected because `weather_fees` and spread crossing erode expected `Edge` on small-margin temperature buckets.
- **Naive midpoint-fill backtesting:** Rejected because assuming instant fills at midpoint severely overstates maker strategy performance.

## Consequences

- Zero compliance or credential risk in the public repository while generating realistic fill-rate, `Closing Line Value (CLV)`, and PnL telemetry.
- Swapping `PaperExecutor` for a compliant live executor later requires changing only the adapter behind the `Executor` seam.
