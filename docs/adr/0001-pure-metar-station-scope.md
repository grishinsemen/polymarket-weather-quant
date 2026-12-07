# ADR-0001: Restrict V1 Scope to Pure ICAO METAR Stations

- **Status:** Accepted

## Context

Polymarket daily weather markets settle against different meteorological authorities depending on the city: most markets (Paris `LFPB`, Seoul `RKSI`, Munich `EDDM`, Busan, London, Miami, Lucknow, etc.) settle strictly on routine hourly ICAO airport `METAR` reports while explicitly disqualifying unscheduled `SPECI` reports, whereas a few markets (such as Hong Kong) settle on local non-METAR observatories with incompatible schemas and update rules.

## Decision

1. Restrict V1 scope strictly to pure ICAO `Routine METAR`-settled `Weather Event` markets.
2. Parse the exact 4-letter ICAO `Station` code, runway coordinates/elevation, and `Remark Tenths` (`RMK T-group`) precision rules from each event's settlement specification.
3. Quarantine non-METAR or ambiguously worded contracts automatically into `quarantined_events` rather than guessing oracle semantics.
4. Query all numerical weather ensembles at exact airport runway coordinates/elevation rather than generic city centers.

## Alternatives Considered

- **Support all city markets via custom per-observatory scrapers:** Rejected for V1 due to high maintenance overhead, inconsistent historical archives, and elevated oracle-mismatch risk.
- **Use generic city-center weather forecasts:** Rejected because microclimate offsets between city centers and airport runways introduce systematic settlement bias.

## Consequences

- Training targets, live intraday sensor tracking, and exchange settlement rules match 1:1.
- Some non-METAR markets are intentionally excluded in V1, eliminating hidden oracle risk at the cost of a slightly smaller universe of tradeable events.
