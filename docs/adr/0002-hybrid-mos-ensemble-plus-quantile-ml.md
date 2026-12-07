# ADR-0002: Hybrid 3-Layer Ensemble Core + Leak-Free Quantile ML on Top Stations

- **Status:** Accepted

## Context

Training deep neural networks across every city with limited market history risks severe overfitting and temporal data leakage if post-factum reanalysis data is mixed into training features. At the same time, raw physical NWP ensembles exhibit systematic station-specific offset and spread errors (Model Output Statistics / MOS).

## Decision

1. Use a transparent 3-layer baseline across every eligible `Station`: ~120 physical trajectories (`ECMWF + GFS + ICON`), a rolling 30–45 day `Station Bias` correction, and intraday Bayesian `Routine METAR` cutoff/trend conditioning.
2. Layer a Quantile GBDT (`LightGBM` / `CatBoost`) MOS model on the top 6–8 highest-volume `Station` markets to capture non-linear local error patterns (wind, cloud cover, humidity, diurnal/seasonal effects).
3. Enforce strict temporal integrity: train only on archived forecasts (`historical-forecast-api.open-meteo.com`) paired with archived `report_type=3` `Routine METAR` observations (`Iowa State Mesonet`) under chronological splits (`train_end < val_start < test_start`).

## Alternatives Considered

- **End-to-end deep learning across all stations:** Rejected due to low interpretability, high data requirements, and overfitting risk on smaller stations.
- **Raw physical ensembles without bias correction:** Rejected because persistent airport microclimate biases degrade probability calibration (`Brier Score` / `LogLoss`).

## Consequences

- Full coverage of all eligible ICAO stations from day one via the 3-layer core, with measurable tail-calibration gains on high-volume stations via ML MOS.
- Strict chronological data pipelines prevent lookahead bias and ensure every `Model Version` is auditable and reproducible.
