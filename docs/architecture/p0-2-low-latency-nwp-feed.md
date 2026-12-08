# Architecture Spec: P0 #2 — Low-Latency Direct NWP Feed & Dynamic Ensemble Refresh

> **Status:** Proposed (Design Spec)
> **Driver:** Diagnostic audit of `emos-phys-ai-v4.4` on `data/archive` (`2026-11-25..12-05`) showed `71.7%` of the Premarket ΔLogLoss gap vs Polymarket (`-0.2784` nats in Shadow Era) comes from center $\mu$ error (`MAE 0.80°C vs 0.65°C` market). Open-Meteo lags official NOAA/ECMWF cycles by `60–180+ min`, compounded by a fixed `180 min` ensemble refresh TTL in `AutonomousRuntime`.

---

## 1. Objectives & Guardrails

1. **Cut US NWP data latency from `2.5–5.0 h` to `15–45 min`** for `HRRR`, `NBM`, and `NWS Gridpoints` using **only documented, public, sanctioned NOAA/AWS Open Data endpoints**.
2. **Preserve strict temporal integrity:** every fetched series must record both `cycle_init_utc` (model run initialization time) and `fetched_at_utc` (wall-clock ingestion time), and replay/training must strictly filter `fetched_at_utc < decision_time`.
3. **Zero heavy GRIB2 full-file downloads:** use NOAA `.idx` inventory files + HTTP `Range:` requests to fetch only the `TMP:2 m above ground` GRIB2 message (`~50–150 KB` per forecast hour instead of `120+ MB`).
4. **Fix the 365-day training lead-time mismatch:** align `Old3` vs `HRRR/NBM/AIFS` lead times during offline weight fitting so US `HIGHEST` weights stop over-weighting stale `Old3` (`36%`) relative to `HRRR` (`7.7%`) and `NBM` (`10%`).

---

## 2. Sanctioned Data Sources

| Source | Public Endpoint | Cadence | Target Region | Payload Size |
| :--- | :--- | :--- | :--- | :--- |
| **NOAA HRRR Hourly (AWS S3)** | `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfFF.grib2{.idx}` | Hourly (`00Z..23Z`, `F00..F18`; `00/06/12/18Z` to `F48`) | CONUS US stations | ~80 KB / hour (`TMP:2 m` Range) |
| **NOAA HRRR Sub-hourly (`subh`, 15m)** | `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsubhfFF.grib2{.idx}` | Hourly (`F01..F12` in `10:00–18:00` local US `HIGHEST`) | CONUS US `HIGHEST` | ~80 KB / step (catches inter-hour `T_max` peak) |
| **NOAA NBM (AWS Open Data)** | `https://noaa-nbm-pds.s3.amazonaws.com/blend.YYYYMMDD/HH/core/blend.tHHz.core.fFFF.co.grib2{.idx}` | Hourly (`00Z..23Z`, `F01..F36+`) | CONUS US stations | ~120 KB / hour (`TMP:2 m` + `TMAX`/`TMIN`) |
| **NWS Hourly Gridpoints (`forecastHourly`)** | `https://api.weather.gov/gridpoints/{wfo}/{x},{y}/forecast/hourly` | Updated continuously by local WFO forecasters | All US stations | ~15 KB JSON (upgrades 12h `nws_point.py`) |
| **IEM / NWS LAMP (existing)** | `https://mesonet.agron.iastate.edu/api/1/mos.json` | Hourly (`LAV` + optional shadow `MAV`/`MET`) | All US stations | ~8 KB JSON |

---

## 3. Component Design

### 3.1 Byte-Range GRIB2 Point Extractor (`backend/src/weather_quant/feeds/noaa_s3_nwp.py`)

1. **Cycle discovery:** Probe the latest available cycle (`now_utc - 45m` down to `now_utc - 4h`) via `HEAD` on `.idx` file.
2. **Index parsing (lean MVP scope):** Download `.idx` text (~15 KB), locate **only** `:TMP:2 m above ground:` (plus `:TMAX:2 m above ground:` / `:TMIN:2 m above ground:` in `NBM`). Deliberately skip `DPT`, `TCDC`, `UGRD/VGRD` in Phase 1 so HTTP Range requests stay 1× instead of 5× until a downstream MOS model uses them.
3. **HRRR `subh` (15-min peak capture):** For CONUS US `HIGHEST` events within `10:00–18:00` local, also inspect `wrfsubhfFF.grib2.idx` (`F01..F12`) to capture inter-hour `T_max` peaks (`+0.3..0.6°C` above whole-hour snapshots).
4. **Single-message HTTP Range fetch:** Fetch `Range: bytes={start_byte}-{end_byte}` via `httpx.AsyncClient` with `timeout=10.0` and bounded concurrency (`asyncio.Semaphore(8)`).
4. **Point extraction at exact ICAO runway coordinates:**
   - Decode the single 2D grid message once per cycle-hour and bilinearly interpolate **all active CONUS stations in one pass** (shared across all 12+ US cities -> `1` S3 fetch per forecast hour serves every US station!).
   - **Decoder options:**
     - *Preferred (zero C-lib friction on Windows):* `grib2io` or `pygrib`/`cfgrib` only if wheels are available on Windows Python 3.11; otherwise `kerchunk` / `eccodes` via conda-forge or pure-Python `simple-grib2` / `xarray` check during Phase 1 spike.
     - *Fallback if Windows GRIB2 wheel is heavy:* **NWS Gridpoints API (`api.weather.gov`) + NOAA NOMADS OpenDAP / GRIB Filter (`nomads.ncep.noaa.gov/cgi-bin/filter_hrrr_2d.pl`)** which supports server-side lat/lon sub-region cropping (`subregion=&leftlon=...&rightlon=...`) and returns tiny `<5 KB` point grids.
5. **Output schema in `EnsembleSnapshot.metadata["direct_nwp"]`:**
   ```json
   {
     "hrrr_direct": {
       "cycle_init_utc": "2026-12-06T12:00:00+00:00",
       "fetched_at_utc": "2026-12-06T12:52:10+00:00",
       "source_latency_min": 52.2,
       "hourly_timestamps_utc": ["..."],
       "hourly_c": [11.2, 12.1, "..."]
     },
     "nbm_direct": { "..." },
     "nws_gridpoints": { "..." }
   }
   ```

### 3.2 Cycle-Aware Ensemble Refresh (`backend/src/weather_quant/api/runtime.py`)

Currently `AutonomousRuntime` uses a flat `180 min` (`3 h`) station ensemble cache (`_ensemble_refresh_interval_minutes`).

**Proposed cycle-aware schedule (`should_refresh_station_ensemble(station, last_fetched_utc, now_utc, active_events)`):**
- **US stations (near premarket `<= 24h` or intraday):**
  - Trigger immediately after the hourly NOAA HRRR/NBM/LAMP publication window (`:50` of each UTC hour) whenever `last_fetched_utc` is prior to the current hour's `:50` publication mark (minimum floor `20 min` between fetches to prevent thrashing; falls back to `45 min` TTL if outside window).
  - Eliminates up to `30–40 min` of idle waiting compared to a blind fixed TTL while making *fewer* wasted requests before cycles publish.
- **INTL / Global stations (near premarket `<= 24h` or intraday):**
  - Trigger after global synoptic release windows (`00Z / 06Z / 12Z / 18Z + 3h45m` when Open-Meteo/ECMWF/GFS cycles land, i.e., `03:45 / 09:45 / 15:45 / 21:45 UTC`), with a `60 min` fallback TTL during active intraday.
- **Far Premarket (`> 24h` to local settlement close):** `180 min` (unchanged, preserves Open-Meteo quota).
- **Rate-limit safety:** Open-Meteo calls stay bounded, while direct AWS S3 `.idx` / `api.weather.gov` hourly gridpoint fetches are lightweight and isolated so failures never block the main trading loop.

### 3.3 Fixing Offline Training Lead-Time Alignment (`scripts/fetch_shadow_history_365d.py`)

Diagnostic finding: in `mos_history_365d.json`, `Old3` was sampled from `historical-forecast-api` (`0–11h` lead), whereas `HRRR`, `NBM`, and `AIFS` were sampled from `previous_day1/2` (`30–54h` lead). This caused `v4.4` Ridge/EMOS optimization to assign `Old3 = 36%` vs `HRRR = 7.7%`, `NBM = 10%` on `US_HIGHEST`.

**Fix:**
1. Sample `Old3` (`ecmwf_ifs025`, `gfs025`, `icon_seamless`) at the **exact same `previous_day1` (`18–36h` lead)** horizon as `HRRR/NBM/AIFS`, or train separate lead-bucket weights (`lead <= 18h` vs `lead > 18h`).
2. Re-fit `US_HIGHEST` / `US_LOWEST` / `INTL` regional weights chronologically (`train_end < val_start < test_start`) and verify out-of-sample `ΔLogLoss` before promoting `v4.6`.

---

## 4. Rollout & Verification Plan

1. **Phase 1 (Shadow Logging — 5 to 7 days):**
   - Implement `noaa_s3_nwp.py` + `nws_gridpoints.py` and attach outputs to `EnsembleSnapshot.metadata["direct_nwp"]` in **shadow-only mode** (no impact on live `v4.4` probabilities).
   - Log `source_latency_min`, `cycle_init_utc`, and point-wise error vs `Open-Meteo` and `Polymarket` on every settled event.
2. **Phase 2 (Offline A/B Replay):**
   - Run `brain_only` and `full` isolated replay on the accumulated 5–7 day archive comparing `emos-phys-ai-v4.5` (Open-Meteo) vs `emos-phys-ai-v4.6` (Direct HRRR/NBM/NWS + lead-aligned weights).
3. **Promotion Criteria (must pass ALL):**
   - Premarket `US_HIGHEST` MAE improves by `>= 0.08°C` vs `v4.5`.
   - Premarket `ΔLogLoss vs Market` improves by `>= +0.05` nats without degrading `LOWEST` or `INTL`.
   - Fetch error rate `< 2%` and graceful fallback to Open-Meteo `shadow_models` whenever S3/NWS is unavailable.
