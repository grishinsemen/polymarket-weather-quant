"""Phase 2 C3.2-C3.4: Regional high-res & 0.1°C intraday lead shadow feeds ($0 public APIs).

All endpoints are documented, public, sanctioned $0 open-data APIs (0 B written to disk):
- C3.2: MeteoSwiss STAC ICON-CH1-EPS (1.1 km, 6 EU stations: LSZH, LIMC, EDDM, LOWW, LFPB, LFPG)
- C3.3: MET Norway Locationforecast 2.0 (EFHK, ~36 KB JSON, <40m latency)
- C3.4: 0.1°C intraday leads — JMA AMeDAS 44166 (RJTT) and NEA S24 (WSSS)

Shadow-only: writes dedicated keys under ``EnsembleSnapshot.metadata["direct_nwp"]`` without
modifying LIVE model probabilities or ``intraday_nowcast.py``.
"""

from __future__ import annotations

import asyncio
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import httpx

from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import Station
from weather_quant.feeds.direct_nwp import DEFAULT_USER_AGENT, ECCODES_LOCK

METEOSWISS_STAC_SEARCH_URL = "https://data.geo.admin.ch/api/stac/v1/search"
METEOSWISS_ICON_CH1_COLLECTION = "ch.meteoschweiz.ogd-forecasting-icon-ch1"
METNO_LOCATIONFORECAST_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
JMA_AMEDAS_LATEST_URL = "https://www.jma.go.jp/bosai/amedas/data/latest_time.txt"
JMA_AMEDAS_MAP_URL_TEMPLATE = "https://www.jma.go.jp/bosai/amedas/data/map/{stamp}.json"
NEA_SG_TEMP_URL = "https://api-open.data.gov.sg/v2/real-time/api/air-temperature"

# Verified nearest cell indices on the static MeteoSwiss ICON-CH1-EPS 1.1 km icosahedral grid
# (distances: LSZH 0.41km, LIMC 0.21km, EDDM 0.60km, LOWW 0.66km, LFPB 0.23km, LFPG 0.33km).
ICON_CH1_EPS_CELL_INDICES: dict[str, int] = {
    "LSZH": 791301,
    "LIMC": 762107,
    "EDDM": 920471,
    "LOWW": 1129907,
    "LFPB": 812058,
    "LFPG": 838141,
}
ICON_CH1_EPS_STATIONS: frozenset[str] = frozenset(ICON_CH1_EPS_CELL_INDICES.keys())
METNO_TARGET_STATIONS: frozenset[str] = frozenset({"EFHK"})
INTRADAY_LEAD_STATIONS: frozenset[str] = frozenset({"RJTT", "WSSS"})

_HORIZON_RE = re.compile(r"^P(?:(\d+)D)?T(?:(\d+)H)?(?:(\d+)M)?", re.IGNORECASE)


def parse_iso_duration_hours(raw: str | None) -> int | None:
    """Parse STAC ISO-8601 forecast horizon (e.g. ``P0DT06H00M00S`` or ``P1DT03H00M00S``) into integer hours."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    m = _HORIZON_RE.match(raw.strip())
    if not m:
        return None
    days = int(m.group(1) or 0)
    hours = int(m.group(2) or 0)
    mins = int(m.group(3) or 0)
    if mins != 0:
        return None
    return days * 24 + hours


def decode_icon_ch1_grib2_for_cells(
    grib2_bytes: bytes,
    cell_indices: dict[str, int] = ICON_CH1_EPS_CELL_INDICES,
) -> dict[str, float]:
    """Decode a single MeteoSwiss ICON-CH1-EPS ``T_2M`` GRIB2 message in RAM for the 6 target EU cells."""
    if not grib2_bytes or not cell_indices:
        return {}
    try:
        import eccodes  # type: ignore[import-not-found]
    except ImportError:
        return {}

    out: dict[str, float] = {}
    with ECCODES_LOCK:
        gid = None
        try:
            gid = eccodes.codes_new_from_message(grib2_bytes)
            vals = eccodes.codes_get_values(gid)
            n_vals = len(vals)
            for icao, idx in cell_indices.items():
                if 0 <= idx < n_vals:
                    raw_k = float(vals[idx])
                    if math.isfinite(raw_k) and 150.0 < raw_k < 350.0:
                        out[icao] = round(raw_k - 273.15, 3)
        finally:
            if gid is not None:
                eccodes.codes_release(gid)
    return out


class MeteoSwissIconCh1Client:
    """Fleet-shared MeteoSwiss STAC ICON-CH1-EPS (1.1 km) shadow client for 6 EU stations."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 12.0,
        max_concurrency: int = 2,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds
        self._max_concurrency = max(1, int(max_concurrency))

    async def fetch_latest_cycle_hourly(
        self,
        *,
        max_lookback_hours: int = 12,
        max_horizon_hours: int = 33,
        step_hours: int = 3,
    ) -> tuple[str, dict[str, dict[str, Any]]] | None:
        """Query STAC for latest 3-hourly ICON-CH1-EPS ``T_2M`` ctrl cycle (3h steps) and decode in RAM."""
        now_u = ensure_utc(self._clock.now())
        step = max(1, int(step_hours))
        target_hours = list(range(0, max(0, int(max_horizon_hours)) + 1, step))
        if not target_hours:
            return None

        def _fmt_horizon(h: int) -> str:
            return f"P{h // 24}DT{h % 24:02d}H00M00S"

        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            timeout=self._timeout_seconds,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        try:
            ref_dt: datetime | None = None
            step_hrefs: dict[int, str] = {}
            # Probe +24h horizon so we skip partially-published cycles that only have f00..f06
            probe_h = 24 if 24 in target_hours else target_hours[-1]

            # 1. Fast cycle probe (single item, ~0.2s)
            for h_back in range(0, max_lookback_hours + 1, 3):
                cyc = (now_u - timedelta(hours=h_back)).replace(minute=0, second=0, microsecond=0)
                cyc = cyc.replace(hour=(cyc.hour // 3) * 3)
                ref_iso = cyc.strftime("%Y-%m-%dT%H:00:00Z")
                try:
                    resp = await client.post(
                        METEOSWISS_STAC_SEARCH_URL,
                        json={
                            "collections": [METEOSWISS_ICON_CH1_COLLECTION],
                            "forecast:reference_datetime": ref_iso,
                            "forecast:variable": "T_2M",
                            "forecast:perturbed": False,
                            "forecast:horizon": _fmt_horizon(probe_h),
                            "limit": 1,
                        },
                    )
                except httpx.HTTPError:
                    continue
                if resp.status_code != 200:
                    continue
                feats = (resp.json() or {}).get("features") or []
                if not feats:
                    continue
                for feat in feats:
                    props = feat.get("properties") or {}
                    h_int = parse_iso_duration_hours(props.get("forecast:horizon"))
                    if h_int is None or h_int < 0 or h_int > max_horizon_hours:
                        continue
                    assets = feat.get("assets") or {}
                    href = next(
                        (a.get("href") for a in assets.values() if isinstance(a, dict) and a.get("href")),
                        None,
                    )
                    if isinstance(href, str):
                        step_hrefs[h_int] = href
                if step_hrefs:
                    ref_dt = cyc
                    break

            if ref_dt is None:
                return None

            # 2. Fetch remaining 3-hourly horizons in parallel (limit=1 each -> ~1.5s total for 12 steps)
            ref_iso = ref_dt.strftime("%Y-%m-%dT%H:00:00Z")
            remaining_hours = [h for h in target_hours if h not in step_hrefs]
            stac_sem = asyncio.Semaphore(4)

            async def _lookup_horizon(h: int) -> tuple[int, str | None]:
                async with stac_sem:
                    try:
                        r = await client.post(
                            METEOSWISS_STAC_SEARCH_URL,
                            json={
                                "collections": [METEOSWISS_ICON_CH1_COLLECTION],
                                "forecast:reference_datetime": ref_iso,
                                "forecast:variable": "T_2M",
                                "forecast:perturbed": False,
                                "forecast:horizon": _fmt_horizon(h),
                                "limit": 1,
                            },
                        )
                        if r.status_code != 200:
                            return h, None
                        feats = (r.json() or {}).get("features") or []
                        if not feats:
                            return h, None
                        assets = feats[0].get("assets") or {}
                        href = next(
                            (a.get("href") for a in assets.values() if isinstance(a, dict) and a.get("href")),
                            None,
                        )
                        return h, href if isinstance(href, str) else None
                    except Exception:
                        return h, None

            if remaining_hours:
                for h_int, href in await asyncio.gather(*(_lookup_horizon(h) for h in remaining_hours)):
                    if href:
                        step_hrefs[h_int] = href

            if not step_hrefs:
                return None

            sem = asyncio.Semaphore(self._max_concurrency)

            async def _fetch_step(step_h: int, href: str) -> tuple[int, dict[str, float]]:
                async with sem:
                    try:
                        rg = await client.get(href)
                        if rg.status_code != 200 or not rg.content:
                            return step_h, {}
                        temps = await asyncio.to_thread(decode_icon_ch1_grib2_for_cells, rg.content)
                        return step_h, temps
                    except Exception:
                        return step_h, {}

            results = await asyncio.gather(*(_fetch_step(h, u) for h, u in sorted(step_hrefs.items())))
        finally:
            if owns:
                await client.aclose()

        cyc_iso = ref_dt.isoformat()
        fetched_iso = ensure_utc(self._clock.now()).isoformat()
        latency_min = round((now_u - ref_dt).total_seconds() / 60.0, 1)
        by_icao: dict[str, list[tuple[str, float]]] = {}
        for step_h, temps in sorted(results, key=lambda x: x[0]):
            valid_iso = (ref_dt + timedelta(hours=step_h)).isoformat()
            for icao, val in temps.items():
                by_icao.setdefault(icao, []).append((valid_iso, val))

        out: dict[str, dict[str, Any]] = {}
        for icao, pts in by_icao.items():
            # Require >= 8 decoded horizons so partial 1-step early STAC uploads trigger negative-TTL cooldown
            if len(pts) >= 8:
                out[icao] = {
                    "source": "meteoswiss_icon_ch1_eps",
                    "cycle_init_utc": cyc_iso,
                    "fetched_at_utc": fetched_iso,
                    "source_latency_min": latency_min,
                    "hourly_timestamps_utc": [t for t, _ in pts],
                    "hourly_c": [v for _, v in pts],
                }
        return (cyc_iso, out) if out else None


def parse_metno_locationforecast(
    payload: dict[str, Any],
    *,
    fetched_at_utc: datetime,
) -> dict[str, Any] | None:
    """Parse MET Norway Locationforecast 2.0 compact GeoJSON into an hourly temperature shadow dict."""
    props = payload.get("properties") if isinstance(payload, dict) else None
    if not isinstance(props, dict):
        return None
    meta = props.get("meta") or {}
    updated_raw = meta.get("updated_at")
    timeseries = props.get("timeseries") or []
    if not isinstance(timeseries, list) or not timeseries:
        return None

    ts_list: list[str] = []
    temps_c: list[float] = []
    for item in timeseries:
        if not isinstance(item, dict):
            continue
        t_raw = item.get("time")
        temp = ((item.get("data") or {}).get("instant") or {}).get("details", {}).get("air_temperature")
        if not isinstance(t_raw, str) or temp is None:
            continue
        try:
            dt = datetime.fromisoformat(t_raw.replace("Z", "+00:00")).astimezone(timezone.utc)
            fv = round(float(temp), 3)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            ts_list.append(dt.isoformat())
            temps_c.append(fv)

    if len(temps_c) < 12:
        return None

    fetched_u = ensure_utc(fetched_at_utc)
    latency_min: float | None = None
    updated_iso: str | None = None
    if isinstance(updated_raw, str) and updated_raw.strip():
        try:
            upd_dt = datetime.fromisoformat(updated_raw.strip().replace("Z", "+00:00")).astimezone(timezone.utc)
            updated_iso = upd_dt.isoformat()
            latency_min = round((fetched_u - upd_dt).total_seconds() / 60.0, 1)
        except ValueError:
            pass

    return {
        "source": "metno_locationforecast_2_0",
        "updated_at_utc": updated_iso,
        "fetched_at_utc": fetched_u.isoformat(),
        "source_latency_min": latency_min,
        "hourly_timestamps_utc": ts_list,
        "hourly_c": temps_c,
    }


class MetNorwayLocationforecastClient:
    """Async client for MET Norway Locationforecast 2.0 compact JSON (target: ``EFHK``)."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds

    async def fetch_hourly(self, station: Station) -> dict[str, Any] | None:
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            timeout=self._timeout_seconds,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        try:
            resp = await client.get(
                METNO_LOCATIONFORECAST_URL,
                params={"lat": round(station.lat, 4), "lon": round(station.lon, 4)},
            )
            resp.raise_for_status()
            return parse_metno_locationforecast(resp.json(), fetched_at_utc=self._clock.now())
        finally:
            if owns:
                await client.aclose()


class IntradaySubDegreeLeadClient:
    """Async client for 0.1°C intraday lead observations: JMA AMeDAS 44166 (RJTT) & NEA S24 (WSSS)."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 8.0,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds

    async def fetch_lead(self, station: Station) -> dict[str, Any] | None:
        icao = station.icao.strip().upper()
        if icao == "RJTT":
            return await self._fetch_jma_amedas_44166()
        if icao == "WSSS":
            return await self._fetch_nea_s24()
        return None

    async def _fetch_jma_amedas_44166(self) -> dict[str, Any] | None:
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            timeout=self._timeout_seconds,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        try:
            rt = await client.get(JMA_AMEDAS_LATEST_URL)
            rt.raise_for_status()
            obs_local = datetime.fromisoformat(rt.text.strip())
            obs_utc = obs_local.astimezone(timezone.utc)
            stamp = obs_local.strftime("%Y%m%d%H%M%S")
            rm = await client.get(JMA_AMEDAS_MAP_URL_TEMPLATE.format(stamp=stamp))
            rm.raise_for_status()
            rec = (rm.json() or {}).get("44166")
            if not isinstance(rec, dict):
                return None
            temp_pair = rec.get("temp")
            if not isinstance(temp_pair, list) or len(temp_pair) < 2 or temp_pair[0] is None:
                return None
            if int(temp_pair[1]) != 0:
                return None
            temp_c = round(float(temp_pair[0]), 2)
            now_u = ensure_utc(self._clock.now())
            return {
                "source": "jma_amedas_44166",
                "station_id": "44166",
                "temp_c": temp_c,
                "resolution_c": 0.1,
                "observed_at_utc": obs_utc.isoformat(),
                "fetched_at_utc": now_u.isoformat(),
                "source_latency_min": round((now_u - obs_utc).total_seconds() / 60.0, 1),
            }
        finally:
            if owns:
                await client.aclose()

    async def _fetch_nea_s24(self) -> dict[str, Any] | None:
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            timeout=self._timeout_seconds,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        try:
            r = await client.get(NEA_SG_TEMP_URL)
            r.raise_for_status()
            readings = ((r.json() or {}).get("data") or {}).get("readings") or []
            if not isinstance(readings, list) or not readings:
                return None
            first = readings[0]
            ts_str = first.get("timestamp")
            if not isinstance(ts_str, str):
                return None
            obs_utc = datetime.fromisoformat(ts_str).astimezone(timezone.utc)
            entry = next(
                (item for item in (first.get("data") or []) if isinstance(item, dict) and item.get("stationId") == "S24"),
                None,
            )
            if not entry or entry.get("value") is None:
                return None
            temp_c = round(float(entry["value"]), 2)
            now_u = ensure_utc(self._clock.now())
            return {
                "source": "nea_sg_s24",
                "station_id": "S24",
                "temp_c": temp_c,
                "resolution_c": 0.1,
                "observed_at_utc": obs_utc.isoformat(),
                "fetched_at_utc": now_u.isoformat(),
                "source_latency_min": round((now_u - obs_utc).total_seconds() / 60.0, 1),
            }
        finally:
            if owns:
                await client.aclose()
