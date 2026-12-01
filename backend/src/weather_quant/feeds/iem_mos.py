"""Sanctioned IEM MOS JSON client & parser for NOAA NBM (NBS/NBE) and LAMP (LAV).

Queries ``https://mesonet.agron.iastate.edu/api/1/mos.json`` to obtain station-specific
``TXN`` (daily max/min), ``XND`` (max/min spread), ``TSD`` (hourly std dev), and hourly
``TMP`` both for live US MOS anchors and leak-free historical calibration.
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import httpx

from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import Station
from weather_quant.feeds.models import ExternalMosForecast, MosFeedSource

logger = logging.getLogger(__name__)

IEM_MOS_URL = "https://mesonet.agron.iastate.edu/api/1/mos.json"

_MODEL_LATENCY_MINUTES: dict[str, int] = {
    "LAV": 55,
    "NBS": 75,
    "NBE": 75,
}


def _f_to_c(temp_f: float) -> float:
    return round((temp_f - 32.0) * 5.0 / 9.0, 3)


def _f_delta_to_c(delta_f: float) -> float:
    """Convert a temperature spread/std-dev from °F to °C without offset."""
    return round(delta_f * 5.0 / 9.0, 3)


def _parse_iem_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip().replace(" ", "T")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _optional_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _latency_minutes_for_model(model: str) -> int:
    return _MODEL_LATENCY_MINUTES.get(model.strip().upper(), 60)


def parse_iem_mos_payload(
    payload: dict[str, Any],
    *,
    station: Station,
    target_local_date: date,
    model: str = "NBS",
    ingested_at_utc: datetime | None = None,
) -> ExternalMosForecast | None:
    """Parse IEM MOS JSON response into an ``ExternalMosForecast`` for *target_local_date*."""
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        return None

    model_u = model.strip().upper()
    issued_at_utc: datetime | None = None
    for row in rows:
        if isinstance(row, dict):
            issued_at_utc = _parse_iem_utc(row.get("runtime_utc") or row.get("runtime"))
            if issued_at_utc is not None:
                break
    if issued_at_utc is None:
        return None

    source: MosFeedSource = "noaa_lamp_lav" if model_u == "LAV" else "noaa_nbm_nbs"
    latency_min = _latency_minutes_for_model(model_u)
    available_at_utc = issued_at_utc + timedelta(minutes=latency_min)
    if ingested_at_utc is not None:
        ing_utc = ensure_utc(ingested_at_utc)
        if ing_utc > available_at_utc:
            available_at_utc = ing_utc

    station_tz = ZoneInfo(station.timezone)
    day_temps_c: list[float] = []
    hourly_map: dict[str, float] = {}
    tsd_vals_c: list[float] = []
    txn_high_c: float | None = None
    txn_low_c: float | None = None
    xnd_high_c: float | None = None
    xnd_low_c: float | None = None

    for row in rows:
        if not isinstance(row, dict):
            continue
        ftime_utc = _parse_iem_utc(row.get("ftime_utc") or row.get("ftime"))
        if ftime_utc is None:
            continue

        tmp_f = _optional_float(row.get("tmp"))
        if tmp_f is not None and ftime_utc.astimezone(station_tz).date() == target_local_date:
            temp_c = _f_to_c(tmp_f)
            day_temps_c.append(temp_c)
            hourly_map[ftime_utc.isoformat()] = temp_c
            tsd_f = _optional_float(row.get("tsd"))
            if tsd_f is not None and tsd_f > 0.0:
                tsd_vals_c.append(_f_delta_to_c(tsd_f))

        txn_f = _optional_float(row.get("txn"))
        if txn_f is not None:
            xnd_f = _optional_float(row.get("xnd"))
            if ftime_utc.hour == 0:
                # 00Z TXN summarizes daytime MAX ending at 00Z -> attribute to preceding local hour's day
                max_date = (ftime_utc - timedelta(hours=1)).astimezone(station_tz).date()
                if max_date == target_local_date:
                    txn_high_c = _f_to_c(txn_f)
                    if xnd_f is not None and xnd_f > 0.0:
                        xnd_high_c = _f_delta_to_c(xnd_f)
            elif ftime_utc.hour == 12:
                # 12Z TXN summarizes overnight MIN ending at 12Z on that local date
                min_date = ftime_utc.astimezone(station_tz).date()
                if min_date == target_local_date:
                    txn_low_c = _f_to_c(txn_f)
                    if xnd_f is not None and xnd_f > 0.0:
                        xnd_low_c = _f_delta_to_c(xnd_f)

    predicted_high_c = txn_high_c if txn_high_c is not None else (max(day_temps_c) if day_temps_c else None)
    predicted_low_c = txn_low_c if txn_low_c is not None else (min(day_temps_c) if day_temps_c else None)
    if predicted_high_c is None and predicted_low_c is None:
        return None

    tsd_mean_c = round(sum(tsd_vals_c) / len(tsd_vals_c), 3) if tsd_vals_c else None
    uncertainty_c = (
        xnd_high_c
        if xnd_high_c is not None
        else (xnd_low_c if xnd_low_c is not None else tsd_mean_c)
    )

    meta: dict[str, Any] = {
        "iem_model": model_u,
        "n_hours": len(day_temps_c),
    }
    if txn_high_c is not None:
        meta["txn_high_c"] = txn_high_c
    if txn_low_c is not None:
        meta["txn_low_c"] = txn_low_c
    if xnd_high_c is not None:
        meta["xnd_high_c"] = xnd_high_c
    if xnd_low_c is not None:
        meta["xnd_low_c"] = xnd_low_c
    if tsd_mean_c is not None:
        meta["tsd_mean_c"] = tsd_mean_c

    return ExternalMosForecast(
        source=source,
        station_icao=station.icao.strip().upper(),
        local_date=target_local_date,
        issued_at_utc=issued_at_utc,
        available_at_utc=available_at_utc,
        predicted_high_c=predicted_high_c,
        predicted_low_c=predicted_low_c,
        uncertainty_c=uncertainty_c,
        hourly_temps_c=hourly_map,
        metadata=meta,
    )


class IemMosClient:
    """Async client querying IEM MOS API for US NBM (NBS/NBE) and LAMP (LAV) guidance."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 15.0,
        cache_minutes: int = 30,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds
        self._cache_ttl = timedelta(minutes=max(1, cache_minutes))
        self._live_cache: dict[tuple[str, str], tuple[datetime, dict[str, Any]]] = {}

    async def _get_payload(
        self,
        icao: str,
        model_u: str,
        runtime_utc: datetime | None,
    ) -> dict[str, Any] | None:
        now_utc = ensure_utc(self._clock.now())
        cache_key = (icao, model_u)
        if runtime_utc is None:
            cached = self._live_cache.get(cache_key)
            if cached is not None and (now_utc - cached[0]) < self._cache_ttl:
                return cached[1]

        params: dict[str, str] = {"station": icao, "model": model_u}
        if runtime_utc is not None:
            params["runtime"] = ensure_utc(runtime_utc).strftime("%Y-%m-%dT%H:%MZ")

        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            resp = await client.get(IEM_MOS_URL, params=params)
            if resp.status_code in {404, 422}:
                return None
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if owns:
                await client.aclose()

        if isinstance(payload, dict) and runtime_utc is None:
            self._live_cache[cache_key] = (now_utc, payload)
        return payload if isinstance(payload, dict) else None

    async def fetch_mos(
        self,
        station: Station,
        target_local_date: date,
        *,
        model: str = "NBS",
        runtime_utc: datetime | None = None,
    ) -> ExternalMosForecast | None:
        """Fetch latest or runtime-pinned IEM MOS forecast for *station* and *target_local_date*."""
        icao = station.icao.strip().upper()
        model_u = model.strip().upper()
        payload = await self._get_payload(icao, model_u, runtime_utc)
        if payload is None:
            return None
        ingested = ensure_utc(self._clock.now()) if runtime_utc is None else None
        return parse_iem_mos_payload(
            payload,
            station=station,
            target_local_date=target_local_date,
            model=model_u,
            ingested_at_utc=ingested,
        )

    async def fetch_nbm_nbs(
        self,
        station: Station,
        target_local_date: date,
        *,
        runtime_utc: datetime | None = None,
    ) -> ExternalMosForecast | None:
        """Fetch NBM NBS guidance with transparent NBE fallback for longer horizons."""
        res = await self.fetch_mos(
            station, target_local_date, model="NBS", runtime_utc=runtime_utc
        )
        if res is not None:
            return res
        return await self.fetch_mos(
            station, target_local_date, model="NBE", runtime_utc=runtime_utc
        )

    async def fetch_lamp_lav(
        self,
        station: Station,
        target_local_date: date,
        *,
        runtime_utc: datetime | None = None,
    ) -> ExternalMosForecast | None:
        """Fetch hourly NOAA LAMP (LAV) guidance for intraday adjustments."""
        return await self.fetch_mos(
            station, target_local_date, model="LAV", runtime_utc=runtime_utc
        )

    async def fetch_historical_daily_mos(
        self,
        station: Station,
        target_dates: Sequence[date],
        *,
        model: str = "NBS",
        decision_hour_utc_offset_hours: int = -6,
    ) -> dict[date, ExternalMosForecast]:
        """Fetch historical MOS snapshots guaranteed strictly available before premarket cutoff."""
        model_u = model.strip().upper()
        latency_min = _latency_minutes_for_model(model_u)
        station_tz = ZoneInfo(station.timezone)
        results: dict[date, ExternalMosForecast] = {}

        for target_d in sorted(set(target_dates)):
            local_midnight_utc = datetime(
                target_d.year, target_d.month, target_d.day, 0, 0, tzinfo=station_tz
            ).astimezone(timezone.utc)
            cutoff_utc = local_midnight_utc + timedelta(hours=decision_hour_utc_offset_hours)
            latest_init = cutoff_utc - timedelta(minutes=latency_min + 1)

            if model_u == "LAV":
                cycle_utc = latest_init.replace(minute=0, second=0, microsecond=0)
            else:
                cycle_h = (latest_init.hour // 6) * 6
                cycle_utc = latest_init.replace(hour=cycle_h, minute=0, second=0, microsecond=0)

            res = (
                await self.fetch_nbm_nbs(station, target_d, runtime_utc=cycle_utc)
                if model_u == "NBS"
                else await self.fetch_mos(station, target_d, model=model_u, runtime_utc=cycle_utc)
            )
            if res is not None and ensure_utc(res.available_at_utc) < cutoff_utc:
                results[target_d] = res

        return results
