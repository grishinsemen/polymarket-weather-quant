"""AviationWeather.gov TAF parser and async client ($0 sanctioned ICAO airport forecast)."""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import Station
from weather_quant.feeds.models import ExternalMosForecast

TAF_API_URL = "https://aviationweather.gov/api/data/taf"
_TX_TN_RE = re.compile(r"\bT([XN])(M?\d{1,2})/(\d{2})(\d{2})Z\b")


def _parse_issue_time_utc(raw_issue: Any) -> datetime | None:
    if isinstance(raw_issue, (int, float)):
        return datetime.fromtimestamp(float(raw_issue), tz=timezone.utc)
    if isinstance(raw_issue, str) and raw_issue.strip():
        cleaned = raw_issue.strip().replace(" ", "T")
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        try:
            return ensure_utc(datetime.fromisoformat(cleaned))
        except ValueError:
            return None
    return None


def _resolve_taf_group_utc(issued_utc: datetime, day_of_month: int, hour_utc: int) -> datetime | None:
    """Resolve a TAF DDHHZ group onto the nearest calendar UTC datetime around *issued_utc*."""
    eff_hour = hour_utc
    extra_day = 0
    if eff_hour == 24:
        eff_hour = 0
        extra_day = 1
    elif eff_hour > 24:
        return None

    candidates: list[datetime] = []
    y, m = issued_utc.year, issued_utc.month
    for offset in (-1, 0, 1):
        nm = m + offset
        ny = y
        if nm < 1:
            nm = 12
            ny -= 1
        elif nm > 12:
            nm = 1
            ny += 1
        max_d = calendar.monthrange(ny, nm)[1]
        if 1 <= day_of_month <= max_d:
            dt = datetime(ny, nm, day_of_month, eff_hour, 0, tzinfo=timezone.utc) + timedelta(
                days=extra_day
            )
            candidates.append(dt)
    if not candidates:
        return None
    return min(candidates, key=lambda c: abs((c - issued_utc).total_seconds()))


def _parse_taf_temp_token(tok: str) -> float | None:
    if not tok:
        return None
    if tok.startswith("M"):
        return -float(int(tok[1:]))
    return float(int(tok))


def parse_taf_payload(
    payload: Any,
    *,
    station: Station,
    target_local_date: date,
    now_utc: datetime,
) -> ExternalMosForecast | None:
    """Parse ``aviationweather.gov/api/data/taf`` JSON payload into ExternalMosForecast."""
    if not isinstance(payload, list) or not payload:
        return None
    ref_now = ensure_utc(now_utc)
    station_tz = ZoneInfo(station.timezone)

    best_issued: datetime | None = None
    best_high: float | None = None
    best_low: float | None = None

    for item in payload:
        if not isinstance(item, dict):
            continue
        raw_taf = str(item.get("rawTAF") or "")
        issued_utc = _parse_issue_time_utc(item.get("issueTime") or item.get("bulletinTime"))
        if issued_utc is None or issued_utc > ref_now:
            continue

        highs: list[float] = []
        lows: list[float] = []
        for kind, t_tok, dd_s, hh_s in _TX_TN_RE.findall(raw_taf.upper()):
            temp_c = _parse_taf_temp_token(t_tok)
            grp_utc = _resolve_taf_group_utc(issued_utc, int(dd_s), int(hh_s))
            if temp_c is None or grp_utc is None:
                continue
            if grp_utc.astimezone(station_tz).date() != target_local_date:
                continue
            if kind == "X":
                highs.append(temp_c)
            elif kind == "N":
                lows.append(temp_c)

        if not highs and not lows:
            continue
        if best_issued is None or issued_utc > best_issued:
            best_issued = issued_utc
            best_high = max(highs) if highs else None
            best_low = min(lows) if lows else None

    if best_issued is None or (best_high is None and best_low is None):
        return None

    return ExternalMosForecast(
        source="aviationweather_taf",
        station_icao=station.icao.strip().upper(),
        local_date=target_local_date,
        issued_at_utc=best_issued,
        available_at_utc=best_issued + timedelta(minutes=2),
        predicted_high_c=round(best_high, 3) if best_high is not None else None,
        predicted_low_c=round(best_low, 3) if best_low is not None else None,
        uncertainty_c=0.90,
        metadata={"target_local_date": target_local_date.isoformat()},
    )


class AviationWeatherTafClient:
    """Sanctioned $0 async client for AviationWeather.gov airport TAF ``TX``/``TN`` groups."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout = timeout_seconds

    async def fetch_forecast(
        self,
        station: Station,
        target_local_date: date,
    ) -> ExternalMosForecast | None:
        """Fetch and parse ``TX``/``TN`` airport forecast extremes for *station* on *target_local_date*."""
        params = {"ids": station.icao.strip().upper(), "format": "json"}
        now_utc = ensure_utc(self._clock.now())
        if self._client is not None:
            resp = await self._client.get(TAF_API_URL, params=params, timeout=self._timeout)
            resp.raise_for_status()
            payload = resp.json()
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.get(TAF_API_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()
        return parse_taf_payload(
            payload,
            station=station,
            target_local_date=target_local_date,
            now_utc=now_utc,
        )
