"""Cached async orchestrator for $0 external operational MOS anchors (MOSMIX, NBM, NWS)."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import EnsembleSnapshot, Station
from weather_quant.feeds.iem_mos import IemMosClient
from weather_quant.feeds.models import ExternalMosForecast
from weather_quant.feeds.mosmix import DwdMosmixClient, DwdMosmixSClient
from weather_quant.feeds.noaa_text import NoaaTextMosClient
from weather_quant.feeds.nws_point import NwsPointForecastClient
from weather_quant.feeds.taf import AviationWeatherTafClient

logger = logging.getLogger(__name__)

# Non-US stations covered by NOAA NBM NBS on IEM MOS API (Phase 2 C3.1)
IEM_NBS_EXTRA_ICAOS: frozenset[str] = frozenset({"CYYZ"})


class ExternalMosFeedHub:
    """Fetches and caches $0 operational MOS anchors with graceful failure isolation.

    - US stations: NWS Point Forecast (``api.weather.gov``), NOAA NBM (``NBS``/``NBE``
      with ``TXN/XND`` via IEM MOS API + AWS S3 fallback), and hourly ``LAMP (LAV)``.
    - Non-US stations: DWD MOSMIX_L (``opendata.dwd.de``).

    Never raises on upstream network hiccups so the 24/7 trading hot path stays non-blocking.
    """

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        client: httpx.AsyncClient | None = None,
        refresh_minutes: int = 60,
        failure_cooldown_minutes: int = 20,
        enabled: bool = True,
        enable_mosmix_s_shadow: bool = False,
    ) -> None:
        self._clock: Clock = clock or SystemClock()
        self._refresh = timedelta(minutes=max(5, refresh_minutes))
        self._failure_cooldown = timedelta(minutes=max(1, int(failure_cooldown_minutes)))
        self.enabled = bool(enabled)
        self.enable_mosmix_s_shadow = bool(enable_mosmix_s_shadow)
        self._mosmix = DwdMosmixClient(client=client, clock=self._clock, timeout_seconds=10.0)
        self._mosmix_s = DwdMosmixSClient(
            client=client,
            clock=self._clock,
            fallback_client=self._mosmix,
            failure_cooldown_minutes=failure_cooldown_minutes,
        )
        self._nws = NwsPointForecastClient(client=client, clock=self._clock, timeout_seconds=10.0)
        self._iem = IemMosClient(client=client, clock=self._clock, timeout_seconds=15.0)
        self._noaa = NoaaTextMosClient(client=client, clock=self._clock, timeout_seconds=25.0)
        self._taf = AviationWeatherTafClient(client=client, clock=self._clock, timeout_seconds=10.0)
        self._cache: dict[tuple[str, date], tuple[datetime, dict[str, float]]] = {}

    async def get_anchors(
        self,
        station: Station,
        local_date: date,
    ) -> dict[str, float]:
        """Return cached or freshly fetched external MOS anchor fields for ``ensemble.metadata``."""
        if not self.enabled:
            return {}
        now_utc = ensure_utc(self._clock.now())
        key = (station.icao.strip().upper(), local_date)
        cached = self._cache.get(key)
        if cached is not None:
            ttl = self._refresh if cached[1] else self._failure_cooldown
            if (now_utc - cached[0]) < ttl:
                return dict(cached[1])

        anchors: dict[str, float] = {}
        if station.country.strip().upper() == "US":
            await self._collect_source(
                anchors,
                prefix="nws_point",
                coro=self._nws.fetch_forecast(station, local_date),
            )
            got_nbm = await self._collect_source(
                anchors,
                prefix="nbm",
                coro=self._iem.fetch_nbm_nbs(station, local_date),
            )
            if not got_nbm:
                await self._collect_source(
                    anchors,
                    prefix="nbm",
                    coro=self._noaa.fetch_nbm_nbs(station, local_date),
                )
            await self._collect_source(
                anchors,
                prefix="lamp",
                coro=self._iem.fetch_lamp_lav(station, local_date),
            )
            await self._collect_source(
                anchors,
                prefix="nbp",
                coro=self._noaa.fetch_nbm_nbp(station, local_date),
            )
        else:
            await self._collect_source(
                anchors,
                prefix="mosmix",
                coro=self._mosmix.fetch_forecast(station, local_date),
            )
            if self.enable_mosmix_s_shadow:
                await self._collect_source(
                    anchors,
                    prefix="mosmix_s",
                    coro=self._mosmix_s.fetch_forecast(station, local_date, fallback_to_mosmix_l=True),
                )
            if station.icao.strip().upper() in IEM_NBS_EXTRA_ICAOS:
                await self._collect_source(
                    anchors,
                    prefix="nbm",
                    coro=self._iem.fetch_nbm_nbs(station, local_date),
                )
        await self._collect_source(
            anchors,
            prefix="taf",
            coro=self._taf.fetch_forecast(station, local_date),
        )

        self._cache[key] = (now_utc, dict(anchors))
        return anchors

    def prune_stale_entries(
        self,
        now_utc: datetime | None = None,
        *,
        retention_days: int = 2,
    ) -> int:
        """Evict expired (station, local_date) entries older than *retention_days* from in-memory cache."""
        ref_utc = ensure_utc(now_utc if now_utc is not None else self._clock.now())
        min_date = (ref_utc - timedelta(days=max(1, int(retention_days)))).date()
        max_age = timedelta(days=max(1, int(retention_days)))
        stale_keys = [
            k
            for k, (ts, _) in self._cache.items()
            if k[1] < min_date or (ref_utc - ensure_utc(ts)) > max_age
        ]
        for k in stale_keys:
            self._cache.pop(k, None)
        return len(stale_keys)

    async def _collect_source(
        self,
        anchors: dict[str, float],
        *,
        prefix: str,
        coro: Any,
    ) -> bool:
        try:
            res: ExternalMosForecast | None = await coro
        except Exception as exc:
            logger.debug("External MOS feed %s unavailable: %s", prefix, exc)
            return False
        if res is None:
            return False
        added = False
        if res.predicted_high_c is not None:
            anchors[f"{prefix}_high_c"] = round(float(res.predicted_high_c), 3)
            anchors[f"{prefix}_extreme_c"] = round(float(res.predicted_high_c), 3)
            added = True
        if res.predicted_low_c is not None:
            anchors[f"{prefix}_low_c"] = round(float(res.predicted_low_c), 3)
            added = True
        if res.uncertainty_c is not None:
            anchors[f"{prefix}_uncertainty_c"] = round(float(res.uncertainty_c), 3)
        for pol_tag, meta_key in (("high", "nbp_high_quantiles_c"), ("low", "nbp_low_quantiles_c")):
            q_map = (res.metadata or {}).get(meta_key)
            if isinstance(q_map, dict):
                for q_name, q_val in q_map.items():
                    if q_val is not None:
                        try:
                            anchors[f"{prefix}_{pol_tag}_{q_name}_c"] = round(float(q_val), 3)
                            added = True
                        except (TypeError, ValueError):
                            continue
        atmo_map = (res.metadata or {}).get("atmo_covariates")
        if isinstance(atmo_map, dict):
            for cov_k, cov_v in atmo_map.items():
                if cov_v is not None:
                    try:
                        anchors[f"{prefix}_atmo_{cov_k}"] = round(float(cov_v), 4)
                    except (TypeError, ValueError):
                        continue
        return added

    async def enrich_ensemble(
        self,
        ensemble: EnsembleSnapshot,
        station: Station,
        local_date: date,
    ) -> EnsembleSnapshot:
        """Return EnsembleSnapshot with fresh $0 MOS anchors merged into metadata."""
        anchors = await self.get_anchors(station, local_date)
        if not anchors:
            return ensemble
        merged_meta = dict(ensemble.metadata or {})
        merged_meta.update(anchors)
        by_date = dict(merged_meta.get("mos_anchors_by_date") or {})
        by_date[local_date.isoformat()] = dict(anchors)
        merged_meta["mos_anchors_by_date"] = by_date
        return ensemble.model_copy(update={"metadata": merged_meta})

    async def enrich_ensemble_for_dates(
        self,
        ensemble: EnsembleSnapshot,
        station: Station,
        local_dates: list[date],
        *,
        primary_date: date | None = None,
    ) -> EnsembleSnapshot:
        """Enrich *ensemble* with $0 MOS anchors for all active *local_dates* of *station*.

        Stores per-date anchor dicts under ``metadata["mos_anchors_by_date"][YYYY-MM-DD]``
        and promotes *primary_date* anchors to top-level keys so a single archived
        EnsembleSnapshot per station fetch preserves MOS anchors for every active event date.
        """
        if not self.enabled or not local_dates:
            return ensemble
        unique_dates = sorted(set(local_dates))
        merged_meta = dict(ensemble.metadata or {})
        by_date: dict[str, dict[str, float]] = dict(merged_meta.get("mos_anchors_by_date") or {})
        any_added = False
        for d in unique_dates:
            anchors = await self.get_anchors(station, d)
            if anchors:
                by_date[d.isoformat()] = dict(anchors)
                any_added = True
        if not any_added and not by_date:
            return ensemble
        merged_meta["mos_anchors_by_date"] = by_date
        target_date = primary_date or unique_dates[0]
        primary_anchors = by_date.get(target_date.isoformat())
        if primary_anchors:
            merged_meta.update(primary_anchors)
        return ensemble.model_copy(update={"metadata": merged_meta})


def apply_date_mos_anchors(ensemble: EnsembleSnapshot, local_date: date) -> EnsembleSnapshot:
    """Project date-specific ``mos_anchors_by_date`` onto top-level ``ensemble.metadata`` without cross-date leaks."""
    meta = ensemble.metadata or {}
    by_date = meta.get("mos_anchors_by_date")
    if not isinstance(by_date, dict) or not by_date:
        return ensemble
    merged = {
        k: v
        for k, v in meta.items()
        if not k.startswith(("mosmix_", "nbm_", "nws_point_", "lamp_", "nbp_", "taf_"))
    }
    anchors = by_date.get(local_date.isoformat())
    if isinstance(anchors, dict) and anchors:
        merged.update(anchors)
    return ensemble.model_copy(update={"metadata": merged})
