"""Phase 2 C2: True continuous TMAX_2M / TMIN_2M via $0 S3 Byte-Range (.idx / .index) in RAM.

All endpoints are documented, public, sanctioned $0 open-data archives (0 B written to disk):
- NOAA RRFS v1 (3 km CONUS): ``https://noaa-rrfs-ops-pds.s3.amazonaws.com`` (``TMAX:2 m``, ``TMIN:2 m``)
- NOAA NBM v5.1 (CONUS calibrated 12h MaxT/MinT): ``https://noaa-nbm-grib2-pds.s3.amazonaws.com``
- ECMWF Open Data IFS 0.25°: ``https://data.ecmwf.int/forecasts`` (``mx2t3`` / ``mn2t3``, fallback ``mx2t6`` / ``mn2t6``)

Shadow-only: writes dedicated keys under ``EnsembleSnapshot.metadata["direct_nwp"]`` without
modifying existing ``dnwp_*`` slots or LIVE model probabilities.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any, Sequence

import httpx

from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import Station
from weather_quant.feeds.direct_nwp import (
    ECMWF_OPENDATA_BASE,
    build_nbm_s3_url,
    decode_grib2_2m_temp_for_stations,
    parse_ecmwf_aifs_index,
    parse_grib2_idx,
)

RRFS_OPS_S3_BASE = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"
ECMWF_IFS_3H_STEPS: tuple[int, ...] = (3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48)


def build_rrfs_s3_url(
    cycle_init_utc: datetime,
    forecast_hour: int,
    *,
    idx: bool = False,
) -> str:
    """Build public AWS Open Data URL for operational NOAA RRFS v1 3km CONUS ``2dfld`` GRIB2."""
    c = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
    ymd = c.strftime("%Y%m%d")
    hh = f"{c.hour:02d}"
    fff = f"{max(0, int(forecast_hour)):03d}"
    suffix = ".idx" if idx else ""
    return f"{RRFS_OPS_S3_BASE}/rrfs.{ymd}/{hh}/rrfs.t{hh}z.2dfld.3km.f{fff}.conus.grib2{suffix}"


def build_ecmwf_ifs_url(
    cycle_init_utc: datetime,
    step_hours: int,
    *,
    idx: bool = True,
) -> str:
    """Build public ECMWF Open Data URL for 0.25-deg IFS deterministic (00/12Z oper, 06/18Z scda)."""
    c = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
    ymd = c.strftime("%Y%m%d")
    hh = f"{c.hour:02d}"
    stream = "oper" if c.hour in (0, 12) else "scda"
    step = max(0, int(step_hours))
    ext = "index" if idx else "grib2"
    return f"{ECMWF_OPENDATA_BASE}/{ymd}/{hh}z/ifs/0p25/{stream}/{ymd}{hh}0000-{step}h-{stream}-fc.{ext}"


class NoaaRrfsV1Client:
    """Byte-range `.idx` + in-RAM GRIB2 client for NOAA RRFS v1 3km CONUS ``TMAX:2m`` / ``TMIN:2m``."""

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

    async def probe_latest_cycle(
        self,
        *,
        probe_fh: int = 6,
        max_lookback_hours: int = 8,
    ) -> dict[str, Any] | None:
        """Probe latest published RRFS v1 3km CONUS cycle with ``TMAX:2 m above ground``."""
        now_u = ensure_utc(self._clock.now())
        base = now_u.replace(minute=0, second=0, microsecond=0)
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            for back_h in range(1, max_lookback_hours + 1):
                cyc = base - timedelta(hours=back_h)
                idx_url = build_rrfs_s3_url(cyc, probe_fh, idx=True)
                try:
                    resp = await client.get(idx_url)
                except httpx.HTTPError:
                    continue
                if resp.status_code != 200 or not resp.text:
                    continue
                entries = parse_grib2_idx(
                    resp.text,
                    target_vars=("TMAX:2 m above ground", "TMIN:2 m above ground"),
                )
                if not entries:
                    continue
                return {
                    "model": "noaa_rrfs_v1",
                    "cycle_init_utc": cyc.isoformat(),
                    "fetched_at_utc": now_u.isoformat(),
                    "source_latency_min": round((now_u - cyc).total_seconds() / 60.0, 1),
                    "idx_url": idx_url,
                    "entries": len(entries),
                }
            return None
        finally:
            if owns:
                await client.aclose()

    async def fetch_cycle_extremes(
        self,
        cycle_init_utc: datetime,
        forecast_hours: Sequence[int],
        stations: Sequence[Station],
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Fetch hourly continuous ``TMAX:2 m`` and ``TMIN:2 m`` for US stations in RAM."""
        cyc = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
        us_stations = [s for s in stations if s.country.strip().upper() == "US"]
        if not us_stations or not forecast_hours:
            return {}
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        sem = asyncio.Semaphore(self._max_concurrency)

        async def _fetch_fh(fh: int) -> tuple[int, dict[str, float], dict[str, float]]:
            async with sem:
                idx_url = build_rrfs_s3_url(cyc, fh, idx=True)
                grib_url = build_rrfs_s3_url(cyc, fh, idx=False)
                try:
                    r_idx = await client.get(idx_url)
                    if r_idx.status_code != 200 or not r_idx.text:
                        return fh, {}, {}
                    tmax_ent = parse_grib2_idx(r_idx.text, target_vars=("TMAX:2 m above ground",))
                    tmin_ent = parse_grib2_idx(r_idx.text, target_vars=("TMIN:2 m above ground",))
                    tmax_vals: dict[str, float] = {}
                    tmin_vals: dict[str, float] = {}
                    if tmax_ent:
                        rg = await client.get(grib_url, headers={"Range": tmax_ent[0].range_header})
                        if rg.status_code in (200, 206) and rg.content:
                            tmax_vals = await asyncio.to_thread(
                                decode_grib2_2m_temp_for_stations, rg.content, us_stations
                            )
                    if tmin_ent:
                        rg = await client.get(grib_url, headers={"Range": tmin_ent[0].range_header})
                        if rg.status_code in (200, 206) and rg.content:
                            tmin_vals = await asyncio.to_thread(
                                decode_grib2_2m_temp_for_stations, rg.content, us_stations
                            )
                    return fh, tmax_vals, tmin_vals
                except Exception:
                    return fh, {}, {}

        try:
            results = await asyncio.gather(*(_fetch_fh(int(fh)) for fh in forecast_hours))
        finally:
            if owns:
                await client.aclose()

        fetched_iso = ensure_utc(self._clock.now()).isoformat()
        cyc_iso = cyc.isoformat()
        tmax_pts: dict[str, list[tuple[str, float]]] = {}
        tmin_pts: dict[str, list[tuple[str, float]]] = {}
        for fh, mx_map, mn_map in sorted(results, key=lambda item: item[0]):
            valid_iso = (cyc + timedelta(hours=fh)).isoformat()
            for icao, val in mx_map.items():
                tmax_pts.setdefault(icao, []).append((valid_iso, val))
            for icao, val in mn_map.items():
                tmin_pts.setdefault(icao, []).append((valid_iso, val))

        out: dict[str, dict[str, dict[str, Any]]] = {}
        for icao in set(tmax_pts) | set(tmin_pts):
            rec: dict[str, dict[str, Any]] = {}
            if tmax_pts.get(icao):
                pts = tmax_pts[icao]
                rec["rrfs_direct_tmax_hourly"] = {
                    "source": "noaa_rrfs_v1_s3",
                    "param": "TMAX:2 m above ground",
                    "cycle_init_utc": cyc_iso,
                    "fetched_at_utc": fetched_iso,
                    "hourly_timestamps_utc": [t for t, _ in pts],
                    "hourly_c": [v for _, v in pts],
                }
            if tmin_pts.get(icao):
                pts = tmin_pts[icao]
                rec["rrfs_direct_tmin_hourly"] = {
                    "source": "noaa_rrfs_v1_s3",
                    "param": "TMIN:2 m above ground",
                    "cycle_init_utc": cyc_iso,
                    "fetched_at_utc": fetched_iso,
                    "hourly_timestamps_utc": [t for t, _ in pts],
                    "hourly_c": [v for _, v in pts],
                }
            if rec:
                out[icao] = rec
        return out


class NoaaNbmV51MinMaxClient:
    """Byte-range `.idx` + in-RAM GRIB2 client for NOAA NBM v5.1 calibrated 12h ``TMAX`` / ``TMIN``."""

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

    async def fetch_cycle_minmax(
        self,
        cycle_init_utc: datetime,
        stations: Sequence[Station],
        *,
        max_horizon_hours: int = 54,
    ) -> dict[str, dict[str, Any]]:
        """Fetch calibrated 12h NBM v5.1 ``TMAX:2 m`` (00Z valid) and ``TMIN:2 m`` (12Z valid) per US station."""
        cyc = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
        us_stations = [s for s in stations if s.country.strip().upper() == "US"]
        if not us_stations:
            return {}
        target_fhs = [
            fh
            for fh in range(12, max(13, int(max_horizon_hours)) + 1)
            if (cyc + timedelta(hours=fh)).hour in (0, 12)
        ]
        if not target_fhs:
            return {}

        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        sem = asyncio.Semaphore(self._max_concurrency)

        async def _fetch_fh(fh: int) -> tuple[int, str, dict[str, float]]:
            valid_utc = cyc + timedelta(hours=fh)
            kind = "max" if valid_utc.hour == 0 else "min"
            target_var = "TMAX:2 m above ground" if kind == "max" else "TMIN:2 m above ground"
            async with sem:
                idx_url = build_nbm_s3_url(cyc, fh, idx=True)
                grib_url = build_nbm_s3_url(cyc, fh, idx=False)
                try:
                    r_idx = await client.get(idx_url)
                    if r_idx.status_code != 200 or not r_idx.text:
                        return fh, kind, {}
                    entries = parse_grib2_idx(r_idx.text, target_vars=(target_var,), exclude_derived=True)
                    if not entries:
                        return fh, kind, {}
                    rg = await client.get(grib_url, headers={"Range": entries[0].range_header})
                    if rg.status_code not in (200, 206) or not rg.content:
                        return fh, kind, {}
                    vals = await asyncio.to_thread(decode_grib2_2m_temp_for_stations, rg.content, us_stations)
                    return fh, kind, vals
                except Exception:
                    return fh, kind, {}

        try:
            results = await asyncio.gather(*(_fetch_fh(fh) for fh in target_fhs))
        finally:
            if owns:
                await client.aclose()

        fetched_iso = ensure_utc(self._clock.now()).isoformat()
        cyc_iso = cyc.isoformat()
        per_station: dict[str, dict[str, dict[str, float]]] = {}
        for fh, kind, vals in results:
            if not vals:
                continue
            valid_utc = cyc + timedelta(hours=fh)
            # 00Z valid 12h daytime max covers local day (valid_utc - 6h); 12Z valid 12h overnight min covers local morning (valid_utc - 6h)
            local_date_str = (valid_utc - timedelta(hours=6)).date().isoformat()
            bucket_key = "max_c_by_date" if kind == "max" else "min_c_by_date"
            for icao, v in vals.items():
                rec = per_station.setdefault(icao, {"max_c_by_date": {}, "min_c_by_date": {}})
                rec[bucket_key][local_date_str] = v

        out: dict[str, dict[str, Any]] = {}
        for icao, maps in per_station.items():
            if maps["max_c_by_date"] or maps["min_c_by_date"]:
                out[icao] = {
                    "source": "noaa_nbm_v51_s3",
                    "cycle_init_utc": cyc_iso,
                    "fetched_at_utc": fetched_iso,
                    "max_c_by_date": maps["max_c_by_date"],
                    "min_c_by_date": maps["min_c_by_date"],
                }
        return out


class EcmwfIfsExtremesClient:
    """Byte-range `.index` + in-RAM GRIB2 client for ECMWF Open Data IFS ``mx2t3`` / ``mn2t3``."""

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

    async def probe_latest_cycle(
        self,
        *,
        step_hours: int = 12,
        max_lookback_hours: int = 24,
    ) -> dict[str, Any] | None:
        """Probe latest available 00/06/12/18Z ECMWF IFS `.index` containing ``mx2t3``/``mn2t3``."""
        now_u = ensure_utc(self._clock.now())
        base_hr = ((now_u - timedelta(hours=5)).hour // 6) * 6
        base_cycle = (now_u - timedelta(hours=5)).replace(hour=base_hr, minute=0, second=0, microsecond=0)
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            for back_h in range(0, max_lookback_hours + 1, 6):
                cyc = base_cycle - timedelta(hours=back_h)
                idx_url = build_ecmwf_ifs_url(cyc, step_hours, idx=True)
                try:
                    resp = await client.get(idx_url)
                except httpx.HTTPError:
                    continue
                if resp.status_code != 200 or not resp.text:
                    continue
                mx = parse_ecmwf_aifs_index(resp.text, target_param="mx2t3", target_levtype="sfc")
                if not mx:
                    mx = parse_ecmwf_aifs_index(resp.text, target_param="mx2t6", target_levtype="sfc")
                if not mx:
                    continue
                return {
                    "model": "ecmwf_ifs_extremes",
                    "stream": "oper" if cyc.hour in (0, 12) else "scda",
                    "param_max": mx[0].variable,
                    "cycle_init_utc": cyc.isoformat(),
                    "fetched_at_utc": now_u.isoformat(),
                    "source_latency_min": round((now_u - cyc).total_seconds() / 60.0, 1),
                    "index_url": idx_url,
                }
            return None
        finally:
            if owns:
                await client.aclose()

    async def fetch_cycle_extremes(
        self,
        cycle_init_utc: datetime,
        step_hours_list: Sequence[int],
        stations: Sequence[Station],
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Download ``mx2t3`` / ``mn2t3`` (fallback ``mx2t6`` / ``mn2t6``) byte-ranges for *stations*."""
        cyc = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
        target_stations = list(stations)
        if not target_stations or not step_hours_list:
            return {}
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        sem = asyncio.Semaphore(self._max_concurrency)

        async def _fetch_step(step_h: int) -> tuple[int, int, dict[str, float], int, dict[str, float]]:
            async with sem:
                idx_url = build_ecmwf_ifs_url(cyc, step_h, idx=True)
                grib_url = build_ecmwf_ifs_url(cyc, step_h, idx=False)
                try:
                    r_idx = await client.get(idx_url)
                    if r_idx.status_code != 200 or not r_idx.text:
                        return step_h, 3, {}, 3, {}
                    mx_span = 3
                    mx_ent = parse_ecmwf_aifs_index(r_idx.text, target_param="mx2t3", target_levtype="sfc")
                    if not mx_ent:
                        mx_ent = parse_ecmwf_aifs_index(r_idx.text, target_param="mx2t6", target_levtype="sfc")
                        if mx_ent:
                            mx_span = 6
                    mn_span = 3
                    mn_ent = parse_ecmwf_aifs_index(r_idx.text, target_param="mn2t3", target_levtype="sfc")
                    if not mn_ent:
                        mn_ent = parse_ecmwf_aifs_index(r_idx.text, target_param="mn2t6", target_levtype="sfc")
                        if mn_ent:
                            mn_span = 6
                    mx_vals: dict[str, float] = {}
                    mn_vals: dict[str, float] = {}
                    if mx_ent:
                        rg = await client.get(grib_url, headers={"Range": mx_ent[0].range_header})
                        if rg.status_code in (200, 206) and rg.content:
                            mx_vals = await asyncio.to_thread(
                                decode_grib2_2m_temp_for_stations, rg.content, target_stations
                            )
                    if mn_ent:
                        rg = await client.get(grib_url, headers={"Range": mn_ent[0].range_header})
                        if rg.status_code in (200, 206) and rg.content:
                            mn_vals = await asyncio.to_thread(
                                decode_grib2_2m_temp_for_stations, rg.content, target_stations
                            )
                    return step_h, mx_span, mx_vals, mn_span, mn_vals
                except Exception:
                    return step_h, 3, {}, 3, {}

        try:
            results = await asyncio.gather(*(_fetch_step(int(s)) for s in step_hours_list))
        finally:
            if owns:
                await client.aclose()

        fetched_iso = ensure_utc(self._clock.now()).isoformat()
        cyc_iso = cyc.isoformat()
        mx_pts: dict[str, list[tuple[str, float, int]]] = {}
        mn_pts: dict[str, list[tuple[str, float, int]]] = {}
        for step_h, mx_span, mx_map, mn_span, mn_map in sorted(results, key=lambda item: item[0]):
            valid_end_utc = cyc + timedelta(hours=step_h)
            mx_mid_iso = (valid_end_utc - timedelta(hours=0.5 * mx_span)).isoformat()
            mn_mid_iso = (valid_end_utc - timedelta(hours=0.5 * mn_span)).isoformat()
            for icao, val in mx_map.items():
                mx_pts.setdefault(icao, []).append((mx_mid_iso, val, mx_span))
            for icao, val in mn_map.items():
                mn_pts.setdefault(icao, []).append((mn_mid_iso, val, mn_span))

        out: dict[str, dict[str, dict[str, Any]]] = {}
        for icao in set(mx_pts) | set(mn_pts):
            rec: dict[str, dict[str, Any]] = {}
            if mx_pts.get(icao):
                pts = mx_pts[icao]
                spans = [sp for _, _, sp in pts]
                rec["ecmwf_ifs_direct_mx2t3"] = {
                    "source": "ecmwf_ifs_opendata_mx2t3",
                    "cycle_init_utc": cyc_iso,
                    "fetched_at_utc": fetched_iso,
                    "timestamp_anchor": "window_midpoint",
                    "window_span_hours": spans[0] if len(set(spans)) == 1 else spans,
                    "hourly_timestamps_utc": [t for t, _, _ in pts],
                    "hourly_c": [v for _, v, _ in pts],
                }
            if mn_pts.get(icao):
                pts = mn_pts[icao]
                spans = [sp for _, _, sp in pts]
                rec["ecmwf_ifs_direct_mn2t3"] = {
                    "source": "ecmwf_ifs_opendata_mn2t3",
                    "cycle_init_utc": cyc_iso,
                    "fetched_at_utc": fetched_iso,
                    "timestamp_anchor": "window_midpoint",
                    "window_span_hours": spans[0] if len(set(spans)) == 1 else spans,
                    "hourly_timestamps_utc": [t for t, _, _ in pts],
                    "hourly_c": [v for _, v, _ in pts],
                }
            if rec:
                out[icao] = rec
        return out
