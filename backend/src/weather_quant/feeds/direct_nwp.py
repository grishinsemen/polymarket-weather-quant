"""P0 #2 Low-latency direct NWP shadow feed (NWS Hourly Gridpoints, NOAA S3 .idx, cycle-aware refresh).

All endpoints are documented, public, sanctioned NOAA/AWS Open Data services:
- NWS Hourly Gridpoints: ``https://api.weather.gov/points/{lat},{lon}`` -> ``forecastHourly``
- NOAA HRRR AWS Open Data: ``https://noaa-hrrr-bdp-pds.s3.amazonaws.com/...`` (``.idx`` byte-range)
- NOAA NBM AWS Open Data: ``https://noaa-nbm-pds.s3.amazonaws.com/...`` (``.idx`` byte-range)

Shadow-only in Phase 1: attaches structured latency & hourly forecast metadata under
``EnsembleSnapshot.metadata["direct_nwp"]`` without altering live model probabilities.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Sequence
from zoneinfo import ZoneInfo

import httpx
import numpy as np

from weather_quant.discovery.stations import STATION_CATALOG
from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import Station, WeatherEvent

logger = logging.getLogger(__name__)

NWS_POINTS_URL_TEMPLATE = "https://api.weather.gov/points/{lat:.4f},{lon:.4f}"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_USER_AGENT = "weather-quant/0.2 (https://polymarket.com)"

# High-resolution (1.3-5km) national meteorological service models on Open-Meteo for non-US stations
NATIONAL_LOCAL_MODEL_BY_STATION: dict[str, str] = {
    "EGLC": "ukmo_seamless",                # Met Office UKV 2km
    "EGLL": "ukmo_seamless",                # Met Office UKV 2km
    "EDDM": "icon_d2",                      # DWD ICON-D2 2km
    "LIMC": "icon_d2",                      # DWD ICON-D2 2km
    "LSZH": "icon_d2",                      # DWD ICON-D2 2km
    "LOWW": "icon_d2",                      # DWD ICON-D2 2km
    "EPWA": "icon_eu",                      # DWD ICON-EU 7km
    "LFPB": "meteofrance_seamless",         # Meteo-France AROME 1.3km
    "LFPG": "meteofrance_seamless",         # Meteo-France AROME 1.3km
    "LEMD": "meteofrance_seamless",         # Meteo-France AROME/ARPEGE
    "EHAM": "knmi_seamless",                # KNMI HARMONIE-AROME 2km
    "EFHK": "metno_seamless",               # MET Norway MEPS 2.5km
    "LIRF": "italia_meteo_arpae_icon_2i",   # ItaliaMeteo ARPAE ICON-2I 2.2km
    "CYYZ": "gem_hrdps_continental",        # ECCC HRDPS 2.5km
    "RJTT": "jma_seamless",                 # JMA MSM 5km
    "RKSI": "jma_seamless",                 # JMA MSM 5km (Korea domain)
    "RKPK": "jma_seamless",                 # JMA MSM 5km (Korea domain)
    "ZSPD": "jma_seamless",                 # JMA MSM 5km (East China Sea domain)
    "ZBAA": "cma_grapes_global",            # CMA GRAPES
}

HRRR_S3_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
NBM_S3_BASE = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
ECMWF_OPENDATA_BASE = "https://data.ecmwf.int/forecasts"
DWD_ICON_D2_BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p"
DWD_ICON_D2_EPS_BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2-eps/p"
ICON_D2_DOMAIN_STATIONS = frozenset({"EDDM", "LFPB", "LFPG", "EGLC", "EGLL", "EHAM", "LIMC", "LSZH", "LOWW"})
ICON_D2_EPS_MEMBER_COUNT = 20
ICON_D2_EPS_MAX_CELL_DIST_KM = 10.0
ICON_D2_EPS_6H_STEPS: tuple[int, ...] = (6, 12, 18, 24, 30, 36, 42, 48)

# Synoptic release marks (UTC hour, minute) when global ECMWF/GFS cycles land in Open-Meteo
_GLOBAL_SYNOPTIC_MARKS_UTC: tuple[tuple[int, int], ...] = (
    (3, 45),
    (9, 45),
    (15, 45),
    (21, 45),
)


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _to_c(temp: float, unit: str) -> float:
    return round((temp - 32.0) * 5.0 / 9.0, 3) if unit.upper() == "F" else round(temp, 3)


# --------------------------------------------------------------------------------------
# 1. Cycle-aware ensemble refresh schedule (for AutonomousRuntime)
# --------------------------------------------------------------------------------------


def _latest_hourly_mark(now_utc: datetime, minute_mark: int = 50) -> datetime:
    candidate = now_utc.replace(minute=minute_mark, second=0, microsecond=0)
    if now_utc < candidate:
        candidate -= timedelta(hours=1)
    return candidate


def _latest_synoptic_mark(now_utc: datetime) -> datetime:
    candidates: list[datetime] = []
    for day_offset in (-1, 0):
        base_day = (now_utc + timedelta(days=day_offset)).date()
        for hr, mn in _GLOBAL_SYNOPTIC_MARKS_UTC:
            dt = datetime(base_day.year, base_day.month, base_day.day, hr, mn, tzinfo=timezone.utc)
            if dt <= now_utc:
                candidates.append(dt)
    return max(candidates)


def _min_hours_to_settlement_close(
    station: Station,
    active_events: Sequence[WeatherEvent],
    now_utc: datetime,
) -> float | None:
    if not active_events:
        return None
    tz = ZoneInfo(station.timezone)
    best: float | None = None
    for ev in active_events:
        if ev.station.icao.strip().upper() != station.icao.strip().upper():
            continue
        close_local = datetime(
            ev.local_date.year,
            ev.local_date.month,
            ev.local_date.day,
            23,
            59,
            59,
            tzinfo=tz,
        )
        hrs = (close_local.astimezone(timezone.utc) - now_utc).total_seconds() / 3600.0
        if hrs >= -1.0 and (best is None or hrs < best):
            best = hrs
    return best


def should_refresh_station_ensemble(
    *,
    station: Station,
    last_fetched_utc: datetime | None,
    now_utc: datetime,
    active_events: Sequence[WeatherEvent] = (),
    far_premarket_ttl_minutes: float = 180.0,
    far_premarket_hours_to_close: float = 30.0,
    us_cycle_minute: int = 50,
    us_min_floor_minutes: float = 20.0,
    us_fallback_ttl_minutes: float = 45.0,
    intl_min_floor_minutes: float = 30.0,
    intl_fallback_ttl_minutes: float = 60.0,
) -> bool:
    """Cycle-aware refresh decision for AutonomousRuntime station ensemble caching.

    - Far premarket (>30h to settlement close, i.e., >6h before local midnight of D):
      keeps ``far_premarket_ttl_minutes`` (180m).
    - US stations within 30h of close (including the critical h6..h1 evening premarket):
      refreshes right after hourly ``:50`` NOAA HRRR/NBM/LAMP publication mark
      (respecting ``us_min_floor_minutes``), capped by ``us_fallback_ttl_minutes``.
    - INTL stations within 30h of close: refreshes after global synoptic release marks
      (``03:45/09:45/15:45/21:45 UTC``), capped by ``intl_fallback_ttl_minutes``.
    """
    now_u = ensure_utc(now_utc)
    if last_fetched_utc is None:
        return True
    last_u = ensure_utc(last_fetched_utc)
    elapsed_min = (now_u - last_u).total_seconds() / 60.0
    if elapsed_min < 0.0:
        return False

    hrs_to_close = _min_hours_to_settlement_close(station, active_events, now_u)
    if hrs_to_close is not None and hrs_to_close > far_premarket_hours_to_close:
        return elapsed_min >= far_premarket_ttl_minutes

    is_us = station.country.strip().upper() == "US"
    if is_us:
        if elapsed_min < us_min_floor_minutes:
            return False
        if elapsed_min >= us_fallback_ttl_minutes:
            return True
        latest_mark = _latest_hourly_mark(now_u, minute_mark=us_cycle_minute)
        return last_u < latest_mark

    if elapsed_min < intl_min_floor_minutes:
        return False
    if elapsed_min >= intl_fallback_ttl_minutes:
        return True
    latest_syn = _latest_synoptic_mark(now_u)
    return last_u < latest_syn


# --------------------------------------------------------------------------------------
# 2. NOAA AWS S3 .idx inventory parser & URL builders (HRRR hourly, HRRR subh, NBM)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grib2IdxEntry:
    """Single GRIB2 message byte range parsed from a NOAA ``.idx`` inventory file."""

    record_num: int
    start_byte: int
    end_byte: int | None
    variable: str
    level: str
    forecast_str: str

    @property
    def range_header(self) -> str:
        return f"bytes={self.start_byte}-{self.end_byte}" if self.end_byte is not None else f"bytes={self.start_byte}-"

    @property
    def estimated_bytes(self) -> int | None:
        return (self.end_byte - self.start_byte + 1) if self.end_byte is not None else None


def build_hrrr_s3_url(
    cycle_init_utc: datetime,
    forecast_hour: int,
    *,
    subhourly: bool = False,
    idx: bool = False,
) -> str:
    """Build public AWS Open Data URL for NOAA HRRR ``wrfsfcf`` or 15-min ``wrfsubhf``."""
    c = ensure_utc(cycle_init_utc)
    ymd = c.strftime("%Y%m%d")
    hh = f"{c.hour:02d}"
    ff = f"{max(0, int(forecast_hour)):02d}"
    product = "wrfsubhf" if subhourly else "wrfsfcf"
    suffix = ".idx" if idx else ""
    return f"{HRRR_S3_BASE}/hrrr.{ymd}/conus/hrrr.t{hh}z.{product}{ff}.grib2{suffix}"


def build_nbm_s3_url(
    cycle_init_utc: datetime,
    forecast_hour: int,
    *,
    idx: bool = False,
) -> str:
    """Build public AWS Open Data URL for NOAA NBM CONUS core GRIB2."""
    c = ensure_utc(cycle_init_utc)
    ymd = c.strftime("%Y%m%d")
    hh = f"{c.hour:02d}"
    fff = f"{max(1, int(forecast_hour)):03d}"
    suffix = ".idx" if idx else ""
    return f"{NBM_S3_BASE}/blend.{ymd}/{hh}/core/blend.t{hh}z.core.f{fff}.co.grib2{suffix}"


def build_ecmwf_aifs_url(
    cycle_init_utc: datetime,
    step_hours: int,
    *,
    idx: bool = True,
) -> str:
    """Build public ECMWF Open Data URL for 0.25-deg deterministic AIFS Single (00/06/12/18Z)."""
    c = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
    ymd = c.strftime("%Y%m%d")
    hh = f"{c.hour:02d}"
    step = max(0, int(step_hours))
    ext = "index" if idx else "grib2"
    return f"{ECMWF_OPENDATA_BASE}/{ymd}/{hh}z/aifs-single/0p25/oper/{ymd}{hh}0000-{step}h-oper-fc.{ext}"


def build_dwd_icon_d2_url(
    cycle_init_utc: datetime,
    step_hours: int,
    *,
    param: str = "T_2M",
) -> str:
    """Build public DWD Open Data v1 ICON-D2 URL (supports ``T_2M``, ``TMAX_2M``, ``TMIN_2M``)."""
    c = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
    run_iso = f"{c.strftime('%Y-%m-%d')}T{c.hour:02d}%3A00"
    step = max(0, int(step_hours))
    p_clean = param.strip().upper() or "T_2M"
    return f"{DWD_ICON_D2_BASE}/{p_clean}/r/{run_iso}/s/PT{step:03d}H00M.grib2"


def build_dwd_icon_d2_eps_url(
    cycle_init_utc: datetime,
    member_idx: int,
    step_hours: int,
    *,
    param: str = "TMAX_2M",
) -> str:
    """Build public DWD Open Data v1 ICON-D2-EPS (20-member 2.2 km) GRIB2 URL."""
    c = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
    run_iso = f"{c.strftime('%Y-%m-%d')}T{c.hour:02d}%3A00"
    mem = max(1, min(ICON_D2_EPS_MEMBER_COUNT, int(member_idx)))
    step = max(0, int(step_hours))
    p_clean = param.strip().upper() or "TMAX_2M"
    return f"{DWD_ICON_D2_EPS_BASE}/{p_clean}/r/{run_iso}/e/{mem:02d}/s/PT{step:03d}H00M.grib2"


def build_dwd_icon_d2_eps_coord_url(
    cycle_init_utc: datetime,
    *,
    coord: Literal["CLAT", "CLON"],
) -> str:
    """Build DWD Open Data v1 ICON-D2-EPS static icosahedral cell coordinate (``CLAT``/``CLON``) URL."""
    return build_dwd_icon_d2_eps_url(cycle_init_utc, member_idx=1, step_hours=0, param=coord)


def parse_subh_offset_minutes(forecast_str: str) -> int | None:
    """Parse NOAA HRRR sub-hourly `.idx` forecast descriptor into lead minutes from cycle init."""
    txt = forecast_str.strip().lower()
    if not txt:
        return None
    if txt == "anl":
        return 0
    m_min = re.search(r"(\d+)\s*min\s*fcst", txt)
    if m_min:
        return int(m_min.group(1))
    m_hr = re.search(r"(\d+)\s*hour\s*fcst", txt)
    if m_hr:
        return int(m_hr.group(1)) * 60
    return None


def parse_ecmwf_aifs_index(
    index_text: str,
    *,
    target_param: str = "2t",
    target_levtype: str = "sfc",
) -> list[Grib2IdxEntry]:
    """Parse JSON-lines ECMWF Open Data `.index` file into byte-range entries."""
    out: list[Grib2IdxEntry] = []
    rec_num = 0
    param_u = target_param.strip().lower()
    lev_u = target_levtype.strip().lower()
    for raw_line in index_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        p = str(obj.get("param") or "").strip().lower()
        lv = str(obj.get("levtype") or "").strip().lower()
        if p != param_u or lv != lev_u:
            continue
        try:
            offset = int(obj["_offset"])
            length = int(obj["_length"])
        except (KeyError, TypeError, ValueError):
            continue
        if length <= 0:
            continue
        rec_num += 1
        step_raw = obj.get("step", "")
        out.append(
            Grib2IdxEntry(
                record_num=rec_num,
                start_byte=offset,
                end_byte=offset + length - 1,
                variable=str(obj.get("param") or target_param),
                level=str(obj.get("levtype") or target_levtype),
                forecast_str=f"{step_raw}h" if str(step_raw) else "",
            )
        )
    return out


def parse_grib2_idx(
    idx_text: str,
    *,
    target_vars: Sequence[str] = ("TMP:2 m above ground",),
    exclude_derived: bool = True,
) -> list[Grib2IdxEntry]:
    """Parse NOAA ``.idx`` lines and extract exact byte ranges for ``target_vars``.

    Each ``.idx`` line has colon-delimited fields:
    ``<rec_num>:<start_byte>:d=<YYYYMMDDHH>:<VAR>:<LEVEL>:<FCST>:<QUALIFIER>...``
    """
    parsed_rows: list[tuple[int, int, str, str, str, str]] = []
    for raw_line in idx_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 6:
            continue
        try:
            rec_num = int(parts[0])
            start_byte = int(parts[1])
        except ValueError:
            continue
        qual = ":".join(parts[6:]).strip().lower() if len(parts) > 6 else ""
        parsed_rows.append((rec_num, start_byte, parts[3].strip(), parts[4].strip(), parts[5].strip(), qual))

    if not parsed_rows:
        return []

    targets_norm = {t.strip().upper() for t in target_vars}
    matches: list[Grib2IdxEntry] = []
    for i, (rec_num, start_byte, var, level, fcst, qual) in enumerate(parsed_rows):
        key = f"{var}:{level}".upper()
        if key not in targets_norm:
            continue
        if exclude_derived and any(tok in qual for tok in ("std dev", "prob", "percentile", "ens ")):
            continue
        end_byte = (parsed_rows[i + 1][1] - 1) if (i + 1) < len(parsed_rows) else None
        matches.append(
            Grib2IdxEntry(
                record_num=rec_num,
                start_byte=start_byte,
                end_byte=end_byte,
                variable=var,
                level=level,
                forecast_str=fcst,
            )
        )
    return matches


_ECCODES_LOCK = threading.Lock()
ECCODES_LOCK = _ECCODES_LOCK
_GRID_STATION_STENCIL_CACHE: dict[
    tuple[int, int, int, int, int, str, str],
    tuple[tuple[int, float], ...],
] = {}


def _grid_to_val_index(j_row: int, i_col: int, ni: int, alt_row: int) -> int:
    if alt_row and ni > 0 and (j_row % 2 == 1):
        return j_row * ni + (ni - 1 - i_col)
    return j_row * ni + i_col


def compute_bilinear_grid_stencil(
    lats: np.ndarray,
    lons_360: np.ndarray,
    ni: int,
    nj: int,
    target_lat: float,
    target_lon_deg: float,
    *,
    alt_row: int = 0,
    interpolate: Literal["bilinear", "nearest"] = "bilinear",
) -> tuple[tuple[int, float], ...]:
    """Compute a normalized ``((flat_val_idx, weight), ...)`` stencil for a station on a GRIB2 grid."""
    lon360 = target_lon_deg if target_lon_deg >= 0.0 else target_lon_deg + 360.0
    cos_lat = max(0.05, math.cos(math.radians(target_lat)))
    dlon_all = ((lons_360 - lon360 + 180.0) % 360.0) - 180.0
    d2 = (lats - target_lat) ** 2 + (dlon_all * cos_lat) ** 2
    raw_idx = int(np.argmin(d2))

    if ni <= 0 or nj <= 0 or ni * nj != len(lats):
        return ((raw_idx, 1.0),)

    iy, ix = divmod(raw_idx, ni)
    nearest_stencil = ((_grid_to_val_index(iy, ix, ni, alt_row), 1.0),)
    if interpolate != "bilinear" or ni < 2 or nj < 2:
        return nearest_stencil

    lats_2d = lats.reshape((nj, ni))
    lons_2d = lons_360.reshape((nj, ni))

    best_uv: tuple[float, float] | None = None
    best_cell: tuple[int, int, int, int] | None = None
    best_violation = float("inf")

    for y0 in (iy - 1, iy):
        y1 = y0 + 1
        if y0 < 0 or y1 >= nj:
            continue
        for x0 in (ix - 1, ix):
            x1 = x0 + 1
            if x0 < 0 or x1 >= ni:
                continue
            lat00 = float(lats_2d[y0, x0])
            lon00 = float(lons_2d[y0, x0])
            dlat_i = float(lats_2d[y0, x1]) - lat00
            dlat_j = float(lats_2d[y1, x0]) - lat00
            dlon_i = ((float(lons_2d[y0, x1]) - lon00 + 180.0) % 360.0) - 180.0
            dlon_j = ((float(lons_2d[y1, x0]) - lon00 + 180.0) % 360.0) - 180.0
            det = dlon_i * dlat_j - dlon_j * dlat_i
            if abs(det) < 1e-10:
                continue
            rhs_lon = ((lon360 - lon00 + 180.0) % 360.0) - 180.0
            rhs_lat = target_lat - lat00
            if max(abs(rhs_lon), abs(rhs_lat)) > 2.5:
                continue
            u = (rhs_lon * dlat_j - dlon_j * rhs_lat) / det
            v = (dlon_i * rhs_lat - rhs_lon * dlat_i) / det
            viol = max(0.0, -u, u - 1.0, 0.0, -v, v - 1.0)
            if viol < best_violation:
                best_violation = viol
                best_uv = (u, v)
                best_cell = (y0, y1, x0, x1)

    if best_uv is None or best_cell is None or best_violation > 0.25:
        return nearest_stencil

    u = max(0.0, min(1.0, best_uv[0]))
    v = max(0.0, min(1.0, best_uv[1]))
    y0, y1, x0, x1 = best_cell
    return (
        (_grid_to_val_index(y0, x0, ni, alt_row), (1.0 - u) * (1.0 - v)),
        (_grid_to_val_index(y0, x1, ni, alt_row), u * (1.0 - v)),
        (_grid_to_val_index(y1, x0, ni, alt_row), (1.0 - u) * v),
        (_grid_to_val_index(y1, x1, ni, alt_row), u * v),
    )


def decode_grib2_2m_temp_for_stations(
    grib2_bytes: bytes,
    stations: Sequence[Station],
    *,
    interpolate: Literal["bilinear", "nearest"] = "bilinear",
) -> dict[str, float]:
    """Decode a GRIB2 ``TMP:2 m above ground`` message and extract bilinear-interpolated (or nearest) °C.

    Caches the fixed grid stencil per ``(Ni, Nj, lat1, lon1, alt_row, interpolate, icao)`` so subsequent
    forecast hours & cycles read ``codes_get_values(gid)`` once (~15ms). Handles NOAA NBM's
    ``alternativeRowScanning=1`` (boustrophedon odd-row reversal) accurately.
    """
    if not grib2_bytes or not stations:
        return {}
    try:
        import eccodes  # type: ignore[import-not-found]
    except Exception:
        return {}

    interp_mode: Literal["bilinear", "nearest"] = "nearest" if interpolate == "nearest" else "bilinear"
    with _ECCODES_LOCK:
        gid = None
        try:
            gid = eccodes.codes_new_from_message(grib2_bytes)
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            lat1 = int(round(float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")) * 1000))
            lon1 = int(round(float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")) * 1000))
            try:
                alt_row = int(eccodes.codes_get(gid, "alternativeRowScanning"))
            except Exception:
                alt_row = 0
            values = eccodes.codes_get_values(gid)
            n_vals = len(values)

            missing_stations = [
                st
                for st in stations
                if (ni, nj, lat1, lon1, alt_row, interp_mode, st.icao.strip().upper())
                not in _GRID_STATION_STENCIL_CACHE
            ]
            if missing_stations:
                lats = np.asarray(eccodes.codes_get_array(gid, "latitudes"), dtype=np.float64)
                lons = np.asarray(eccodes.codes_get_array(gid, "longitudes"), dtype=np.float64)
                lons_360 = np.where(lons < 0.0, lons + 360.0, lons)
                for st in missing_stations:
                    icao = st.icao.strip().upper()
                    stencil = compute_bilinear_grid_stencil(
                        lats,
                        lons_360,
                        ni,
                        nj,
                        st.lat,
                        st.lon,
                        alt_row=alt_row,
                        interpolate=interp_mode,
                    )
                    _GRID_STATION_STENCIL_CACHE[(ni, nj, lat1, lon1, alt_row, interp_mode, icao)] = stencil

            out: dict[str, float] = {}
            for st in stations:
                icao = st.icao.strip().upper()
                stencil = _GRID_STATION_STENCIL_CACHE.get((ni, nj, lat1, lon1, alt_row, interp_mode, icao))
                if not stencil:
                    continue
                acc_k = 0.0
                w_sum = 0.0
                valid = True
                for idx, wt in stencil:
                    if not (0 <= idx < n_vals):
                        valid = False
                        break
                    val_k = float(values[idx])
                    if not (170.0 <= val_k <= 350.0):
                        valid = False
                        break
                    acc_k += wt * val_k
                    w_sum += wt
                if valid and w_sum > 1e-6:
                    out[icao] = round((acc_k / w_sum) - 273.15, 3)
            return out
        except Exception as exc:
            logger.debug("GRIB2 decode failed: %s", exc)
            return {}
        finally:
            if gid is not None:
                try:
                    eccodes.codes_release(gid)
                except Exception:
                    pass


def decode_unstructured_grib2_values(grib2_bytes: bytes) -> np.ndarray | None:
    """Decode raw 1D float64 value array from an unstructured GRIB2 message (e.g., DWD ICON-D2-EPS)."""
    if not grib2_bytes:
        return None
    try:
        import eccodes  # type: ignore[import-not-found]
    except Exception:
        return None
    with _ECCODES_LOCK:
        gid = None
        try:
            gid = eccodes.codes_new_from_message(grib2_bytes)
            return np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        except Exception as exc:
            logger.debug("Unstructured GRIB2 decode failed: %s", exc)
            return None
        finally:
            if gid is not None:
                try:
                    eccodes.codes_release(gid)
                except Exception:
                    pass


def match_unstructured_grid_stations(
    cell_lats: np.ndarray,
    cell_lons: np.ndarray,
    stations: Sequence[Station],
    *,
    max_dist_km: float = ICON_D2_EPS_MAX_CELL_DIST_KM,
) -> dict[str, tuple[int, float]]:
    """Match stations to nearest unstructured icosahedral cells within ``max_dist_km``.

    Explicitly rejects out-of-domain stations (e.g. ``EPWA`` at ~115.8 km outside ICON-D2's
    eastern boundary ``20.54°E``) so boundary sentinel values are never ingested.
    """
    n = min(len(cell_lats), len(cell_lons))
    if n == 0 or not stations:
        return {}
    lats = np.asarray(cell_lats[:n], dtype=np.float64)
    lons = np.asarray(cell_lons[:n], dtype=np.float64)
    out: dict[str, tuple[int, float]] = {}
    for st in stations:
        icao = st.icao.strip().upper()
        cos_lat = max(0.05, math.cos(math.radians(st.lat)))
        dlat_km = (lats - st.lat) * 111.32
        dlon_deg = ((lons - st.lon + 180.0) % 360.0) - 180.0
        dlon_km = dlon_deg * 111.32 * cos_lat
        dist2 = dlat_km * dlat_km + dlon_km * dlon_km
        best_idx = int(np.argmin(dist2))
        best_km = math.sqrt(float(dist2[best_idx]))
        if best_km <= max_dist_km:
            out[icao] = (best_idx, round(best_km, 3))
    return out


def extract_unstructured_2m_temps_c(
    values: np.ndarray,
    station_indices: dict[str, tuple[int, float]],
) -> dict[str, float]:
    """Extract sanity-checked 2m temperatures in °C from an unstructured GRIB2 Kelvin array.

    Rejects DWD missing sentinels (e.g. ``9999.0 K``) via strict ``[-60°C, +60°C]`` guard.
    """
    n_vals = len(values)
    out: dict[str, float] = {}
    for icao, (idx, _dist_km) in station_indices.items():
        if not (0 <= idx < n_vals):
            continue
        val_k = float(values[idx])
        if not math.isfinite(val_k) or not (213.15 <= val_k <= 333.15):
            continue
        out[icao] = round(val_k - 273.15, 3)
    return out


def aggregate_icon_d2_eps_daily(
    station: Station,
    cycle_init_utc: datetime,
    member_step_tmax_c: dict[int, dict[int, float]],
    member_step_tmin_c: dict[int, dict[int, float]],
    *,
    fetched_at_utc: datetime,
    min_members: int = 5,
) -> dict[str, Any] | None:
    """Aggregate 6-hourly ``TMAX_2M``/``TMIN_2M`` across 20 ICON-D2-EPS members into daily stats.

    Each 6-hour interval ``[S-6h, S]`` is mapped to local calendar date using its midpoint
    ``cycle_init_utc + (S - 3)h`` so continuous 6-hour blocks align cleanly with station days.
    """
    tz = ZoneInfo(station.timezone)
    cyc = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
    fetched_u = ensure_utc(fetched_at_utc)

    highs_by_date: dict[str, dict[int, float]] = {}
    for mem, step_map in member_step_tmax_c.items():
        for step_h, val_c in step_map.items():
            mid_utc = cyc + timedelta(hours=int(step_h) - 3)
            d_iso = mid_utc.astimezone(tz).date().isoformat()
            prev = highs_by_date.setdefault(d_iso, {}).get(mem)
            if prev is None or val_c > prev:
                highs_by_date[d_iso][mem] = val_c

    lows_by_date: dict[str, dict[int, float]] = {}
    for mem, step_map in member_step_tmin_c.items():
        for step_h, val_c in step_map.items():
            mid_utc = cyc + timedelta(hours=int(step_h) - 3)
            d_iso = mid_utc.astimezone(tz).date().isoformat()
            prev = lows_by_date.setdefault(d_iso, {}).get(mem)
            if prev is None or val_c < prev:
                lows_by_date[d_iso][mem] = val_c

    all_dates = sorted(set(highs_by_date.keys()) | set(lows_by_date.keys()))
    by_date: dict[str, dict[str, Any]] = {}
    for d_iso in all_dates:
        entry: dict[str, Any] = {}
        h_vals = list(highs_by_date.get(d_iso, {}).values())
        if len(h_vals) >= min_members:
            arr = np.asarray(h_vals, dtype=np.float64)
            entry["high_mean_c"] = round(float(np.mean(arr)), 3)
            entry["high_std_c"] = round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3)
            entry["high_p10_c"] = round(float(np.percentile(arr, 10)), 3)
            entry["high_p90_c"] = round(float(np.percentile(arr, 90)), 3)
            entry["high_member_count"] = len(h_vals)
        l_vals = list(lows_by_date.get(d_iso, {}).values())
        if len(l_vals) >= min_members:
            arr = np.asarray(l_vals, dtype=np.float64)
            entry["low_mean_c"] = round(float(np.mean(arr)), 3)
            entry["low_std_c"] = round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3)
            entry["low_p10_c"] = round(float(np.percentile(arr, 10)), 3)
            entry["low_p90_c"] = round(float(np.percentile(arr, 90)), 3)
            entry["low_member_count"] = len(l_vals)
        if entry:
            by_date[d_iso] = entry

    if not by_date:
        return None
    latency_min = round(max(0.0, (fetched_u - cyc).total_seconds() / 60.0), 1)
    return {
        "model": "dwd_icon_d2_eps",
        "cycle_init_utc": cyc.isoformat(),
        "fetched_at_utc": fetched_u.isoformat(),
        "source_latency_min": latency_min,
        "by_date": by_date,
    }


class NoaaS3Grib2PointClient:
    """Fetches NOAA AWS S3 GRIB2 ``TMP:2 m above ground`` byte-ranges and decodes station hourly °C."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 15.0,
        max_concurrency: int = 6,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds
        self._max_concurrency = max(1, int(max_concurrency))

    async def fetch_cycle_hourly_temps(
        self,
        model: Literal["hrrr", "hrrr_subh", "nbm"],
        cycle_init_utc: datetime,
        forecast_hours: Sequence[int],
        stations: Sequence[Station],
    ) -> dict[str, dict[str, Any]]:
        """Download only the ``TMP:2 m above ground`` byte-ranges for ``forecast_hours`` and decode all stations."""
        cyc = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
        us_stations = [s for s in stations if s.country.strip().upper() == "US"]
        if not us_stations or not forecast_hours:
            return {}

        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        sem = asyncio.Semaphore(self._max_concurrency)

        async def _fetch_one(fh: int) -> list[tuple[int, dict[str, float]]]:
            async with sem:
                is_subh = model == "hrrr_subh"
                if model in ("hrrr", "hrrr_subh"):
                    idx_url = build_hrrr_s3_url(cyc, fh, subhourly=is_subh, idx=True)
                    grib_url = build_hrrr_s3_url(cyc, fh, subhourly=is_subh, idx=False)
                else:
                    idx_url = build_nbm_s3_url(cyc, fh, idx=True)
                    grib_url = build_nbm_s3_url(cyc, fh, idx=False)
                try:
                    r_idx = await client.get(idx_url)
                    if r_idx.status_code != 200 or not r_idx.text:
                        return []
                    entries = parse_grib2_idx(r_idx.text, target_vars=("TMP:2 m above ground",))
                    if not entries:
                        return []
                    if not is_subh:
                        r_grib = await client.get(grib_url, headers={"Range": entries[0].range_header})
                        if r_grib.status_code not in (200, 206) or not r_grib.content:
                            return []
                        temps = await asyncio.to_thread(
                            decode_grib2_2m_temp_for_stations, r_grib.content, us_stations
                        )
                        return [(fh * 60, temps)] if temps else []

                    sub_results: list[tuple[int, dict[str, float]]] = []
                    for ent in entries:
                        off_min = parse_subh_offset_minutes(ent.forecast_str)
                        if off_min is None:
                            continue
                        r_grib = await client.get(grib_url, headers={"Range": ent.range_header})
                        if r_grib.status_code not in (200, 206) or not r_grib.content:
                            continue
                        temps = await asyncio.to_thread(
                            decode_grib2_2m_temp_for_stations, r_grib.content, us_stations
                        )
                        if temps:
                            sub_results.append((off_min, temps))
                    return sub_results
                except Exception:
                    return []

        try:
            nested = await asyncio.gather(*(_fetch_one(int(fh)) for fh in sorted(set(forecast_hours))))
        finally:
            if owns:
                await client.aclose()

        fetched_u = ensure_utc(self._clock.now())
        latency_min = round(max(0.0, (fetched_u - cyc).total_seconds() / 60.0), 1)
        by_station_pts: dict[str, dict[int, float]] = {s.icao.strip().upper(): {} for s in us_stations}
        for group in nested:
            for offset_min, temps_map in group:
                for icao, val_c in temps_map.items():
                    by_station_pts[icao][offset_min] = val_c

        out: dict[str, dict[str, Any]] = {}
        min_points = 4
        for icao, pt_map in by_station_pts.items():
            if len(pt_map) >= min_points:
                ordered = sorted(pt_map.items(), key=lambda kv: kv[0])
                out[icao] = {
                    "model": model,
                    "cycle_init_utc": cyc.isoformat(),
                    "fetched_at_utc": fetched_u.isoformat(),
                    "source_latency_min": latency_min,
                    "hourly_timestamps_utc": [(cyc + timedelta(minutes=m)).isoformat() for m, _ in ordered],
                    "hourly_c": [v for _, v in ordered],
                }
        return out


class NoaaS3IdxProbeClient:
    """Lightweight AWS S3 ``.idx`` cycle-availability & byte-range probe (zero full-GRIB download)."""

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

    async def probe_latest_cycle(
        self,
        model: Literal["hrrr", "hrrr_subh", "nbm"],
        *,
        forecast_hour: int = 1,
        max_lookback_hours: int = 4,
    ) -> dict[str, Any] | None:
        """Probe latest available NOAA S3 cycle ``.idx`` and return latency + ``TMP:2 m`` byte range."""
        now_u = ensure_utc(self._clock.now())
        base_cycle = (now_u - timedelta(minutes=45)).replace(minute=0, second=0, microsecond=0)
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            for back_h in range(max_lookback_hours):
                cyc = base_cycle - timedelta(hours=back_h)
                if model == "hrrr":
                    url = build_hrrr_s3_url(cyc, forecast_hour, subhourly=False, idx=True)
                    target_vars = ("TMP:2 m above ground",)
                elif model == "hrrr_subh":
                    url = build_hrrr_s3_url(cyc, forecast_hour, subhourly=True, idx=True)
                    target_vars = ("TMP:2 m above ground",)
                else:
                    url = build_nbm_s3_url(cyc, forecast_hour, idx=True)
                    target_vars = ("TMP:2 m above ground", "TMAX:2 m above ground", "TMIN:2 m above ground")

                try:
                    resp = await client.get(url)
                except httpx.HTTPError:
                    continue
                if resp.status_code != 200 or not resp.text:
                    continue
                entries = parse_grib2_idx(resp.text, target_vars=target_vars)
                if not entries:
                    continue
                latency_min = round((now_u - cyc).total_seconds() / 60.0, 1)
                return {
                    "model": model,
                    "cycle_init_utc": cyc.isoformat(),
                    "fetched_at_utc": now_u.isoformat(),
                    "source_latency_min": latency_min,
                    "idx_url": url,
                    "tmp_2m_entries": [
                        {
                            "variable": e.variable,
                            "forecast": e.forecast_str,
                            "range": e.range_header,
                            "bytes": e.estimated_bytes,
                        }
                        for e in entries[:4]
                    ],
                }
            return None
        finally:
            if owns:
                await client.aclose()


# --------------------------------------------------------------------------------------
# 3. NWS Hourly Gridpoints (api.weather.gov forecastHourly) shadow client
# --------------------------------------------------------------------------------------


def parse_nws_hourly_gridpoints(
    payload: dict[str, Any],
    *,
    fetched_at_utc: datetime,
    max_hours: int = 72,
) -> dict[str, Any] | None:
    """Parse ``api.weather.gov`` ``forecastHourly`` GeoJSON into compact hourly °C shadow payload."""
    props = payload.get("properties")
    if not isinstance(props, dict):
        return None
    periods = props.get("periods")
    if not isinstance(periods, list) or not periods:
        return None

    timestamps_utc: list[str] = []
    temps_c: list[float] = []
    for period in periods[:max_hours]:
        if not isinstance(period, dict):
            continue
        start_raw = period.get("startTime")
        temp_val = period.get("temperature")
        if not isinstance(start_raw, str) or temp_val is None:
            continue
        try:
            dt_u = _parse_iso_utc(start_raw)
            val_c = _to_c(float(temp_val), str(period.get("temperatureUnit") or "F"))
        except (TypeError, ValueError):
            continue
        timestamps_utc.append(dt_u.isoformat())
        temps_c.append(val_c)

    if len(temps_c) < 6:
        return None

    fetched_u = ensure_utc(fetched_at_utc)
    raw_updated = props.get("updateTime") or props.get("generatedAt")
    cycle_init = _parse_iso_utc(str(raw_updated)) if isinstance(raw_updated, str) else fetched_u
    latency_min = round(max(0.0, (fetched_u - cycle_init).total_seconds() / 60.0), 1)
    return {
        "cycle_init_utc": cycle_init.isoformat(),
        "fetched_at_utc": fetched_u.isoformat(),
        "source_latency_min": latency_min,
        "hourly_timestamps_utc": timestamps_utc,
        "hourly_c": temps_c,
    }


def parse_nws_wfo_minmax(
    payload: dict[str, Any],
    *,
    station_tz: str,
    fetched_at_utc: datetime,
) -> dict[str, Any] | None:
    """Parse ``api.weather.gov`` raw ``gridpoints/{wfo}/{x},{y}`` official WFO max/min temperatures."""
    props = payload.get("properties")
    if not isinstance(props, dict):
        return None
    tz = ZoneInfo(station_tz)

    def _extract_by_date(field_name: str) -> dict[str, float]:
        node = props.get(field_name)
        if not isinstance(node, dict):
            return {}
        uom = str(node.get("uom") or "").lower()
        is_f = "degf" in uom
        out: dict[str, float] = {}
        for item in node.get("values") or ():
            if not isinstance(item, dict):
                continue
            vt = item.get("validTime")
            val = item.get("value")
            if not isinstance(vt, str) or val is None:
                continue
            start_str = vt.split("/", 1)[0]
            try:
                dt_u = _parse_iso_utc(start_str)
                val_c = _to_c(float(val), "F" if is_f else "C")
            except (TypeError, ValueError):
                continue
            # NWS maxTemperature intervals start around 12Z (morning local); minTemperature often starts 00Z-08Z.
            # Shift by +6h when mapping to local calendar date so evening-start min windows map cleanly to target morning.
            anchor_local = (dt_u + timedelta(hours=6)).astimezone(tz).date().isoformat()
            out[anchor_local] = val_c
        return out

    max_by_date = _extract_by_date("maxTemperature")
    min_by_date = _extract_by_date("minTemperature")
    if not max_by_date and not min_by_date:
        return None

    fetched_u = ensure_utc(fetched_at_utc)
    raw_updated = props.get("updateTime") or props.get("validTimes")
    cycle_init = (
        _parse_iso_utc(str(raw_updated).split("/", 1)[0])
        if isinstance(raw_updated, str) and raw_updated
        else fetched_u
    )
    latency_min = round(max(0.0, (fetched_u - cycle_init).total_seconds() / 60.0), 1)
    return {
        "cycle_init_utc": cycle_init.isoformat(),
        "fetched_at_utc": fetched_u.isoformat(),
        "source_latency_min": latency_min,
        "max_c_by_date": max_by_date,
        "min_c_by_date": min_by_date,
    }


class NwsHourlyGridpointClient:
    """Sanctioned async client for ``api.weather.gov`` ``forecastHourly`` & WFO ``forecastGridData``."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._user_agent = user_agent
        self._timeout_seconds = timeout_seconds
        self._hourly_url_cache: dict[str, str] = {}
        self._griddata_url_cache: dict[str, str] = {}

    async def _resolve_urls(
        self,
        client: httpx.AsyncClient,
        station: Station,
        headers: dict[str, str],
    ) -> tuple[str | None, str | None]:
        icao = station.icao.strip().upper()
        hourly_url = self._hourly_url_cache.get(icao)
        grid_url = self._griddata_url_cache.get(icao)
        if hourly_url is None and grid_url is None:
            pts_url = NWS_POINTS_URL_TEMPLATE.format(lat=station.lat, lon=station.lon)
            pts_resp = await client.get(pts_url, headers=headers)
            pts_resp.raise_for_status()
            props = (pts_resp.json() or {}).get("properties") or {}
            hourly_url = str(props.get("forecastHourly") or "") or None
            grid_url = str(props.get("forecastGridData") or "") or None
            if hourly_url:
                self._hourly_url_cache[icao] = hourly_url
            if grid_url:
                self._griddata_url_cache[icao] = grid_url
        return hourly_url, grid_url

    async def fetch_hourly(self, station: Station) -> dict[str, Any] | None:
        if station.country.strip().upper() != "US":
            return None
        headers = {"User-Agent": self._user_agent, "Accept": "application/geo+json"}
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            hourly_url, _ = await self._resolve_urls(client, station, headers)
            if not hourly_url:
                return None
            fc_resp = await client.get(hourly_url, headers=headers)
            fc_resp.raise_for_status()
            return parse_nws_hourly_gridpoints(
                fc_resp.json(),
                fetched_at_utc=self._clock.now(),
            )
        finally:
            if owns:
                await client.aclose()

    async def fetch_wfo_minmax(self, station: Station) -> dict[str, Any] | None:
        if station.country.strip().upper() != "US":
            return None
        headers = {"User-Agent": self._user_agent, "Accept": "application/geo+json"}
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            _, grid_url = await self._resolve_urls(client, station, headers)
            if not grid_url:
                return None
            gd_resp = await client.get(grid_url, headers=headers)
            gd_resp.raise_for_status()
            return parse_nws_wfo_minmax(
                gd_resp.json(),
                station_tz=station.timezone,
                fetched_at_utc=self._clock.now(),
            )
        finally:
            if owns:
                await client.aclose()


class OpenMeteoNationalLocalClient:
    """Sanctioned async client for national high-res deterministic models via ``api.open-meteo.com``."""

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
        icao = station.icao.strip().upper()
        model = NATIONAL_LOCAL_MODEL_BY_STATION.get(icao)
        if not model:
            return None
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            resp = await client.get(
                OPEN_METEO_FORECAST_URL,
                params={
                    "latitude": round(station.lat, 4),
                    "longitude": round(station.lon, 4),
                    "hourly": "temperature_2m",
                    "models": model,
                    "forecast_days": 3,
                    "timezone": "UTC",
                },
            )
            resp.raise_for_status()
            hourly = (resp.json() or {}).get("hourly") or {}
            raw_times = hourly.get("time") or []
            raw_temps = hourly.get("temperature_2m") or []
            timestamps_utc: list[str] = []
            temps_c: list[float] = []
            for t_str, val in zip(raw_times, raw_temps):
                if val is None or not isinstance(t_str, str):
                    continue
                try:
                    dt_u = _parse_iso_utc(t_str)
                    v_c = round(float(val), 3)
                except (TypeError, ValueError):
                    continue
                timestamps_utc.append(dt_u.isoformat())
                temps_c.append(v_c)
            if len(temps_c) < 12:
                return None
            fetched_u = ensure_utc(self._clock.now())
            return {
                "model": model,
                "fetched_at_utc": fetched_u.isoformat(),
                "hourly_timestamps_utc": timestamps_utc,
                "hourly_c": temps_c,
            }
        finally:
            if owns:
                await client.aclose()


class EcmwfAifsOpenDataClient:
    """Sanctioned ECMWF Open Data 0.25-deg AIFS `.index` probe and byte-range 2m temperature decoder."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 10.0,
        max_concurrency: int = 4,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds
        self._max_concurrency = max(1, int(max_concurrency))

    async def probe_latest_cycle(
        self,
        *,
        step_hours: int = 6,
        max_lookback_hours: int = 24,
    ) -> dict[str, Any] | None:
        """Probe latest available 00/06/12/18Z AIFS `.index` on data.ecmwf.int."""
        now_u = ensure_utc(self._clock.now())
        base_hr = ((now_u - timedelta(hours=5)).hour // 6) * 6
        base_cycle = (now_u - timedelta(hours=5)).replace(hour=base_hr, minute=0, second=0, microsecond=0)
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            for back_h in range(0, max_lookback_hours + 1, 6):
                cyc = base_cycle - timedelta(hours=back_h)
                idx_url = build_ecmwf_aifs_url(cyc, step_hours, idx=True)
                try:
                    resp = await client.get(idx_url)
                except httpx.HTTPError:
                    continue
                if resp.status_code != 200 or not resp.text:
                    continue
                entries = parse_ecmwf_aifs_index(resp.text, target_param="2t", target_levtype="sfc")
                if not entries:
                    continue
                latency_min = round((now_u - cyc).total_seconds() / 60.0, 1)
                return {
                    "model": "ecmwf_aifs",
                    "cycle_init_utc": cyc.isoformat(),
                    "fetched_at_utc": now_u.isoformat(),
                    "source_latency_min": latency_min,
                    "index_url": idx_url,
                    "entries": [
                        {
                            "variable": e.variable,
                            "level": e.level,
                            "forecast": e.forecast_str,
                            "range": e.range_header,
                            "bytes": e.estimated_bytes,
                        }
                        for e in entries[:4]
                    ],
                }
            return None
        finally:
            if owns:
                await client.aclose()

    async def fetch_cycle_step_temps(
        self,
        cycle_init_utc: datetime,
        step_hours_list: Sequence[int],
        stations: Sequence[Station],
    ) -> dict[str, dict[str, Any]]:
        """Download ``2t`` byte-ranges for ``step_hours_list`` from ECMWF Open Data and decode per station."""
        cyc = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
        target_stations = [s for s in stations if s.country.strip().upper() != "US"]
        if not target_stations or not step_hours_list:
            return {}
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        sem = asyncio.Semaphore(self._max_concurrency)

        async def _fetch_step(step_h: int) -> tuple[int, dict[str, float]]:
            async with sem:
                idx_url = build_ecmwf_aifs_url(cyc, step_h, idx=True)
                grib_url = build_ecmwf_aifs_url(cyc, step_h, idx=False)
                try:
                    r_idx = await client.get(idx_url)
                    if r_idx.status_code != 200 or not r_idx.text:
                        return step_h, {}
                    entries = parse_ecmwf_aifs_index(r_idx.text, target_param="2t", target_levtype="sfc")
                    if not entries:
                        return step_h, {}
                    r_grib = await client.get(grib_url, headers={"Range": entries[0].range_header})
                    if r_grib.status_code not in (200, 206) or not r_grib.content:
                        return step_h, {}
                    temps = await asyncio.to_thread(
                        decode_grib2_2m_temp_for_stations, r_grib.content, target_stations
                    )
                    return step_h, temps
                except Exception:
                    return step_h, {}

        try:
            results = await asyncio.gather(*(_fetch_step(int(sh)) for sh in sorted(set(step_hours_list))))
        finally:
            if owns:
                await client.aclose()

        fetched_u = ensure_utc(self._clock.now())
        latency_min = round(max(0.0, (fetched_u - cyc).total_seconds() / 60.0), 1)
        by_station_ts: dict[str, list[str]] = {s.icao.strip().upper(): [] for s in target_stations}
        by_station_c: dict[str, list[float]] = {s.icao.strip().upper(): [] for s in target_stations}
        for sh, temps_map in sorted(results, key=lambda kv: kv[0]):
            if not temps_map:
                continue
            valid_iso = (cyc + timedelta(hours=sh)).isoformat()
            for icao, val_c in temps_map.items():
                by_station_ts[icao].append(valid_iso)
                by_station_c[icao].append(val_c)

        out: dict[str, dict[str, Any]] = {}
        for icao, vals in by_station_c.items():
            if len(vals) >= 2:
                out[icao] = {
                    "model": "ecmwf_aifs",
                    "cycle_init_utc": cyc.isoformat(),
                    "fetched_at_utc": fetched_u.isoformat(),
                    "source_latency_min": latency_min,
                    "hourly_timestamps_utc": by_station_ts[icao],
                    "hourly_c": vals,
                }
        return out


class DwdIconD2ProbeClient:
    """Sanctioned DWD Open Data HTTP HEAD cycle-availability probe for ICON-D2 2m temperature."""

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

    async def probe_latest_cycle(
        self,
        *,
        step_hours: int = 1,
        max_lookback_hours: int = 9,
    ) -> dict[str, Any] | None:
        """Probe latest 3-hourly ICON-D2 cycle on opendata.dwd.de via lightweight HEAD request."""
        now_u = ensure_utc(self._clock.now())
        base_hr = ((now_u - timedelta(hours=1)).hour // 3) * 3
        base_cycle = (now_u - timedelta(hours=1)).replace(hour=base_hr, minute=0, second=0, microsecond=0)
        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        try:
            for back_h in range(0, max_lookback_hours + 1, 3):
                cyc = base_cycle - timedelta(hours=back_h)
                url = build_dwd_icon_d2_url(cyc, step_hours)
                try:
                    resp = await client.head(url)
                except httpx.HTTPError:
                    continue
                if resp.status_code != 200:
                    continue
                latency_min = round((now_u - cyc).total_seconds() / 60.0, 1)
                raw_len = resp.headers.get("content-length")
                return {
                    "model": "dwd_icon_d2",
                    "cycle_init_utc": cyc.isoformat(),
                    "fetched_at_utc": now_u.isoformat(),
                    "source_latency_min": latency_min,
                    "probe_url": url,
                    "tmax_probe_url": build_dwd_icon_d2_url(cyc, step_hours, param="TMAX_2M"),
                    "tmin_probe_url": build_dwd_icon_d2_url(cyc, step_hours, param="TMIN_2M"),
                    "content_length": int(raw_len) if raw_len and raw_len.isdigit() else None,
                }
            return None
        finally:
            if owns:
                await client.aclose()


class DwdIconD2EpsShadowClient:
    """Fleet-shared shadow client for DWD Open Data 20-member 2.2 km ICON-D2-EPS.

    Downloads static icosahedral ``CLAT``/``CLON`` coordinates once per process, caches
    nearest in-domain cell indices (``dist_km <= 10.0``), and fetches 6-hourly continuous
    ``TMAX_2M``/``TMIN_2M`` across members ``01..20`` once per 3-hour cycle.
    """

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        timeout_seconds: float = 15.0,
        max_concurrency: int = 4,
    ) -> None:
        self._external_client = client
        self._clock: Clock = clock or SystemClock()
        self._timeout_seconds = timeout_seconds
        self._max_concurrency = max(1, int(max_concurrency))
        self._cell_coords: tuple[np.ndarray, np.ndarray] | None = None
        self._station_indices_cache: dict[str, tuple[int, float]] = {}

    async def _ensure_station_indices(
        self,
        client: httpx.AsyncClient,
        cycle_init_utc: datetime,
        stations: Sequence[Station],
    ) -> dict[str, tuple[int, float]]:
        missing = [s for s in stations if s.icao.strip().upper() not in self._station_indices_cache]
        if not missing:
            return {
                s.icao.strip().upper(): self._station_indices_cache[s.icao.strip().upper()]
                for s in stations
                if s.icao.strip().upper() in self._station_indices_cache
            }

        if self._cell_coords is None:
            r_lat = await client.get(build_dwd_icon_d2_eps_coord_url(cycle_init_utc, coord="CLAT"))
            r_lon = await client.get(build_dwd_icon_d2_eps_coord_url(cycle_init_utc, coord="CLON"))
            if r_lat.status_code != 200 or r_lon.status_code != 200:
                return {}
            lats = await asyncio.to_thread(decode_unstructured_grib2_values, r_lat.content)
            lons = await asyncio.to_thread(decode_unstructured_grib2_values, r_lon.content)
            if lats is None or lons is None or len(lats) == 0 or len(lats) != len(lons):
                return {}
            self._cell_coords = (lats, lons)

        matched = match_unstructured_grid_stations(self._cell_coords[0], self._cell_coords[1], missing)
        self._station_indices_cache.update(matched)
        return {
            s.icao.strip().upper(): self._station_indices_cache[s.icao.strip().upper()]
            for s in stations
            if s.icao.strip().upper() in self._station_indices_cache
        }

    async def fetch_cycle_daily_ensemble(
        self,
        cycle_init_utc: datetime,
        stations: Sequence[Station],
        *,
        step_hours: Sequence[int] = ICON_D2_EPS_6H_STEPS,
        members: Sequence[int] = tuple(range(1, ICON_D2_EPS_MEMBER_COUNT + 1)),
    ) -> dict[str, dict[str, Any]]:
        """Fetch 20-member 6h ``TMAX_2M``/``TMIN_2M`` for all in-domain EU stations in one cycle."""
        cyc = ensure_utc(cycle_init_utc).replace(minute=0, second=0, microsecond=0)
        domain_stations = [s for s in stations if s.icao.strip().upper() in ICON_D2_DOMAIN_STATIONS]
        if not domain_stations or not step_hours or not members:
            return {}

        owns = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        sem = asyncio.Semaphore(self._max_concurrency)
        try:
            station_indices = await self._ensure_station_indices(client, cyc, domain_stations)
            if not station_indices:
                return {}

            async def _fetch_one(param: str, mem: int, step_h: int) -> tuple[str, int, int, dict[str, float]]:
                async with sem:
                    url = build_dwd_icon_d2_eps_url(cyc, mem, step_h, param=param)
                    try:
                        resp = await client.get(url)
                        if resp.status_code != 200 or not resp.content:
                            return param, mem, step_h, {}
                        vals = await asyncio.to_thread(decode_unstructured_grib2_values, resp.content)
                        if vals is None:
                            return param, mem, step_h, {}
                        return param, mem, step_h, extract_unstructured_2m_temps_c(vals, station_indices)
                    except Exception:
                        return param, mem, step_h, {}

            tasks = [
                _fetch_one(param, int(mem), int(sh))
                for param in ("TMAX_2M", "TMIN_2M")
                for sh in sorted(set(step_hours))
                for mem in sorted(set(members))
            ]
            results = await asyncio.gather(*tasks)
        finally:
            if owns:
                await client.aclose()

        tmax_by_st: dict[str, dict[int, dict[int, float]]] = {s.icao.strip().upper(): {} for s in domain_stations}
        tmin_by_st: dict[str, dict[int, dict[int, float]]] = {s.icao.strip().upper(): {} for s in domain_stations}
        for param, mem, step_h, temp_map in results:
            target = tmax_by_st if param == "TMAX_2M" else tmin_by_st
            for icao, val_c in temp_map.items():
                target[icao].setdefault(mem, {})[step_h] = val_c

        fetched_u = ensure_utc(self._clock.now())
        out: dict[str, dict[str, Any]] = {}
        for st in domain_stations:
            icao = st.icao.strip().upper()
            agg = aggregate_icon_d2_eps_daily(
                st,
                cyc,
                tmax_by_st.get(icao, {}),
                tmin_by_st.get(icao, {}),
                fetched_at_utc=fetched_u,
            )
            if agg is not None:
                if icao in station_indices:
                    agg["grid_cell_dist_km"] = station_indices[icao][1]
                out[icao] = agg
        return out


# --------------------------------------------------------------------------------------
# 4. Shadow orchestrator (cached per-station + fleet-shared S3 cycle probes)
# --------------------------------------------------------------------------------------


class DirectNwpShadowFeed:
    """Phase-1 shadow collector for ``EnsembleSnapshot.metadata['direct_nwp']``.

    - Per US station: fetches ``NWS Hourly Gridpoints`` (``forecastHourly``).
    - Fleet-shared (cached 20m across all US stations): probes ``HRRR``, ``HRRR subh`` (15m),
      and ``NBM`` latest cycle ``.idx`` availability & latency on AWS Open Data S3.
    - Never raises on upstream errors so the live trading loop is 100% isolated.
    """

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        client: httpx.AsyncClient | None = None,
        enabled: bool = True,
        station_cache_minutes: int = 30,
        s3_probe_cache_minutes: int = 20,
        enable_grib2_decode: bool = True,
        enable_icon_d2_eps_shadow: bool = False,
        enable_c2_extremes_shadow: bool = False,
        enable_c3_regional_shadow: bool = False,
        failure_cooldown_minutes: int = 20,
    ) -> None:
        self._clock: Clock = clock or SystemClock()
        self.enabled = bool(enabled)
        self.enable_grib2_decode = bool(enable_grib2_decode)
        self.enable_icon_d2_eps_shadow = bool(enable_icon_d2_eps_shadow)
        self.enable_c2_extremes_shadow = bool(enable_c2_extremes_shadow)
        self.enable_c3_regional_shadow = bool(enable_c3_regional_shadow)
        self._failure_cooldown = timedelta(minutes=max(1, int(failure_cooldown_minutes)))
        self._failure_until: dict[str, datetime] = {}
        self._nws_hourly = NwsHourlyGridpointClient(client=client, clock=self._clock)
        self._national_local = OpenMeteoNationalLocalClient(client=client, clock=self._clock)
        self._s3_probe = NoaaS3IdxProbeClient(client=client, clock=self._clock)
        self._s3_grib = NoaaS3Grib2PointClient(client=client, clock=self._clock)
        self._ecmwf_aifs = EcmwfAifsOpenDataClient(client=client, clock=self._clock)
        self._dwd_icon_d2 = DwdIconD2ProbeClient(client=client, clock=self._clock)
        self._dwd_icon_d2_eps = DwdIconD2EpsShadowClient(client=client, clock=self._clock)
        from weather_quant.feeds.c2_extremes import (
            EcmwfIfsExtremesClient,
            NoaaNbmV51MinMaxClient,
            NoaaRrfsV1Client,
        )
        from weather_quant.feeds.c3_regional import (
            IntradaySubDegreeLeadClient,
            MeteoSwissIconCh1Client,
            MetNorwayLocationforecastClient,
        )

        self._rrfs_v1 = NoaaRrfsV1Client(client=client, clock=self._clock)
        self._nbm_v51_minmax = NoaaNbmV51MinMaxClient(client=client, clock=self._clock)
        self._ecmwf_ifs_ext = EcmwfIfsExtremesClient(client=client, clock=self._clock)
        self._meteoswiss_ch1 = MeteoSwissIconCh1Client(client=client, clock=self._clock)
        self._metno_client = MetNorwayLocationforecastClient(client=client, clock=self._clock)
        self._intraday_lead = IntradaySubDegreeLeadClient(client=client, clock=self._clock)
        self._station_ttl = timedelta(minutes=max(5, station_cache_minutes))
        self._s3_ttl = timedelta(minutes=max(5, s3_probe_cache_minutes))
        self._station_cache: dict[str, tuple[datetime, dict[str, Any]]] = {}
        self._wfo_minmax_cache: dict[str, tuple[datetime, dict[str, Any]]] = {}
        self._national_local_cache: dict[str, tuple[datetime, dict[str, Any]]] = {}
        self._s3_cache: tuple[datetime, dict[str, Any]] | None = None
        self._intl_direct_cache: tuple[datetime, dict[str, Any]] | None = None
        self._ecmwf_aifs_series_cache: tuple[str, dict[str, dict[str, Any]]] | None = None
        self._ecmwf_ifs_ext_cache: tuple[str, dict[str, dict[str, dict[str, Any]]]] | None = None
        self._rrfs_ext_cache: tuple[str, dict[str, dict[str, dict[str, Any]]]] | None = None
        self._nbm_minmax_cache: tuple[str, dict[str, dict[str, Any]]] | None = None
        self._meteoswiss_ch1_cache: tuple[datetime, str, dict[str, dict[str, Any]]] | None = None
        self._metno_cache: dict[str, tuple[datetime, dict[str, Any]]] = {}
        self._intraday_lead_cache: dict[str, tuple[datetime, dict[str, Any]]] = {}
        self._icon_d2_eps_cache: tuple[str, dict[str, dict[str, Any]]] | None = None
        self._grib_hourly_cache: dict[str, tuple[str, dict[str, dict[str, Any]]]] = {}

    def _in_failure_cooldown(self, key: str, now_u: datetime) -> bool:
        until = self._failure_until.get(key)
        return until is not None and now_u < until

    def _mark_failure(self, key: str, now_u: datetime) -> None:
        expired = [k for k, until in self._failure_until.items() if now_u >= until]
        for k in expired:
            self._failure_until.pop(k, None)
        self._failure_until[key] = now_u + self._failure_cooldown

    def _clear_failure(self, key: str) -> None:
        self._failure_until.pop(key, None)

    async def get_shadow_payload(
        self,
        station: Station,
        *,
        active_events: Sequence[WeatherEvent] = (),
    ) -> dict[str, Any]:
        """Return cycle-aware shadow ``direct_nwp`` metadata dict (US: NWS/HRRR/NBM; non-US: national + ECMWF AIFS/DWD)."""
        if not self.enabled:
            return {}
        now_u = ensure_utc(self._clock.now())
        icao = station.icao.strip().upper()
        if station.country.strip().upper() != "US":
            intl_payload: dict[str, Any] = {}
            if icao in NATIONAL_LOCAL_MODEL_BY_STATION:
                cached_nat = self._national_local_cache.get(icao)
                nat_due = cached_nat is None or should_refresh_station_ensemble(
                    station=station,
                    last_fetched_utc=cached_nat[0],
                    now_utc=now_u,
                    active_events=active_events,
                    intl_min_floor_minutes=30.0,
                    intl_fallback_ttl_minutes=60.0,
                )
                if not nat_due and cached_nat is not None:
                    nat_data = cached_nat[1]
                elif self._in_failure_cooldown(f"nat:{icao}", now_u):
                    nat_data = cached_nat[1] if cached_nat is not None else {}
                else:
                    try:
                        nat_data = await self._national_local.fetch_hourly(station) or {}
                    except Exception as exc:
                        logger.debug("DirectNwpShadowFeed national local failed for %s: %s", icao, exc)
                        nat_data = {}
                    if nat_data:
                        self._clear_failure(f"nat:{icao}")
                        self._national_local_cache[icao] = (now_u, nat_data)
                    else:
                        self._mark_failure(f"nat:{icao}", now_u)
                        nat_data = cached_nat[1] if cached_nat is not None else {}
                if nat_data:
                    intl_payload["national_local_hourly"] = nat_data

            # Fleet-shared public direct feeds for EU/ASIA (ECMWF Open Data AIFS + DWD ICON-D2)
            if self._intl_direct_cache is not None and (now_u - self._intl_direct_cache[0]) < self._s3_ttl:
                intl_probes = self._intl_direct_cache[1]
            elif self._in_failure_cooldown("intl_probes", now_u):
                intl_probes = self._intl_direct_cache[1] if self._intl_direct_cache is not None else {}
            else:
                intl_probes = {}
                try:
                    aifs_res = await self._ecmwf_aifs.probe_latest_cycle()
                    if aifs_res is not None:
                        intl_probes["ecmwf_aifs_direct_cycle"] = aifs_res
                except Exception as exc:
                    logger.debug("DirectNwpShadowFeed ECMWF AIFS probe failed: %s", exc)
                try:
                    dwd_res = await self._dwd_icon_d2.probe_latest_cycle()
                    if dwd_res is not None:
                        intl_probes["dwd_icon_d2_cycle"] = dwd_res
                except Exception as exc:
                    logger.debug("DirectNwpShadowFeed DWD ICON-D2 probe failed: %s", exc)
                if self.enable_c2_extremes_shadow:
                    try:
                        ifs_res = await self._ecmwf_ifs_ext.probe_latest_cycle()
                        if ifs_res is not None:
                            intl_probes["ecmwf_ifs_extremes_cycle"] = ifs_res
                    except Exception as exc:
                        logger.debug("DirectNwpShadowFeed ECMWF IFS extremes probe failed: %s", exc)
                if intl_probes:
                    self._clear_failure("intl_probes")
                    self._intl_direct_cache = (now_u, intl_probes)
                else:
                    self._mark_failure("intl_probes", now_u)
                    intl_probes = self._intl_direct_cache[1] if self._intl_direct_cache is not None else {}

            if "ecmwf_aifs_direct_cycle" in intl_probes:
                aifs_cyc = intl_probes["ecmwf_aifs_direct_cycle"]
                intl_payload["ecmwf_aifs_direct_cycle"] = aifs_cyc
                cyc_iso = aifs_cyc.get("cycle_init_utc") if isinstance(aifs_cyc, dict) else None
                if self.enable_grib2_decode and isinstance(cyc_iso, str):
                    aifs_fail_key = f"aifs_grib:{cyc_iso}"
                    if self._ecmwf_aifs_series_cache is not None and self._ecmwf_aifs_series_cache[0] == cyc_iso:
                        aifs_map = self._ecmwf_aifs_series_cache[1]
                    elif self._in_failure_cooldown(aifs_fail_key, now_u):
                        aifs_map = self._ecmwf_aifs_series_cache[1] if self._ecmwf_aifs_series_cache else {}
                    else:
                        intl_fleet = [s for s in STATION_CATALOG.values() if s.country.strip().upper() != "US"]
                        try:
                            aifs_map = await self._ecmwf_aifs.fetch_cycle_step_temps(
                                _parse_iso_utc(cyc_iso),
                                (0, 6, 12, 18, 24, 30, 36),
                                intl_fleet,
                            )
                        except Exception as exc:
                            logger.debug("DirectNwpShadowFeed ECMWF AIFS GRIB2 decode failed: %s", exc)
                            aifs_map = {}
                        if aifs_map:
                            self._clear_failure(aifs_fail_key)
                            self._ecmwf_aifs_series_cache = (cyc_iso, aifs_map)
                        else:
                            self._mark_failure(aifs_fail_key, now_u)
                            aifs_map = self._ecmwf_aifs_series_cache[1] if self._ecmwf_aifs_series_cache else {}
                    if icao in aifs_map:
                        intl_payload["ecmwf_aifs_direct_hourly"] = aifs_map[icao]
            if self.enable_c2_extremes_shadow and "ecmwf_ifs_extremes_cycle" in intl_probes:
                ifs_cyc = intl_probes["ecmwf_ifs_extremes_cycle"]
                intl_payload["ecmwf_ifs_extremes_cycle"] = ifs_cyc
                ifs_cyc_iso = ifs_cyc.get("cycle_init_utc") if isinstance(ifs_cyc, dict) else None
                if self.enable_grib2_decode and isinstance(ifs_cyc_iso, str):
                    ifs_fail_key = f"ecmwf_ifs_ext:{ifs_cyc_iso}"
                    if self._ecmwf_ifs_ext_cache is not None and self._ecmwf_ifs_ext_cache[0] == ifs_cyc_iso:
                        ifs_map = self._ecmwf_ifs_ext_cache[1]
                    elif self._in_failure_cooldown(ifs_fail_key, now_u):
                        ifs_map = self._ecmwf_ifs_ext_cache[1] if self._ecmwf_ifs_ext_cache else {}
                    else:
                        from weather_quant.feeds.c2_extremes import ECMWF_IFS_3H_STEPS

                        all_fleet = list(STATION_CATALOG.values())
                        try:
                            ifs_map = await asyncio.wait_for(
                                self._ecmwf_ifs_ext.fetch_cycle_extremes(
                                    _parse_iso_utc(ifs_cyc_iso),
                                    ECMWF_IFS_3H_STEPS,
                                    all_fleet,
                                ),
                                timeout=35.0,
                            )
                        except Exception as exc:
                            logger.debug("DirectNwpShadowFeed ECMWF IFS mx2t3/mn2t3 decode failed: %r", exc)
                            ifs_map = {}
                        if ifs_map:
                            self._clear_failure(ifs_fail_key)
                            self._ecmwf_ifs_ext_cache = (ifs_cyc_iso, ifs_map)
                        else:
                            self._mark_failure(ifs_fail_key, now_u)
                            ifs_map = self._ecmwf_ifs_ext_cache[1] if self._ecmwf_ifs_ext_cache else {}
                    if icao in ifs_map:
                        intl_payload.update(ifs_map[icao])
            if icao in ICON_D2_DOMAIN_STATIONS and "dwd_icon_d2_cycle" in intl_probes:
                dwd_cyc = intl_probes["dwd_icon_d2_cycle"]
                intl_payload["dwd_icon_d2_cycle"] = dwd_cyc
                dwd_cyc_iso = dwd_cyc.get("cycle_init_utc") if isinstance(dwd_cyc, dict) else None
                if self.enable_grib2_decode and self.enable_icon_d2_eps_shadow and isinstance(dwd_cyc_iso, str):
                    eps_fail_key = f"icon_d2_eps:{dwd_cyc_iso}"
                    if self._icon_d2_eps_cache is not None and self._icon_d2_eps_cache[0] == dwd_cyc_iso:
                        eps_map = self._icon_d2_eps_cache[1]
                    elif self._in_failure_cooldown(eps_fail_key, now_u):
                        eps_map = self._icon_d2_eps_cache[1] if self._icon_d2_eps_cache else {}
                    else:
                        d2_fleet = [
                            s for s in STATION_CATALOG.values() if s.icao.strip().upper() in ICON_D2_DOMAIN_STATIONS
                        ]
                        try:
                            eps_map = await self._dwd_icon_d2_eps.fetch_cycle_daily_ensemble(
                                _parse_iso_utc(dwd_cyc_iso),
                                d2_fleet,
                            )
                        except Exception as exc:
                            logger.debug("DirectNwpShadowFeed DWD ICON-D2-EPS decode failed: %s", exc)
                            eps_map = {}
                        if eps_map:
                            self._clear_failure(eps_fail_key)
                            self._icon_d2_eps_cache = (dwd_cyc_iso, eps_map)
                        else:
                            self._mark_failure(eps_fail_key, now_u)
                            eps_map = self._icon_d2_eps_cache[1] if self._icon_d2_eps_cache else {}
                    if icao in eps_map:
                        intl_payload["dwd_icon_d2_eps"] = eps_map[icao]

            if self.enable_c3_regional_shadow:
                from weather_quant.feeds.c3_regional import (
                    ICON_CH1_EPS_STATIONS,
                    INTRADAY_LEAD_STATIONS,
                    METNO_TARGET_STATIONS,
                )

                # C3.2: MeteoSwiss STAC ICON-CH1-EPS (fleet-shared across 6 EU stations, 30m TTL)
                if icao in ICON_CH1_EPS_STATIONS and self.enable_grib2_decode:
                    ch1_cached = self._meteoswiss_ch1_cache
                    if ch1_cached is not None and (now_u - ch1_cached[0]) < self._station_ttl:
                        ch1_map = ch1_cached[2]
                    elif self._in_failure_cooldown("meteoswiss_ch1", now_u):
                        ch1_map = ch1_cached[2] if ch1_cached is not None else {}
                    else:
                        try:
                            ch1_res = await asyncio.wait_for(
                                self._meteoswiss_ch1.fetch_latest_cycle_hourly(),
                                timeout=30.0,
                            )
                        except Exception as exc:
                            logger.debug("DirectNwpShadowFeed MeteoSwiss ICON-CH1 failed: %r", exc)
                            ch1_res = None
                        if ch1_res is not None:
                            self._clear_failure("meteoswiss_ch1")
                            self._meteoswiss_ch1_cache = (now_u, ch1_res[0], ch1_res[1])
                            ch1_map = ch1_res[1]
                        else:
                            self._mark_failure("meteoswiss_ch1", now_u)
                            ch1_map = ch1_cached[2] if ch1_cached is not None else {}
                    if icao in ch1_map:
                        intl_payload["meteoswiss_icon_ch1_hourly"] = ch1_map[icao]

                # C3.3: MET Norway Locationforecast 2.0 (EFHK, 30m TTL)
                if icao in METNO_TARGET_STATIONS:
                    mn_cached = self._metno_cache.get(icao)
                    if mn_cached is not None and (now_u - mn_cached[0]) < self._station_ttl:
                        mn_data = mn_cached[1]
                    elif self._in_failure_cooldown(f"metno:{icao}", now_u):
                        mn_data = mn_cached[1] if mn_cached is not None else {}
                    else:
                        try:
                            mn_data = await self._metno_client.fetch_hourly(station) or {}
                        except Exception as exc:
                            logger.debug("DirectNwpShadowFeed MET Norway failed for %s: %s", icao, exc)
                            mn_data = {}
                        if mn_data:
                            self._clear_failure(f"metno:{icao}")
                            self._metno_cache[icao] = (now_u, mn_data)
                        else:
                            self._mark_failure(f"metno:{icao}", now_u)
                            mn_data = mn_cached[1] if mn_cached is not None else {}
                    if mn_data:
                        intl_payload["metno_locationforecast_hourly"] = mn_data

                # C3.4: 0.1C intraday leads (JMA AMeDAS 44166 for RJTT, NEA S24 for WSSS, 5m TTL)
                if icao in INTRADAY_LEAD_STATIONS:
                    lead_cached = self._intraday_lead_cache.get(icao)
                    if lead_cached is not None and (now_u - lead_cached[0]) < timedelta(minutes=5):
                        lead_data = lead_cached[1]
                    elif self._in_failure_cooldown(f"lead01:{icao}", now_u):
                        lead_data = lead_cached[1] if lead_cached is not None else {}
                    else:
                        try:
                            lead_data = await self._intraday_lead.fetch_lead(station) or {}
                        except Exception as exc:
                            logger.debug("DirectNwpShadowFeed 0.1C lead failed for %s: %s", icao, exc)
                            lead_data = {}
                        if lead_data:
                            self._clear_failure(f"lead01:{icao}")
                            self._intraday_lead_cache[icao] = (now_u, lead_data)
                        else:
                            self._mark_failure(f"lead01:{icao}", now_u)
                            lead_data = lead_cached[1] if lead_cached is not None else {}
                    if lead_data:
                        intl_payload["intraday_lead_0p1c"] = lead_data
            return intl_payload

        payload: dict[str, Any] = {}
        cached_st = self._station_cache.get(icao)
        st_due = cached_st is None or should_refresh_station_ensemble(
            station=station,
            last_fetched_utc=cached_st[0],
            now_utc=now_u,
            active_events=active_events,
            us_min_floor_minutes=15.0,
            us_fallback_ttl_minutes=float(self._station_ttl.total_seconds() / 60.0),
        )
        if not st_due and cached_st is not None:
            nws_data = cached_st[1]
            cached_mm = self._wfo_minmax_cache.get(icao)
            wfo_mm = cached_mm[1] if cached_mm is not None else {}
        elif self._in_failure_cooldown(f"nws_hourly:{icao}", now_u):
            nws_data = cached_st[1] if cached_st is not None else {}
            cached_mm = self._wfo_minmax_cache.get(icao)
            wfo_mm = cached_mm[1] if cached_mm is not None else {}
        else:
            try:
                nws_data = await self._nws_hourly.fetch_hourly(station) or {}
            except Exception as exc:
                logger.debug("DirectNwpShadowFeed NWS hourly failed for %s: %s", icao, exc)
                nws_data = {}
            if nws_data:
                self._station_cache[icao] = (now_u, nws_data)
            try:
                wfo_mm = await self._nws_hourly.fetch_wfo_minmax(station) or {}
            except Exception as exc:
                logger.debug("DirectNwpShadowFeed NWS WFO minmax failed for %s: %s", icao, exc)
                wfo_mm = {}
            if wfo_mm:
                self._wfo_minmax_cache[icao] = (now_u, wfo_mm)
            if not nws_data:
                self._mark_failure(f"nws_hourly:{icao}", now_u)
            else:
                self._clear_failure(f"nws_hourly:{icao}")
            if not nws_data and cached_st is not None:
                nws_data = cached_st[1]
            if not wfo_mm:
                cached_mm = self._wfo_minmax_cache.get(icao)
                wfo_mm = cached_mm[1] if cached_mm is not None else {}
        if nws_data:
            payload["nws_gridpoints_hourly"] = nws_data
        if wfo_mm:
            payload["nws_wfo_minmax"] = wfo_mm

        # Fleet-shared NOAA S3 cycle probes (1 probe serves all US stations)
        if self._s3_cache is not None and (now_u - self._s3_cache[0]) < self._s3_ttl:
            s3_data = self._s3_cache[1]
        elif self._in_failure_cooldown("s3_probes", now_u):
            s3_data = self._s3_cache[1] if self._s3_cache is not None else {}
        else:
            s3_data = {}
            for model_name in ("hrrr", "hrrr_subh", "nbm"):
                try:
                    res = await self._s3_probe.probe_latest_cycle(model_name)  # type: ignore[arg-type]
                except Exception as exc:
                    logger.debug("DirectNwpShadowFeed S3 probe %s failed: %s", model_name, exc)
                    res = None
                if res is not None:
                    s3_data[f"{model_name}_s3_cycle"] = res
            if self.enable_c2_extremes_shadow:
                try:
                    rrfs_res = await self._rrfs_v1.probe_latest_cycle()
                    if rrfs_res is not None:
                        s3_data["rrfs_s3_cycle"] = rrfs_res
                except Exception as exc:
                    logger.debug("DirectNwpShadowFeed RRFS v1 S3 probe failed: %s", exc)
            if s3_data:
                self._clear_failure("s3_probes")
                self._s3_cache = (now_u, s3_data)
            else:
                self._mark_failure("s3_probes", now_u)
                s3_data = self._s3_cache[1] if self._s3_cache is not None else {}
        if s3_data:
            payload.update(s3_data)
            if self.enable_grib2_decode:
                us_fleet = [s for s in STATION_CATALOG.values() if s.country.strip().upper() == "US"]
                for m_name, fh_range, payload_key in (
                    ("hrrr", range(1, 31), "hrrr_direct_hourly"),
                    ("hrrr_subh", range(1, 7), "hrrr_subh_direct_15m"),
                    ("nbm", range(1, 25), "nbm_direct_hourly"),
                ):
                    cyc_info = s3_data.get(f"{m_name}_s3_cycle")
                    cyc_iso = cyc_info.get("cycle_init_utc") if isinstance(cyc_info, dict) else None
                    if not isinstance(cyc_iso, str):
                        continue
                    grib_fail_key = f"s3_grib:{m_name}:{cyc_iso}"
                    cached_g = self._grib_hourly_cache.get(m_name)
                    if cached_g is not None and cached_g[0] == cyc_iso:
                        station_map = cached_g[1]
                    elif self._in_failure_cooldown(grib_fail_key, now_u):
                        station_map = cached_g[1] if cached_g is not None else {}
                    else:
                        try:
                            station_map = await self._s3_grib.fetch_cycle_hourly_temps(
                                m_name,  # type: ignore[arg-type]
                                _parse_iso_utc(cyc_iso),
                                list(fh_range),
                                us_fleet,
                            )
                        except Exception as exc:
                            logger.debug("DirectNwpShadowFeed GRIB2 decode %s failed: %s", m_name, exc)
                            station_map = {}
                        if station_map:
                            self._clear_failure(grib_fail_key)
                            self._grib_hourly_cache[m_name] = (cyc_iso, station_map)
                        else:
                            self._mark_failure(grib_fail_key, now_u)
                            station_map = cached_g[1] if cached_g is not None else {}
                    st_series = station_map.get(icao)
                    if st_series:
                        payload[payload_key] = st_series
                if self.enable_c2_extremes_shadow:
                    # C2.1: NOAA RRFS v1 3km CONUS true TMAX:2m / TMIN:2m
                    rrfs_cyc = s3_data.get("rrfs_s3_cycle")
                    rrfs_cyc_iso = rrfs_cyc.get("cycle_init_utc") if isinstance(rrfs_cyc, dict) else None
                    if isinstance(rrfs_cyc_iso, str):
                        rrfs_fail_key = f"s3_rrfs_ext:{rrfs_cyc_iso}"
                        if self._rrfs_ext_cache is not None and self._rrfs_ext_cache[0] == rrfs_cyc_iso:
                            rrfs_map = self._rrfs_ext_cache[1]
                        elif self._in_failure_cooldown(rrfs_fail_key, now_u):
                            rrfs_map = self._rrfs_ext_cache[1] if self._rrfs_ext_cache else {}
                        else:
                            rrfs_dt = _parse_iso_utc(rrfs_cyc_iso)
                            fh_end = 31 if rrfs_dt.hour in (0, 6, 12, 18) else 19
                            try:
                                rrfs_map = await asyncio.wait_for(
                                    self._rrfs_v1.fetch_cycle_extremes(
                                        rrfs_dt,
                                        list(range(2, fh_end, 2)),
                                        us_fleet,
                                    ),
                                    timeout=45.0,
                                )
                            except Exception as exc:
                                logger.debug("DirectNwpShadowFeed RRFS v1 decode failed: %r", exc)
                                rrfs_map = {}
                            if rrfs_map:
                                self._clear_failure(rrfs_fail_key)
                                self._rrfs_ext_cache = (rrfs_cyc_iso, rrfs_map)
                            else:
                                self._mark_failure(rrfs_fail_key, now_u)
                                rrfs_map = self._rrfs_ext_cache[1] if self._rrfs_ext_cache else {}
                        if icao in rrfs_map:
                            payload.update(rrfs_map[icao])

                    # C2.2: NOAA NBM v5.1 calibrated 12h MaxT / MinT (reuses nbm_s3_cycle)
                    nbm_cyc = s3_data.get("nbm_s3_cycle")
                    nbm_cyc_iso = nbm_cyc.get("cycle_init_utc") if isinstance(nbm_cyc, dict) else None
                    if isinstance(nbm_cyc_iso, str):
                        nbm_mm_fail_key = f"s3_nbm_mm:{nbm_cyc_iso}"
                        if self._nbm_minmax_cache is not None and self._nbm_minmax_cache[0] == nbm_cyc_iso:
                            nbm_mm_map = self._nbm_minmax_cache[1]
                        elif self._in_failure_cooldown(nbm_mm_fail_key, now_u):
                            nbm_mm_map = self._nbm_minmax_cache[1] if self._nbm_minmax_cache else {}
                        else:
                            try:
                                nbm_mm_map = await asyncio.wait_for(
                                    self._nbm_v51_minmax.fetch_cycle_minmax(
                                        _parse_iso_utc(nbm_cyc_iso),
                                        us_fleet,
                                    ),
                                    timeout=30.0,
                                )
                            except Exception as exc:
                                logger.debug("DirectNwpShadowFeed NBM v5.1 minmax decode failed: %r", exc)
                                nbm_mm_map = {}
                            if nbm_mm_map:
                                self._clear_failure(nbm_mm_fail_key)
                                self._nbm_minmax_cache = (nbm_cyc_iso, nbm_mm_map)
                            else:
                                self._mark_failure(nbm_mm_fail_key, now_u)
                                nbm_mm_map = self._nbm_minmax_cache[1] if self._nbm_minmax_cache else {}
                        if icao in nbm_mm_map:
                            payload["nbm_v51_minmax"] = nbm_mm_map[icao]

                    # C2.3: ECMWF IFS mx2t3 / mn2t3 also attached for US stations if fleet cache is warm
                    if self._ecmwf_ifs_ext_cache is not None and icao in self._ecmwf_ifs_ext_cache[1]:
                        payload.update(self._ecmwf_ifs_ext_cache[1][icao])
        return payload
