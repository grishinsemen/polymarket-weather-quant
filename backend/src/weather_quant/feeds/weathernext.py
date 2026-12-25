"""Isolated Google Earth Engine shadow client for Google WeatherNext 3 (5 km & 11 km).

Uses documented Google Earth Engine public WeatherNext collections:
- ``projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg`` (5 km station-head)
- ``projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p1deg`` (11 km surface)

Design & safety invariants:
- Shadow-only and strictly opt-in (never alters live model probabilities).
- Zero raw files written to disk; batches all requested ICAO runway coordinates in a single
  Earth Engine ``sampleRegions()`` request.
- Lazy dynamic import of ``ee`` (``earthengine-api`` remains optional) and runs blocking GEE RPCs
  in a background thread via ``asyncio.to_thread``.
- Cycle-aware in-memory cache plus negative-TTL failure cooldown (matching ``direct_nwp.py``).
- Note on licensing: historic WeatherNext data is CC BY 4.0; real-time data is governed by the
  GDM Real-Time Weather Forecasting Experimental Data Terms of Use.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import math
import os
import re
import threading
from datetime import date, datetime, timedelta, timezone
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from weather_quant.discovery.stations import STATION_CATALOG
from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import Station

logger = logging.getLogger(__name__)

WN3_GEE_COLLECTION_0P05DEG = "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg"
WN3_GEE_COLLECTION_0P1DEG = "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p1deg"
WN3_DEFAULT_COLLECTIONS: tuple[str, ...] = (
    WN3_GEE_COLLECTION_0P05DEG,
)

# Recognize temperature_2m / station_head_temperature_2m / 2m_temperature scalar, mean, std, and quantile bands
_TEMP_BAND_RE = re.compile(
    r"^(?:station_head_)?(?:temperature_2m|2m_temperature|t2m)(?:_(mean|std|min|max|p\d{1,2}|q\d{1,2}|member\d+))?$",
    re.IGNORECASE,
)


def _kelvin_to_celsius_if_needed(value: float) -> float:
    """Convert Kelvin (>170) to Celsius; leave Celsius values untouched."""
    return round(value - 273.15, 4) if value > 170.0 else round(value, 4)


def _ms_to_utc(ms: Any) -> datetime | None:
    if ms is None:
        return None
    try:
        val = float(ms)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    # Earth Engine timestamps are milliseconds since epoch; guard seconds-scale inputs too
    if abs(val) > 1e11:
        val /= 1000.0
    return datetime.fromtimestamp(val, tz=timezone.utc)


def _parse_iso_or_ms_utc(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return _ms_to_utc(raw)
    text = str(raw).strip()
    if not text:
        return None
    if text.isdigit():
        return _ms_to_utc(int(text))
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _extract_temp_stat_key(band_name: str) -> str | None:
    """Map an Earth Engine band name to a normalized stat key ('mean', 'p10', ..., 'value')."""
    match = _TEMP_BAND_RE.match(band_name.strip())
    if not match:
        return None
    suffix = match.group(1)
    if not suffix:
        return "value"
    low = suffix.lower()
    if low.startswith("q") and low[1:].isdigit():
        return f"p{low[1:]}"
    return low


def _select_temperature_bands(band_names: Sequence[str]) -> dict[str, str]:
    """Return mapping of ``{normalized_stat_key: original_band_name}`` for 2m temperature bands."""
    selected: dict[str, str] = {}
    for name in band_names:
        key = _extract_temp_stat_key(str(name))
        if key is not None and key not in selected:
            selected[key] = str(name)
    return selected


def _resolve_init_time_utc(props: dict[str, Any]) -> datetime | None:
    for key in ("start_time", "init_time", "forecast_init_time", "creation_time", "system:time_start"):
        dt = _parse_iso_or_ms_utc(props.get(key))
        if dt is not None:
            return dt
    return None


def _resolve_valid_time_utc(props: dict[str, Any], init_utc: datetime | None) -> datetime | None:
    for key in ("forecast_time", "valid_time", "end_time", "system:time_end"):
        dt = _parse_iso_or_ms_utc(props.get(key))
        if dt is not None:
            return dt
    for key in ("forecast_hour", "forecast_hours", "lead_time_hours", "step_hours"):
        raw = props.get(key)
        if raw is not None and init_utc is not None:
            try:
                return init_utc + timedelta(hours=float(raw))
            except (TypeError, ValueError):
                pass
    return _parse_iso_or_ms_utc(props.get("system:time_start"))


def _is_0p05deg_collection(raw_cid: Any) -> bool:
    if not isinstance(raw_cid, str):
        return False
    cid = raw_cid.strip()
    return (
        cid == WN3_GEE_COLLECTION_0P05DEG
        or cid.endswith("/weathernext_3_0_0_0p05deg")
        or cid == "weathernext_3_0_0_0p05deg"
    )


def extract_valid_wn3_daily_extremes(
    payload: Mapping[str, Any] | None,
    station_timezone: str,
) -> dict[str, dict[str, Any]]:
    """Extract valid (>= 18 local hours + diurnal peak/trough core) daily extremes from a 0p05deg WN3 payload."""
    if not isinstance(payload, Mapping):
        return {}
    cid = payload.get("collection_id")
    if not _is_0p05deg_collection(cid):
        return {}
    hourly = payload.get("hourly_temp_c")
    if not isinstance(hourly, Mapping) or not hourly:
        return {}
    try:
        tz: ZoneInfo | timezone = ZoneInfo(station_timezone)
    except Exception:
        tz = timezone.utc

    by_day_means: dict[str, list[float]] = {}
    by_day_mean_hours: dict[str, set[int]] = {}
    by_day_p50: dict[str, list[float]] = {}
    by_day_p50_hours: dict[str, set[int]] = {}
    by_day_p10: dict[str, list[float]] = {}
    by_day_p10_hours: dict[str, set[int]] = {}
    by_day_p90: dict[str, list[float]] = {}
    by_day_p90_hours: dict[str, set[int]] = {}
    for iso_ts, stats_map in hourly.items():
        if not isinstance(stats_map, Mapping):
            continue
        dt = _parse_iso_or_ms_utc(iso_ts)
        if dt is None:
            continue
        local_dt = dt.astimezone(tz)
        d_iso = local_dt.date().isoformat()
        m_v = stats_map.get("mean", stats_map.get("value"))
        if m_v is not None:
            try:
                fm = float(m_v)
                if math.isfinite(fm):
                    by_day_means.setdefault(d_iso, []).append(fm)
                    by_day_mean_hours.setdefault(d_iso, set()).add(local_dt.hour)
            except (TypeError, ValueError):
                pass
        p50_v = stats_map.get("p50")
        if p50_v is not None:
            try:
                fp = float(p50_v)
                if math.isfinite(fp):
                    by_day_p50.setdefault(d_iso, []).append(fp)
                    by_day_p50_hours.setdefault(d_iso, set()).add(local_dt.hour)
            except (TypeError, ValueError):
                pass
        p10_v = stats_map.get("p10")
        if p10_v is not None:
            try:
                fp10 = float(p10_v)
                if math.isfinite(fp10):
                    by_day_p10.setdefault(d_iso, []).append(fp10)
                    by_day_p10_hours.setdefault(d_iso, set()).add(local_dt.hour)
            except (TypeError, ValueError):
                pass
        p90_v = stats_map.get("p90")
        if p90_v is not None:
            try:
                fp90 = float(p90_v)
                if math.isfinite(fp90):
                    by_day_p90.setdefault(d_iso, []).append(fp90)
                    by_day_p90_hours.setdefault(d_iso, set()).add(local_dt.hour)
            except (TypeError, ValueError):
                pass

    out: dict[str, dict[str, Any]] = {}
    for d_iso in sorted(set(by_day_means) | set(by_day_p50)):
        if by_day_means.get(d_iso):
            primary = by_day_means[d_iso]
            covered = by_day_mean_hours[d_iso]
        else:
            primary = by_day_p50[d_iso]
            covered = by_day_p50_hours[d_iso]
        if len(covered) < 18:
            continue
        has_peak = {13, 14, 15, 16}.issubset(covered)
        has_trough = {4, 5, 6, 7}.issubset(covered)
        if not (has_peak or has_trough):
            continue
        p10_vals = by_day_p10.get(d_iso) or []
        p10_hrs = by_day_p10_hours.get(d_iso) or set()
        p90_vals = by_day_p90.get(d_iso) or []
        p90_hrs = by_day_p90_hours.get(d_iso) or set()
        entry: dict[str, Any] = {
            "collection_id": str(cid),
            "init_time_utc": payload.get("init_time_utc"),
            "ingestion_time_utc": payload.get("ingestion_time_utc"),
        }
        if has_peak:
            entry["tmax_mean_c"] = round(max(primary), 4)
            if p10_vals and len(p10_hrs) >= 18 and {13, 14, 15, 16}.issubset(p10_hrs):
                entry["tmax_p10_c"] = round(max(p10_vals), 4)
            if p90_vals and len(p90_hrs) >= 18 and {13, 14, 15, 16}.issubset(p90_hrs):
                entry["tmax_p90_c"] = round(max(p90_vals), 4)
        if has_trough:
            entry["tmin_mean_c"] = round(min(primary), 4)
            if p10_vals and len(p10_hrs) >= 18 and {4, 5, 6, 7}.issubset(p10_hrs):
                entry["tmin_p10_c"] = round(min(p10_vals), 4)
            if p90_vals and len(p90_hrs) >= 18 and {4, 5, 6, 7}.issubset(p90_hrs):
                entry["tmin_p90_c"] = round(min(p90_vals), 4)
        out[d_iso] = entry
    return out


def _prune_daily_extremes_window(
    daily_map: Mapping[str, Mapping[str, Any]],
    *,
    station_timezone: str,
    now_utc: datetime,
) -> dict[str, dict[str, Any]]:
    """Keep strictly the sliding local-date window [D-1 .. D+2] to bound RAM and Parquet JSON."""
    try:
        tz: ZoneInfo | timezone = ZoneInfo(station_timezone)
    except Exception:
        tz = timezone.utc
    today_local = ensure_utc(now_utc).astimezone(tz).date()
    min_d = (today_local - timedelta(days=1)).isoformat()
    max_d = (today_local + timedelta(days=2)).isoformat()
    return {
        str(d_iso): dict(entry)
        for d_iso, entry in sorted(daily_map.items())
        if isinstance(d_iso, str) and min_d <= d_iso <= max_d and isinstance(entry, Mapping)
    }


def _merge_daily_entry(
    existing: Mapping[str, Any] | None,
    candidate: Mapping[str, Any],
    *,
    prefer_candidate: bool = True,
) -> dict[str, Any]:
    """Merge a valid 0p05deg daily_extremes_c entry, preserving polarities absent in candidate."""
    if not existing:
        return dict(candidate)
    if not prefer_candidate:
        # Fill-only mode (e.g., cold-start lookback for missing day D): never overwrite existing fields
        merged = dict(existing)
        same_cycle = (
            existing.get("init_time_utc") is None
            or candidate.get("init_time_utc") is None
            or existing.get("init_time_utc") == candidate.get("init_time_utc")
        )
        if merged.get("tmax_mean_c") is None and candidate.get("tmax_mean_c") is not None:
            merged["tmax_mean_c"] = candidate["tmax_mean_c"]
            for qk in ("tmax_p10_c", "tmax_p90_c"):
                if candidate.get(qk) is not None:
                    merged[qk] = candidate[qk]
        elif same_cycle:
            for qk in ("tmax_p10_c", "tmax_p90_c"):
                if merged.get(qk) is None and candidate.get(qk) is not None:
                    merged[qk] = candidate[qk]
        if merged.get("tmin_mean_c") is None and candidate.get("tmin_mean_c") is not None:
            merged["tmin_mean_c"] = candidate["tmin_mean_c"]
            for qk in ("tmin_p10_c", "tmin_p90_c"):
                if candidate.get(qk) is not None:
                    merged[qk] = candidate[qk]
        elif same_cycle:
            for qk in ("tmin_p10_c", "tmin_p90_c"):
                if merged.get(qk) is None and candidate.get(qk) is not None:
                    merged[qk] = candidate[qk]
        return merged

    merged = dict(existing)
    cycle_changed = (
        existing.get("init_time_utc") is not None
        and candidate.get("init_time_utc") is not None
        and existing.get("init_time_utc") != candidate.get("init_time_utc")
    )
    for k in ("collection_id", "init_time_utc", "ingestion_time_utc"):
        if candidate.get(k) is not None:
            merged[k] = candidate[k]
    if candidate.get("tmax_mean_c") is not None:
        merged["tmax_mean_c"] = candidate["tmax_mean_c"]
        for qk in ("tmax_p10_c", "tmax_p90_c"):
            if candidate.get(qk) is not None:
                merged[qk] = candidate[qk]
            elif cycle_changed:
                merged.pop(qk, None)
    else:
        for qk in ("tmax_p10_c", "tmax_p90_c"):
            if candidate.get(qk) is not None:
                merged[qk] = candidate[qk]
    if candidate.get("tmin_mean_c") is not None:
        merged["tmin_mean_c"] = candidate["tmin_mean_c"]
        for qk in ("tmin_p10_c", "tmin_p90_c"):
            if candidate.get(qk) is not None:
                merged[qk] = candidate[qk]
            elif cycle_changed:
                merged.pop(qk, None)
    else:
        for qk in ("tmin_p10_c", "tmin_p90_c"):
            if candidate.get(qk) is not None:
                merged[qk] = candidate[qk]
    return merged


def merge_wn3_shadow_payload(
    prev_payload: Mapping[str, Any] | None,
    new_payload: Mapping[str, Any] | None,
    station_timezone: str,
    now_utc: datetime,
) -> dict[str, Any]:
    """Merge a fresh WN3 GEE cycle onto the previous payload without losing premarket >=18h day-D extremes."""
    if not isinstance(new_payload, Mapping) or not new_payload:
        return dict(prev_payload) if isinstance(prev_payload, Mapping) else {}

    daily: dict[str, dict[str, Any]] = {}
    if isinstance(prev_payload, Mapping):
        prev_cid = prev_payload.get("collection_id")
        prev_daily = prev_payload.get("daily_extremes_c")
        if isinstance(prev_daily, Mapping):
            for d_iso, entry in prev_daily.items():
                if not isinstance(entry, Mapping):
                    continue
                eff_cid = entry.get("collection_id") or prev_cid
                if not _is_0p05deg_collection(eff_cid):
                    continue
                e_copy = dict(entry)
                e_copy.setdefault("collection_id", str(eff_cid))
                if e_copy.get("init_time_utc") is None and prev_payload.get("init_time_utc") is not None:
                    e_copy["init_time_utc"] = prev_payload.get("init_time_utc")
                if e_copy.get("ingestion_time_utc") is None and prev_payload.get("ingestion_time_utc") is not None:
                    e_copy["ingestion_time_utc"] = prev_payload.get("ingestion_time_utc")
                daily[str(d_iso)] = e_copy
        for d_iso, entry in extract_valid_wn3_daily_extremes(prev_payload, station_timezone).items():
            daily[d_iso] = _merge_daily_entry(daily.get(d_iso), entry, prefer_candidate=True)

    new_cid = new_payload.get("collection_id")
    new_daily = new_payload.get("daily_extremes_c")
    if isinstance(new_daily, Mapping):
        for d_iso, entry in new_daily.items():
            if not isinstance(entry, Mapping):
                continue
            eff_cid = entry.get("collection_id") or new_cid
            if not _is_0p05deg_collection(eff_cid):
                continue
            e_copy = dict(entry)
            e_copy.setdefault("collection_id", str(eff_cid))
            daily[str(d_iso)] = _merge_daily_entry(daily.get(str(d_iso)), e_copy, prefer_candidate=True)

    for d_iso, entry in extract_valid_wn3_daily_extremes(new_payload, station_timezone).items():
        daily[d_iso] = _merge_daily_entry(daily.get(d_iso), entry, prefer_candidate=True)

    pruned = _prune_daily_extremes_window(daily, station_timezone=station_timezone, now_utc=now_utc)
    out = dict(new_payload)
    if pruned:
        out["daily_extremes_c"] = pruned
    else:
        out.pop("daily_extremes_c", None)
    return out


class WeatherNextGeeShadowFeed:
    """Isolated, cycle-cached Google Earth Engine client for WeatherNext 3 shadow collection."""

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        project_id: str | None = None,
        collection_id: str = WN3_GEE_COLLECTION_0P05DEG,
        fallback_collection_id: str | None = None,
        enabled: bool | None = None,
        cache_ttl_minutes: int = 60,
        failure_cooldown_minutes: int = 20,
        rpc_timeout_seconds: float = 25.0,
        max_lead_hours: int = 72,
        scale_meters: int = 5500,
        ee_module: Any | None = None,
    ) -> None:
        self.clock = clock or SystemClock()
        self.project_id = (
            project_id
            or os.getenv("WEATHER_QUANT_GEE_PROJECT")
            or os.getenv("GOOGLE_CLOUD_PROJECT")
            or os.getenv("GEE_PROJECT_ID")
            or None
        )
        self.collection_id = collection_id
        self.fallback_collection_id = fallback_collection_id
        if enabled is None:
            raw_flag = os.getenv("WEATHER_QUANT_WN3_GEE_ENABLED", "0").strip().lower()
            self.enabled = raw_flag in {"1", "true", "yes", "on"}
        else:
            self.enabled = bool(enabled)
        self.cache_ttl = timedelta(minutes=max(5, int(cache_ttl_minutes)))
        self.failure_cooldown = timedelta(minutes=max(1, int(failure_cooldown_minutes)))
        self.rpc_timeout_seconds = max(1.0, float(rpc_timeout_seconds))
        self.max_lead_hours = max(6, int(max_lead_hours))
        self.scale_meters = max(1000, int(scale_meters))

        self._ee_override = ee_module
        self._ee: Any | None = None
        self._ee_initialized = False
        self._init_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._batch_cache: dict[str, tuple[datetime, dict[str, dict[str, Any]]]] = {}
        self._daily_extremes_by_icao: dict[str, dict[str, dict[str, Any]]] = {}
        self._warmed_from_archive: bool = False
        self._enriched_icaos: frozenset[str] = frozenset()
        self._failure_until: dict[str, datetime] = {}

    @property
    def warmed_from_archive(self) -> bool:
        return self._warmed_from_archive

    def seed_daily_extremes_from_snapshots(
        self,
        snapshots: Sequence[Any],
        *,
        now_utc: datetime | None = None,
    ) -> int:
        """Seed premarket >=18h daily_extremes_c[D-1..D+2] from archived EnsembleSnapshots on cold start."""
        ref_utc = ensure_utc(now_utc or self.clock.now())
        ordered = sorted(
            snapshots,
            key=lambda s: ensure_utc(getattr(s, "ingested_at_utc", ref_utc)),
        )
        seeded_stations: set[str] = set()
        with self._cache_lock:
            for snap in ordered:
                icao = str(getattr(snap, "station_icao", "") or "").strip().upper()
                if not icao:
                    continue
                st = STATION_CATALOG.get(icao)
                if st is None:
                    continue
                meta = getattr(snap, "metadata", None)
                if not isinstance(meta, Mapping):
                    continue
                wn3 = meta.get("weathernext3_gee")
                if not isinstance(wn3, Mapping) or not wn3:
                    continue
                prev_stub = (
                    {"collection_id": self.collection_id, "daily_extremes_c": self._daily_extremes_by_icao[icao]}
                    if icao in self._daily_extremes_by_icao
                    else None
                )
                merged = merge_wn3_shadow_payload(prev_stub, wn3, st.timezone, ref_utc)
                daily = merged.get("daily_extremes_c")
                if isinstance(daily, dict) and daily:
                    self._daily_extremes_by_icao[icao] = daily
                    seeded_stations.add(icao)
            self._warmed_from_archive = True
        return len(seeded_stations)

    @property
    def enriched_icaos(self) -> frozenset[str]:
        """Set of station ICAOs currently populated in the live in-memory batch cache."""
        with self._cache_lock:
            return self._enriched_icaos

    def _in_cooldown(self, key: str, now_utc: datetime) -> bool:
        until = self._failure_until.get(key)
        return until is not None and now_utc < until

    def _mark_failure(self, key: str, now_utc: datetime) -> None:
        self._failure_until[key] = now_utc + self.failure_cooldown
        expired = [k for k, ts in self._failure_until.items() if ts <= now_utc]
        for k in expired:
            self._failure_until.pop(k, None)

    def _ensure_ee(self) -> Any:
        if self._ee_initialized and self._ee is not None:
            return self._ee
        with self._init_lock:
            if self._ee_initialized and self._ee is not None:
                return self._ee
            ee_mod = (
                self._ee_override
                if self._ee_override is not None
                else importlib.import_module("ee")
            )
            if self.project_id:
                ee_mod.Initialize(project=self.project_id)
            else:
                ee_mod.Initialize()
            self._ee = ee_mod
            self._ee_initialized = True
            return ee_mod

    def probe_collection_sync(
        self,
        collection_id: str | None = None,
        *,
        sample_station: Station | None = None,
    ) -> dict[str, Any]:
        """Inspect collection accessibility, latest image metadata, band names, and an optional sample."""
        cid = collection_id or self.collection_id
        ee = self._ensure_ee()
        now_utc = ensure_utc(self.clock.now())
        start_iso = (now_utc - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = (now_utc + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        col = ee.ImageCollection(cid)
        recent = col.filterDate(start_iso, end_iso)
        latest = recent.sort("system:time_start", False).first()
        info = latest.getInfo()
        if not isinstance(info, dict):
            # Fallback if collection uses forecast_time or has older images only
            latest = col.limit(1).first()
            info = latest.getInfo()
        if not isinstance(info, dict):
            return {"collection_id": cid, "accessible": False, "error": "empty_collection"}
        props = dict(info.get("properties") or {})
        bands = [str(b.get("id")) for b in (info.get("bands") or []) if isinstance(b, dict) and b.get("id")]
        temp_bands = _select_temperature_bands(bands)
        init_utc = _resolve_init_time_utc(props)
        valid_utc = _resolve_valid_time_utc(props, init_utc)

        sample_out: dict[str, float] | None = None
        if sample_station is not None and temp_bands:
            pt = ee.Geometry.Point([sample_station.lon, sample_station.lat])
            selected = ee.Image(latest).select(list(temp_bands.values()))
            sampled_fc = selected.sampleRegions(
                collection=ee.FeatureCollection([ee.Feature(pt)]),
                projection=selected.projection(),
                geometries=False,
            ).getInfo()
            feat_list = sampled_fc.get("features", []) if isinstance(sampled_fc, dict) else []
            sampled = feat_list[0].get("properties") if feat_list and isinstance(feat_list[0], dict) else None
            if isinstance(sampled, dict):
                sample_out = {
                    stat_k: _kelvin_to_celsius_if_needed(float(sampled[band_n]))
                    for stat_k, band_n in temp_bands.items()
                    if sampled.get(band_n) is not None
                }
        return {
            "collection_id": cid,
            "accessible": True,
            "image_id": info.get("id"),
            "init_time_utc": init_utc.isoformat() if init_utc else None,
            "valid_time_utc": valid_utc.isoformat() if valid_utc else None,
            "property_keys": sorted(props.keys()),
            "band_count": len(bands),
            "temperature_bands": temp_bands,
            "sample_station": sample_station.icao if sample_station else None,
            "sample_temp_c": sample_out,
        }

    def fetch_batch_sync(
        self,
        stations: Sequence[Station],
        *,
        collection_id: str | None = None,
        as_of_utc: datetime | None = None,
        max_lead_hours: int | None = None,
        strict_pub_latency: bool = False,
        default_pub_latency_hours: float = 6.0,
    ) -> dict[str, dict[str, Any]]:
        """Sample the latest WeatherNext 3 cycle (strictly ``<= as_of_utc``) for all given stations.

        When ``strict_pub_latency=True``, enforces ``ingestion_time_utc <= as_of_utc`` (or
        ``init_time_utc + default_pub_latency_hours <= as_of_utc`` when ``ingestion_time_utc``
        is unavailable) so no unpublished forecast cycle can leak into a causal benchmark.

        Returns ``{icao: {collection_id, init_time_utc, ingestion_time_utc, fetched_at_utc, hourly_temp_c}}``.
        """
        if not stations:
            return {}
        cid = collection_id or self.collection_id
        cutoff_utc = ensure_utc(as_of_utc or self.clock.now())
        lead_cap = max_lead_hours if max_lead_hours is not None else self.max_lead_hours
        ee = self._ensure_ee()

        # Restrict strictly to cycles initialized on or before cutoff_utc (causal integrity!)
        window_start_ms = int((cutoff_utc - timedelta(hours=36)).timestamp() * 1000)
        cutoff_ms = int(cutoff_utc.timestamp() * 1000)
        col = ee.ImageCollection(cid).filter(
            ee.Filter.gte("system:time_start", window_start_ms)
        ).filter(
            ee.Filter.lte("system:time_start", cutoff_ms)
        )
        if strict_pub_latency:
            # WeatherNext 3 EE assets store ingestion_time_utc as float Unix seconds.
            col = col.filter(ee.Filter.lte("ingestion_time_utc", float(cutoff_utc.timestamp())))

        # Find latest available cycle timestamp
        latest_img = col.sort("system:time_start", False).first()
        latest_info = latest_img.getInfo()
        if not isinstance(latest_info, dict):
            return {}
        latest_props = dict(latest_info.get("properties") or {})
        bands = [str(b.get("id")) for b in (latest_info.get("bands") or []) if isinstance(b, dict) and b.get("id")]
        temp_bands = _select_temperature_bands(bands)
        if not temp_bands:
            return {}

        init_utc = _resolve_init_time_utc(latest_props)
        if init_utc is None or init_utc > cutoff_utc:
            return {}
        ing_utc = _parse_iso_or_ms_utc(latest_props.get("ingestion_time_utc"))
        if strict_pub_latency:
            if ing_utc is not None:
                if ing_utc > cutoff_utc:
                    return {}
            elif init_utc + timedelta(hours=float(default_pub_latency_hours)) > cutoff_utc:
                return {}

        # Filter collection to that exact cycle (prefer start_time / creation_time / system:time_start match)
        cycle_col = col
        if "start_time" in latest_props:
            cycle_col = col.filter(ee.Filter.eq("start_time", latest_props["start_time"]))
        elif "creation_time" in latest_props:
            cycle_col = col.filter(ee.Filter.eq("creation_time", latest_props["creation_time"]))
        elif "system:time_start" in latest_props:
            cycle_col = col.filter(ee.Filter.eq("system:time_start", latest_props["system:time_start"]))
        # Restrict forecast steps server-side so GEE does not sample 15 days of images when only 48-72h are needed
        if "forecast_hour" in latest_props:
            cycle_col = cycle_col.filter(ee.Filter.lte("forecast_hour", int(lead_cap)))
        elif "forecast_hours" in latest_props:
            cycle_col = cycle_col.filter(ee.Filter.lte("forecast_hours", int(lead_cap)))

        # Build FeatureCollection of all ICAO runway coordinates once
        features = [
            ee.Feature(
                ee.Geometry.Point([st.lon, st.lat]),
                {"icao": st.icao.upper()},
            )
            for st in stations
        ]
        fc = ee.FeatureCollection(features)
        band_list = list(temp_bands.values())

        def _sample_image(img: Any) -> Any:
            img_props = img.toDictionary(["start_time", "end_time", "forecast_hour", "forecast_time", "valid_time", "forecast_hours", "system:time_start", "system:time_end"])
            selected = img.select(band_list)
            sampled_fc = selected.sampleRegions(
                collection=fc,
                properties=["icao"],
                projection=selected.projection(),
                geometries=False,
            )
            return sampled_fc.map(lambda f: f.set(img_props))

        sampled_all = cycle_col.map(_sample_image).flatten().getInfo()
        feat_rows = sampled_all.get("features", []) if isinstance(sampled_all, dict) else []

        now_utc = ensure_utc(self.clock.now())
        max_valid_utc = init_utc + timedelta(hours=lead_cap)
        per_station_hourly: dict[str, dict[str, dict[str, float]]] = {st.icao.upper(): {} for st in stations}

        for feat in feat_rows:
            props = feat.get("properties") if isinstance(feat, dict) else None
            if not isinstance(props, dict):
                continue
            icao = str(props.get("icao") or "").upper()
            if icao not in per_station_hourly:
                continue
            valid_utc = _resolve_valid_time_utc(props, init_utc)
            if valid_utc is None or valid_utc < init_utc or valid_utc > max_valid_utc:
                continue
            hour_vals: dict[str, float] = {}
            for stat_k, band_n in temp_bands.items():
                raw_v = props.get(band_n)
                if raw_v is None:
                    continue
                try:
                    num = float(raw_v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(num):
                    hour_vals[stat_k] = _kelvin_to_celsius_if_needed(num)
            if hour_vals:
                per_station_hourly[icao][valid_utc.isoformat()] = hour_vals

        out: dict[str, dict[str, Any]] = {}
        for icao, hourly_map in per_station_hourly.items():
            if not hourly_map:
                continue
            out[icao] = {
                "source": "google_weathernext3_gee",
                "collection_id": cid,
                "init_time_utc": init_utc.isoformat(),
                "ingestion_time_utc": ing_utc.isoformat() if ing_utc else None,
                "fetched_at_utc": now_utc.isoformat(),
                "hourly_temp_c": dict(sorted(hourly_map.items())),
            }
        return out

    async def get_shadow_payload(
        self,
        station: Station,
        *,
        stations_batch: Sequence[Station] | None = None,
    ) -> dict[str, Any]:
        """Return cached WeatherNext 3 shadow payload for ``station`` (graceful no-op if disabled/failed)."""
        if not self.enabled:
            return {}
        now_utc = ensure_utc(self.clock.now())
        icao = station.icao.upper()
        cache_key = self.collection_id

        with self._cache_lock:
            cached = self._batch_cache.get(cache_key)
            if cached is not None and (now_utc - cached[0]) < self.cache_ttl:
                return dict(cached[1].get(icao) or {})
            if self._in_cooldown(cache_key, now_utc):
                return {}

        batch_list = list(stations_batch) if stations_batch else list(STATION_CATALOG.values())
        if not any(s.icao.upper() == icao for s in batch_list):
            batch_list.append(station)

        try:
            batch_res = await asyncio.wait_for(
                asyncio.to_thread(
                    self.fetch_batch_sync,
                    batch_list,
                    collection_id=self.collection_id,
                    as_of_utc=now_utc,
                ),
                timeout=self.rpc_timeout_seconds,
            )
            if not batch_res and self.fallback_collection_id:
                batch_res = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.fetch_batch_sync,
                        batch_list,
                        collection_id=self.fallback_collection_id,
                        as_of_utc=now_utc,
                    ),
                    timeout=self.rpc_timeout_seconds,
                )
        except Exception as exc:
            logger.warning("WeatherNext 3 GEE shadow fetch failed (%s); entering cooldown", exc)
            with self._cache_lock:
                self._mark_failure(cache_key, now_utc)
            return {}

        if batch_res:
            station_by_icao = {s.icao.upper(): s for s in batch_list}
            # 1. Merge fresh cycle with existing RAM/archive daily_extremes_c so intraday <18h cycles keep premarket day D
            with self._cache_lock:
                prev_batch = (self._batch_cache.get(cache_key) or (now_utc, {}))[1]
                prev_daily_snapshot = {k: dict(v) for k, v in self._daily_extremes_by_icao.items()}

            merged_batch: dict[str, dict[str, Any]] = {}
            missing_today_stations: list[Station] = []
            sample_init_utc: datetime | None = None
            for st_icao, payload in batch_res.items():
                st_obj = station_by_icao.get(st_icao)
                tz_name = st_obj.timezone if st_obj is not None else "UTC"
                prev_p = prev_batch.get(st_icao)
                if prev_p is None and st_icao in prev_daily_snapshot:
                    prev_p = {
                        "collection_id": self.collection_id,
                        "daily_extremes_c": prev_daily_snapshot[st_icao],
                    }
                merged_p = merge_wn3_shadow_payload(prev_p, payload, tz_name, now_utc)
                merged_batch[st_icao] = merged_p
                if sample_init_utc is None:
                    sample_init_utc = _parse_iso_or_ms_utc(payload.get("init_time_utc"))
                if st_obj is not None:
                    try:
                        st_tz: ZoneInfo | timezone = ZoneInfo(st_obj.timezone)
                    except Exception:
                        st_tz = timezone.utc
                    today_iso = now_utc.astimezone(st_tz).date().isoformat()
                    day_e = (merged_p.get("daily_extremes_c") or {}).get(today_iso)
                    if not (
                        isinstance(day_e, Mapping)
                        and day_e.get("tmax_mean_c") is not None
                        and day_e.get("tmin_mean_c") is not None
                    ):
                        missing_today_stations.append(st_obj)

            # 2. Cold-start protection: if any station lacks >=18h day-D coverage (e.g. restart after 06Z/12Z),
            # perform at most ONE single-shot lookback to the immediately preceding 6h GEE cycle.
            if missing_today_stations and sample_init_utc is not None:
                try:
                    prev_cycle_res = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.fetch_batch_sync,
                            missing_today_stations,
                            collection_id=self.collection_id,
                            as_of_utc=sample_init_utc - timedelta(hours=1),
                        ),
                        timeout=self.rpc_timeout_seconds,
                    )
                except Exception as exc:
                    logger.debug("WeatherNext 3 cold-start previous-cycle lookback skipped (%s)", exc)
                    prev_cycle_res = {}
                for st_obj in missing_today_stations:
                    st_icao = st_obj.icao.upper()
                    back_p = prev_cycle_res.get(st_icao)
                    if not isinstance(back_p, Mapping):
                        continue
                    back_daily = extract_valid_wn3_daily_extremes(back_p, st_obj.timezone)
                    if not back_daily:
                        continue
                    cur_p = merged_batch.get(st_icao)
                    if not isinstance(cur_p, dict):
                        continue
                    cur_daily = dict(cur_p.get("daily_extremes_c") or {})
                    for d_iso, entry in back_daily.items():
                        cur_daily[d_iso] = _merge_daily_entry(
                            cur_daily.get(d_iso), entry, prefer_candidate=False
                        )
                    pruned = _prune_daily_extremes_window(
                        cur_daily, station_timezone=st_obj.timezone, now_utc=now_utc
                    )
                    if pruned:
                        cur_p["daily_extremes_c"] = pruned

            batch_res = merged_batch

        with self._cache_lock:
            if batch_res:
                self._batch_cache[cache_key] = (now_utc, batch_res)
                for st_icao, payload in batch_res.items():
                    daily = payload.get("daily_extremes_c")
                    if isinstance(daily, dict) and daily:
                        self._daily_extremes_by_icao[st_icao] = dict(daily)
                self._enriched_icaos = frozenset(batch_res.keys())
                self._failure_until.pop(cache_key, None)
            else:
                self._mark_failure(cache_key, now_utc)
        return dict(batch_res.get(icao) or {})
