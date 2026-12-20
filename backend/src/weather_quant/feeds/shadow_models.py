"""Silent shadow feed hub for AI weather models (AIFS/AIGFS) and regional high-res physics.

Stage 1 defaults to a single batched call per station to ``api.open-meteo.com/v1/forecast``
(``cost=1.0``) collecting deterministic AI models (``ecmwf_aifs025_single``, ``ncep_aigfs025``)
plus regional high-res physics and ``minutely_15`` (US), storing compact summaries under
``ensemble.metadata["shadow_models"]`` without altering ``emos-student-t-v2`` probabilities.
Multi-member calls to ``ensemble-api.open-meteo.com`` are gated behind
``enable_shadow_ensembles=False`` so shadow collection never starves the live NWP quota.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import httpx

from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import EnsembleSnapshot, Station
from weather_quant.probability.student_t_emos import region_of_station

logger = logging.getLogger(__name__)

OPEN_METEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

AI_ENSEMBLE_MODELS: tuple[str, ...] = ("ecmwf_aifs025", "ncep_aigefs025")
AI_SINGLE_MODELS: tuple[str, ...] = ("ecmwf_aifs025_single", "ncep_aigfs025")
ASIA_NEW3_MODELS: tuple[str, ...] = (
    "dwd_aicon_global_native",
    "icon_global",
    "ecmwf_ifs",
)
# 2026 shadow-collect-only models (0% weight in active v4.6.2b/v4.6.2c; opt-in via v4.6.3+)
SHADOW_COLLECT_GLOBAL_MODELS: tuple[str, ...] = (
    "dwd_aicon_global_native",
    "google_weathernext2_ensemble_mean",
    "google_weathernext3_ensemble_mean",
    "ecmwf_aifs025_ensemble_mean",
)
_CENTRAL_EU_ICAOS: frozenset[str] = frozenset(
    {"EDDM", "EHAM", "LFPB", "LFPG", "EPWA", "LIMC", "LOWW", "LSZH"}
)
# Live-verified Open-Meteo regional domain allowlists (out-of-domain models return HTTP 400 for the whole batch)
_ICON_D2_EPS_ICAOS: frozenset[str] = frozenset(
    {"EDDM", "EGLC", "EGLL", "EHAM", "LFPB", "LFPG", "LIMC", "LOWW", "LSZH"}
)
_ICON_CH2_ICAOS: frozenset[str] = frozenset(
    {"EDDM", "LFPB", "LFPG", "LIMC", "LOWW", "LSZH"}
)
_UK_ICAOS: frozenset[str] = frozenset({"EGLC", "EGLL"})
SHADOW_COLLECT_ONLY_MODELS: frozenset[str] = frozenset(
    {
        "dwd_aicon_global_native",
        "google_weathernext2_ensemble_mean",
        "google_weathernext3_ensemble_mean",
        "ecmwf_aifs025_ensemble_mean",
        "dwd_icon_d2_eps_ensemble_mean",
        "meteoswiss_icon_ch2_ensemble_mean",
        "ukmo_uk_ensemble_mean_2km",
    }
)

_ENS_KEY_PREFIX_RE = re.compile(r"^temperature_2m_(?:member\d+_)?(.+)$")
_MODEL_SUFFIX_STRIP = ("_ensemble", "_eps")


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _append_unique(base: Sequence[str], extras: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in (*base, *extras):
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def select_shadow_models_for_station(
    station: Station,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """Return ``(ensemble_models, highres_models, fetch_minutely_15)`` for *station*."""
    icao = station.icao.strip().upper()
    country = station.country.strip().upper()
    region = region_of_station(station)

    if region == "US" or country == "US":
        hr_models = _append_unique(
            ("gfs_hrrr", "ncep_nbm_conus", "gem_hrdps_continental", *AI_SINGLE_MODELS),
            SHADOW_COLLECT_GLOBAL_MODELS,
        )
        return (AI_ENSEMBLE_MODELS, hr_models, True)

    if region == "EU":
        reg_ens = "icon_d2" if icao in _CENTRAL_EU_ICAOS else "icon_eu"
        if country in {"GB", "UK"} or icao in _UK_ICAOS:
            base_hr: tuple[str, ...] = (
                "ukmo_uk_deterministic_2km",
                "icon_d2",
                "icon_eu",
                "meteofrance_arome_france",
                "meteofrance_arpege_europe",
                "knmi_harmonie_arome_europe",
                *AI_SINGLE_MODELS,
            )
        else:
            base_hr = (
                reg_ens,
                "meteofrance_arome_france",
                "meteofrance_arpege_europe",
                "knmi_harmonie_arome_europe",
                *AI_SINGLE_MODELS,
            )
        regional_extras: list[str] = []
        if icao in _UK_ICAOS:
            regional_extras.append("ukmo_uk_ensemble_mean_2km")
        if icao in _ICON_D2_EPS_ICAOS:
            regional_extras.append("dwd_icon_d2_eps_ensemble_mean")
        if icao in _ICON_CH2_ICAOS:
            regional_extras.append("meteoswiss_icon_ch2_ensemble_mean")
        hr_models = _append_unique(base_hr, (*regional_extras, *SHADOW_COLLECT_GLOBAL_MODELS))
        return AI_ENSEMBLE_MODELS, hr_models, False

    if country == "JP" or icao.startswith("RJ"):
        base_hr = ("jma_msm", "jma_gsm", *ASIA_NEW3_MODELS, "ukmo_global_deterministic_10km", *AI_SINGLE_MODELS)
    elif country == "KR" or icao.startswith("RK"):
        base_hr = ("kma_gdps", "jma_gsm", *ASIA_NEW3_MODELS, "ukmo_global_deterministic_10km", *AI_SINGLE_MODELS)
    elif country == "CA" or icao.startswith("CY"):
        base_hr = ("gem_hrdps_continental", *ASIA_NEW3_MODELS, "ukmo_global_deterministic_10km", *AI_SINGLE_MODELS)
    else:
        base_hr = (
            *ASIA_NEW3_MODELS,
            "ukmo_global_deterministic_10km",
            "meteofrance_arpege_world",
            "gem_global",
            *AI_SINGLE_MODELS,
        )
    hr_models = _append_unique(base_hr, SHADOW_COLLECT_GLOBAL_MODELS)
    return AI_ENSEMBLE_MODELS, hr_models, False


def _match_requested_model(
    raw_key: str,
    block_model: str | None,
    requested_models: Sequence[str],
    *,
    default_model: str | None = None,
) -> str | None:
    if raw_key == "temperature_2m":
        return block_model or default_model
    m = _ENS_KEY_PREFIX_RE.match(raw_key)
    if not m:
        return None
    tail = m.group(1)
    # Match exact or Open-Meteo suffixes like _ensemble / _eps (prefer longest match)
    candidates = sorted(requested_models, key=len, reverse=True)
    for model in candidates:
        if tail == model:
            return model
        for suf in _MODEL_SUFFIX_STRIP:
            if tail == f"{model}{suf}":
                return model
    if block_model and block_model in requested_models:
        return block_model
    return None


def _linear_percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile in ``[0, 1]`` from pre-sorted values."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _compute_daily_extreme_stats(
    member_lists: Sequence[Sequence[float | None]],
    day_indices_by_date: Mapping[str, Sequence[int]],
    *,
    min_daily_hours: int,
) -> dict[str, dict[str, float]]:
    """Compute per-local-date extreme dispersion (std, p10, p90) across ensemble members."""
    max_std: dict[str, float] = {}
    max_p10: dict[str, float] = {}
    max_p90: dict[str, float] = {}
    min_std: dict[str, float] = {}
    min_p10: dict[str, float] = {}
    min_p90: dict[str, float] = {}

    for day_iso, idxs in day_indices_by_date.items():
        if len(idxs) < min_daily_hours:
            continue
        day_highs: list[float] = []
        day_lows: list[float] = []
        for member in member_lists:
            vals = [member[i] for i in idxs if i < len(member) and member[i] is not None]
            if len(vals) >= min_daily_hours:
                day_highs.append(max(vals))
                day_lows.append(min(vals))
        if not day_highs:
            continue
        day_highs.sort()
        day_lows.sort()
        max_std[day_iso] = round(pstdev(day_highs), 3) if len(day_highs) > 1 else 0.0
        max_p10[day_iso] = round(_linear_percentile(day_highs, 0.10), 3)
        max_p90[day_iso] = round(_linear_percentile(day_highs, 0.90), 3)
        min_std[day_iso] = round(pstdev(day_lows), 3) if len(day_lows) > 1 else 0.0
        min_p10[day_iso] = round(_linear_percentile(day_lows, 0.10), 3)
        min_p90[day_iso] = round(_linear_percentile(day_lows, 0.90), 3)

    stats: dict[str, dict[str, float]] = {}
    if max_std:
        stats["daily_max_std_c"] = max_std
        stats["daily_max_p10_c"] = max_p10
        stats["daily_max_p90_c"] = max_p90
        stats["daily_min_std_c"] = min_std
        stats["daily_min_p10_c"] = min_p10
        stats["daily_min_p90_c"] = min_p90
    return stats


def parse_shadow_ensemble_payload(
    payload: dict[str, Any] | list[dict[str, Any]],
    requested_models: Sequence[str],
    station_timezone: str = "UTC",
    *,
    min_daily_hours: int = 12,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Extract hourly mean/std and per-local-date extreme std/p10/p90 per ensemble model."""
    blocks = payload if isinstance(payload, list) else [payload]
    try:
        station_tz: timezone | ZoneInfo = ZoneInfo(station_timezone)
    except Exception:
        station_tz = timezone.utc
    ref_times_iso: list[str] = []
    ref_times_dt: list[datetime] = []
    series_by_model: dict[str, list[list[float | None]]] = {}

    for block_idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        raw_block_model = block.get("model")
        block_model = str(raw_block_model) if isinstance(raw_block_model, str) and raw_block_model else None
        hourly = block.get("hourly")
        if not isinstance(hourly, dict):
            continue
        raw_times = hourly.get("time") or []
        parsed_times = [_parse_iso_utc(str(t)) for t in raw_times]
        if not parsed_times:
            continue
        if not ref_times_dt:
            ref_times_dt = parsed_times
            ref_times_iso = [dt.isoformat() for dt in parsed_times]

        time_idx = {ts: idx for idx, ts in enumerate(parsed_times)}
        default_m = requested_models[block_idx] if len(blocks) > 1 and block_idx < len(requested_models) else (
            requested_models[0] if len(requested_models) == 1 else None
        )

        for key, vals in hourly.items():
            if not isinstance(key, str) or not key.startswith("temperature_2m") or not isinstance(vals, list):
                continue
            model_name = _match_requested_model(
                key, block_model, requested_models, default_model=default_m
            )
            if model_name is None:
                continue
            aligned: list[float | None] = []
            has_any = False
            for rts in ref_times_dt:
                pos = time_idx.get(rts)
                val = vals[pos] if pos is not None and pos < len(vals) else None
                if val is None:
                    aligned.append(None)
                else:
                    aligned.append(float(val))
                    has_any = True
            if has_any:
                series_by_model.setdefault(model_name, []).append(aligned)

    aggregates: dict[str, dict[str, Any]] = {}
    n_hours = len(ref_times_dt)
    day_indices_by_date: dict[str, list[int]] = {}
    for h_idx, rts in enumerate(ref_times_dt):
        day_iso = rts.astimezone(station_tz).date().isoformat()
        day_indices_by_date.setdefault(day_iso, []).append(h_idx)

    for model_name, member_lists in series_by_model.items():
        hourly_mean: list[float | None] = []
        hourly_std: list[float | None] = []
        for h in range(n_hours):
            col = [m[h] for m in member_lists if m[h] is not None]
            if not col:
                hourly_mean.append(None)
                hourly_std.append(None)
            else:
                hourly_mean.append(round(mean(col), 3))
                hourly_std.append(round(pstdev(col), 3) if len(col) > 1 else 0.0)
        if any(v is not None for v in hourly_mean):
            entry: dict[str, Any] = {
                "member_count": len(member_lists),
                "hourly_mean_c": hourly_mean,
                "hourly_std_c": hourly_std,
            }
            entry.update(
                _compute_daily_extreme_stats(
                    member_lists,
                    day_indices_by_date,
                    min_daily_hours=min_daily_hours,
                )
            )
            aggregates[model_name] = entry
    return ref_times_iso, aggregates


def parse_shadow_highres_payload(
    payload: dict[str, Any] | list[dict[str, Any]],
    requested_models: Sequence[str],
    station_timezone: str,
    *,
    min_m15_points_per_day: int = 1,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Extract hourly deterministic curves and optional minutely_15 daily extremes."""
    blocks = payload if isinstance(payload, list) else [payload]
    try:
        station_tz = ZoneInfo(station_timezone)
    except Exception:
        station_tz = timezone.utc

    ref_times_iso: list[str] = []
    ref_times_dt: list[datetime] = []
    highres: dict[str, dict[str, Any]] = {}

    for block_idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        raw_block_model = block.get("model")
        block_model = str(raw_block_model) if isinstance(raw_block_model, str) and raw_block_model else None
        default_m = requested_models[block_idx] if len(blocks) > 1 and block_idx < len(requested_models) else (
            requested_models[0] if len(requested_models) == 1 else None
        )

        hourly = block.get("hourly")
        if isinstance(hourly, dict) and hourly.get("time"):
            parsed_times = [_parse_iso_utc(str(t)) for t in hourly["time"]]
            if parsed_times and not ref_times_dt:
                ref_times_dt = parsed_times
                ref_times_iso = [dt.isoformat() for dt in parsed_times]
            time_idx = {ts: idx for idx, ts in enumerate(parsed_times)}
            for key, vals in hourly.items():
                if not isinstance(key, str) or not key.startswith("temperature_2m") or not isinstance(vals, list):
                    continue
                model_name = _match_requested_model(
                    key, block_model, requested_models, default_model=default_m
                )
                if model_name is None:
                    continue
                aligned: list[float | None] = []
                has_any = False
                for rts in ref_times_dt:
                    pos = time_idx.get(rts)
                    val = vals[pos] if pos is not None and pos < len(vals) else None
                    if val is None:
                        aligned.append(None)
                    else:
                        aligned.append(round(float(val), 3))
                        has_any = True
                if has_any:
                    highres.setdefault(model_name, {})["hourly_c"] = aligned

        minutely = block.get("minutely_15")
        if isinstance(minutely, dict) and minutely.get("time"):
            m_times = [_parse_iso_utc(str(t)).astimezone(station_tz).date().isoformat() for t in minutely["time"]]
            for key, vals in minutely.items():
                if not isinstance(key, str) or not key.startswith("temperature_2m") or not isinstance(vals, list):
                    continue
                model_name = _match_requested_model(
                    key, block_model, requested_models, default_model=default_m
                )
                if model_name is None:
                    continue
                by_day: dict[str, list[float]] = {}
                for day_iso, raw_v in zip(m_times, vals):
                    if raw_v is None:
                        continue
                    by_day.setdefault(day_iso, []).append(float(raw_v))
                filtered_days = {d: vs for d, vs in sorted(by_day.items()) if len(vs) >= min_m15_points_per_day}
                if filtered_days:
                    entry = highres.setdefault(model_name, {})
                    entry["minutely_15_daily_max_c"] = {d: round(max(vs), 3) for d, vs in filtered_days.items()}
                    entry["minutely_15_daily_min_c"] = {d: round(min(vs), 3) for d, vs in filtered_days.items()}

    return ref_times_iso, highres


def _extract_shadow_cloud_cover(
    payload: dict[str, Any] | list[dict[str, Any]],
    ref_times_iso: Sequence[str],
    *,
    exclude_models: frozenset[str] = SHADOW_COLLECT_ONLY_MODELS,
) -> list[float | None]:
    """Average hourly cloud_cover (%) across baseline models aligned to *ref_times_iso*.

    Excludes ``SHADOW_COLLECT_ONLY_MODELS`` by default so shadow-collect-only feeds
    preserve exact bitwise parity of ``metadata['cloud_cover']`` in active models.
    """
    if not ref_times_iso:
        return []
    blocks = payload if isinstance(payload, list) else [payload]
    ref_dt = [_parse_iso_utc(ts) for ts in ref_times_iso]
    sums = [0.0] * len(ref_dt)
    counts = [0] * len(ref_dt)
    for block in blocks:
        if not isinstance(block, dict):
            continue
        raw_block_model = block.get("model")
        block_model = str(raw_block_model) if isinstance(raw_block_model, str) and raw_block_model else None
        if block_model and block_model in exclude_models:
            continue
        hourly = block.get("hourly")
        if not isinstance(hourly, dict) or not hourly.get("time"):
            continue
        parsed_times = [_parse_iso_utc(str(t)) for t in hourly["time"]]
        time_idx = {ts: idx for idx, ts in enumerate(parsed_times)}
        for key, vals in hourly.items():
            if not isinstance(key, str) or not key.startswith("cloud_cover") or not isinstance(vals, list):
                continue
            if exclude_models and key.startswith("cloud_cover_"):
                suffix = key[len("cloud_cover_") :]
                if suffix in exclude_models or any(
                    suffix.endswith(s) and suffix[: -len(s)] in exclude_models for s in _MODEL_SUFFIX_STRIP
                ):
                    continue
            for out_idx, rts in enumerate(ref_dt):
                pos = time_idx.get(rts)
                if pos is not None and pos < len(vals) and vals[pos] is not None:
                    sums[out_idx] += float(vals[pos])
                    counts[out_idx] += 1
    if not any(counts):
        return []
    return [round(sums[i] / counts[i], 1) if counts[i] > 0 else None for i in range(len(ref_dt))]


class ShadowModelFeedHub:
    """Rate-limited async hub collecting AI weather models and regional high-res forecasts.

    Stage 1 defaults to single-call ``api.open-meteo.com/v1/forecast`` (``cost=1.0``,
    AI deterministic + regional high-res) and gates ``ensemble-api.open-meteo.com``
    behind ``enable_shadow_ensembles=False`` to protect live NWP ensemble quota.
    Designed for silent shadow archiving only: never raises into the trading hot path,
    isolates HTTP 429 cooldowns per endpoint, and caps network fetches per runtime cycle.
    """

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        client: httpx.AsyncClient | None = None,
        refresh_minutes: int | None = None,
        refresh_minutes_us: int = 60,
        refresh_minutes_global: int = 180,
        ensemble_refresh_minutes: int = 360,
        max_fetches_per_cycle: int = 4,
        inter_request_delay_seconds: float = 1.2,
        enabled: bool = True,
        enable_shadow_ensembles: bool = False,
        timeout_seconds: float = 15.0,
        failure_cooldown_minutes: int = 15,
    ) -> None:
        self._clock: Clock = clock or SystemClock()
        self._external_client = client
        if refresh_minutes is not None:
            fixed_refresh = timedelta(minutes=max(5, refresh_minutes))
            self._refresh_us = fixed_refresh
            self._refresh_global = fixed_refresh
        else:
            self._refresh_us = timedelta(minutes=max(5, refresh_minutes_us))
            self._refresh_global = timedelta(minutes=max(5, refresh_minutes_global))
        self._ens_refresh = timedelta(minutes=max(30, ensemble_refresh_minutes))
        self._failure_cooldown = timedelta(minutes=max(1, int(failure_cooldown_minutes)))
        self._max_fetches_per_cycle = max(1, max_fetches_per_cycle)
        self._inter_request_delay = max(0.0, inter_request_delay_seconds)
        self.enabled = bool(enabled)
        self._enable_shadow_ensembles = bool(enable_shadow_ensembles)
        self._timeout_seconds = timeout_seconds

        self._cache: dict[str, tuple[datetime, dict[str, Any]]] = {}
        self._ens_cache: dict[str, tuple[datetime, list[str], dict[str, Any]]] = {}
        self._hr_cache: dict[str, tuple[datetime, list[str], dict[str, Any]]] = {}
        self._hr_cloud_cache: dict[str, list[float | None]] = {}
        self._failure_until: dict[tuple[str, str], datetime] = {}
        self._ens_cooldown_until: datetime | None = None
        self._ens_consecutive_429s: int = 0
        self._hr_cooldown_until: datetime | None = None
        self._hr_consecutive_429s: int = 0
        self._cycle_fetch_count: int = 0

    def _station_refresh_interval(self, station: Station) -> timedelta:
        if region_of_station(station) == "US" or station.country.strip().upper() == "US":
            return self._refresh_us
        return self._refresh_global

    def begin_cycle(self) -> None:
        """Reset per-cycle network fetch budget at the start of each runtime tick."""
        self._cycle_fetch_count = 0

    def _in_cooldown(self, endpoint: str, now_utc: datetime) -> bool:
        until = self._ens_cooldown_until if endpoint == "ensemble" else self._hr_cooldown_until
        return until is not None and now_utc < until

    def _reset_cooldown(self, endpoint: str) -> None:
        if endpoint == "ensemble":
            self._ens_consecutive_429s = 0
            self._ens_cooldown_until = None
        else:
            self._hr_consecutive_429s = 0
            self._hr_cooldown_until = None

    def _trigger_429_cooldown(
        self, endpoint: str, now_utc: datetime, retry_after_header: str | None = None
    ) -> None:
        if endpoint == "ensemble":
            self._ens_consecutive_429s += 1
            count = self._ens_consecutive_429s
        else:
            self._hr_consecutive_429s += 1
            count = self._hr_consecutive_429s
        backoff_sec = min(3600, 600 * (2 ** (count - 1)))
        if retry_after_header is not None:
            try:
                backoff_sec = max(backoff_sec, min(3600, int(float(retry_after_header))))
            except ValueError:
                pass
        until = now_utc + timedelta(seconds=backoff_sec)
        if endpoint == "ensemble":
            self._ens_cooldown_until = until
        else:
            self._hr_cooldown_until = until
        logger.warning(
            "Shadow feed %s Open-Meteo 429; cooling down for %ss", endpoint, backoff_sec
        )

    async def _fetch_endpoint_json(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        url: str,
        params: dict[str, Any],
    ) -> Any | None:
        resp = await client.get(url, params=params)
        if resp.status_code == 429:
            self._trigger_429_cooldown(
                endpoint, ensure_utc(self._clock.now()), resp.headers.get("Retry-After")
            )
            return None
        resp.raise_for_status()
        self._reset_cooldown(endpoint)
        return resp.json()

    async def get_shadow_payload(self, station: Station) -> dict[str, Any] | None:
        """Return cached or freshly fetched shadow-model dict for *station*."""
        if not self.enabled:
            return None
        now_utc = ensure_utc(self._clock.now())
        icao = station.icao.strip().upper()
        cached = self._cache.get(icao)
        hr_cached = self._hr_cache.get(icao)
        ens_cached = self._ens_cache.get(icao)

        hr_ttl = self._station_refresh_interval(station)
        hr_fresh = hr_cached is not None and (now_utc - hr_cached[0]) < hr_ttl
        ens_fresh = (
            (not self._enable_shadow_ensembles)
            or (ens_cached is not None and (now_utc - ens_cached[0]) < self._ens_refresh)
        )
        if cached is not None and hr_fresh and ens_fresh:
            return dict(cached[1])

        ens_models, hr_models, fetch_m15 = select_shadow_models_for_station(station)
        ens_fail_until = self._failure_until.get(("ensemble", icao))
        hr_fail_until = self._failure_until.get(("highres", icao))
        want_ens = (
            self._enable_shadow_ensembles
            and not ens_fresh
            and bool(ens_models)
            and not self._in_cooldown("ensemble", now_utc)
            and not (ens_fail_until is not None and now_utc < ens_fail_until)
        )
        want_hr = (
            not hr_fresh
            and bool(hr_models)
            and not self._in_cooldown("highres", now_utc)
            and not (hr_fail_until is not None and now_utc < hr_fail_until)
        )

        if (not want_ens and not want_hr) or self._cycle_fetch_count >= self._max_fetches_per_cycle:
            return dict(cached[1]) if cached is not None else None

        self._cycle_fetch_count += 1
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self._timeout_seconds)
        ens_times: list[str] = ens_cached[1] if ens_cached is not None else []
        ens_agg: dict[str, dict[str, Any]] = ens_cached[2] if ens_cached is not None else {}
        hr_times: list[str] = hr_cached[1] if hr_cached is not None else []
        hr_agg: dict[str, dict[str, Any]] = hr_cached[2] if hr_cached is not None else {}
        fetched_any = False

        base_params: dict[str, Any] = {
            "latitude": station.lat,
            "longitude": station.lon,
            "elevation": station.elevation_m,
            "hourly": "temperature_2m",
            "past_days": 1,
            "forecast_days": 5,
            "timezone": "UTC",
        }

        try:
            # 1. AI ensembles (ecmwf_aifs025 + ncep_aigefs025) on 6h refresh budget
            if want_ens:
                try:
                    raw = await self._fetch_endpoint_json(
                        client,
                        "ensemble",
                        OPEN_METEO_ENSEMBLE_URL,
                        {**base_params, "models": ",".join(ens_models)},
                    )
                    if raw is not None:
                        parsed_t, parsed_e = parse_shadow_ensemble_payload(
                            raw, ens_models, station_timezone=station.timezone
                        )
                        if parsed_e:
                            ens_times, ens_agg = parsed_t, parsed_e
                            self._ens_cache[icao] = (now_utc, ens_times, ens_agg)
                            self._failure_until.pop(("ensemble", icao), None)
                            fetched_any = True
                        else:
                            self._failure_until[("ensemble", icao)] = now_utc + self._failure_cooldown
                except Exception as exc:
                    self._failure_until[("ensemble", icao)] = now_utc + self._failure_cooldown
                    logger.debug("Shadow ensemble fetch failed for %s: %s", icao, exc)

            if want_ens and want_hr and self._inter_request_delay > 0.0 and self._external_client is None:
                await asyncio.sleep(self._inter_request_delay)

            # 2. Single batched call for AI deterministic + regional high-res (+ minutely_15 for US)
            if want_hr:
                try:
                    hr_params: dict[str, Any] = {
                        **base_params,
                        "hourly": "temperature_2m,cloud_cover",
                        "models": ",".join(hr_models),
                    }
                    if fetch_m15:
                        hr_params["minutely_15"] = "temperature_2m"
                    raw = await self._fetch_endpoint_json(
                        client,
                        "highres",
                        OPEN_METEO_FORECAST_URL,
                        hr_params,
                    )
                    if raw is not None:
                        parsed_ht, parsed_h = parse_shadow_highres_payload(
                            raw,
                            hr_models,
                            station.timezone,
                            min_m15_points_per_day=48,
                        )
                        if parsed_h:
                            hr_times, hr_agg = parsed_ht, parsed_h
                            self._hr_cache[icao] = (now_utc, hr_times, hr_agg)
                            self._failure_until.pop(("highres", icao), None)
                            cloud_series = _extract_shadow_cloud_cover(raw, hr_times)
                            if cloud_series:
                                self._hr_cloud_cache[icao] = cloud_series
                            fetched_any = True
                        else:
                            self._failure_until[("highres", icao)] = now_utc + self._failure_cooldown
                except Exception as exc:
                    self._failure_until[("highres", icao)] = now_utc + self._failure_cooldown
                    logger.debug("Shadow highres fetch failed for %s: %s", icao, exc)
        finally:
            if owns_client:
                await client.aclose()

        if not fetched_any and (not ens_agg and not hr_agg):
            return dict(cached[1]) if cached is not None else None
        if not fetched_any and cached is not None:
            return dict(cached[1])

        payload: dict[str, Any] = {
            "fetched_at_utc": ensure_utc(self._clock.now()).isoformat(),
            "ensemble_timestamps_utc": ens_times,
            "ensembles": ens_agg,
            "highres_timestamps_utc": hr_times,
            "highres": hr_agg,
        }
        cached_cloud = self._hr_cloud_cache.get(icao)
        if cached_cloud:
            payload["cloud_cover"] = cached_cloud
        self._cache[icao] = (now_utc, dict(payload))
        return payload

    async def enrich_ensemble(
        self,
        ensemble: EnsembleSnapshot,
        station: Station,
    ) -> EnsembleSnapshot:
        """Attach ``metadata['shadow_models']`` without modifying primary NWP fields."""
        payload = await self.get_shadow_payload(station)
        if not payload:
            return ensemble
        merged_meta = dict(ensemble.metadata or {})
        merged_meta["shadow_models"] = payload
        cloud_vals = payload.get("cloud_cover")
        if isinstance(cloud_vals, list) and cloud_vals and "cloud_cover" not in merged_meta:
            hr_ts = payload.get("highres_timestamps_utc")
            if isinstance(hr_ts, list) and len(hr_ts) == len(cloud_vals):
                paired = [(ts, v) for ts, v in zip(hr_ts, cloud_vals) if v is not None]
                merged_meta["cloud_cover"] = [v for _, v in paired]
                if "cloud_cover_timestamps_utc" not in merged_meta:
                    merged_meta["cloud_cover_timestamps_utc"] = [ts for ts, _ in paired]
            else:
                merged_meta["cloud_cover"] = [v for v in cloud_vals if v is not None]
        return ensemble.model_copy(update={"metadata": merged_meta})
