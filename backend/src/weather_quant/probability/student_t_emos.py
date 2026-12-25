"""Analytical Student-t EMOS primitives: regional NWP weights, EWMA bias, t-MLE scale & warm-start.

Validated on the 365-day quarantined walk-forward benchmark (<= 2026-11-24):
- Analytical Student-t(df=7) CDF integration over exact bucket_effective_bounds_c
- Regional simplex NWP weights (ECMWF / GFS / ICON) for US, EU, and ASIA_OTHER
- De-biased heteroscedastic variance sigma^2 = c0 + c1 * inter_model_var
- EWMA-14 station bias + outlier-resistant Student-t weighted MLE station scale shrunk to 1.0
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
from scipy import special

from weather_quant.domain.clock import TemporalIntegrityError, assert_before_decision
from weather_quant.domain.models import Bucket, EnsembleSnapshot, Polarity, Station

_EPS = 1e-9
_CDF_FLOOR = 1e-6
_CACHE_LOCK = threading.Lock()

# Learned strictly on 365-day walk-forward history <= 2026-11-24 (zero OOS leakage into 2026-11-25+)
DEFAULT_REGIONAL_NWP_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "US_HIGHEST": (0.050, 0.401, 0.549),
    "US_LOWEST": (0.219, 0.133, 0.647),
    "EU_HIGHEST": (0.258, 0.148, 0.594),
    "EU_LOWEST": (0.230, 0.050, 0.720),
    "ASIA_OTHER_HIGHEST": (0.443, 0.050, 0.507),
    "ASIA_OTHER_LOWEST": (0.406, 0.185, 0.410),
}

DEFAULT_REGIONAL_DEBIASED_HET_VAR: dict[str, tuple[float, float]] = {
    "US_HIGHEST": (1.227, 0.137),
    "US_LOWEST": (1.247, 0.215),
    "EU_HIGHEST": (0.767, 0.249),
    "EU_LOWEST": (1.082, 0.195),
    "ASIA_OTHER_HIGHEST": (1.157, 0.138),
    "ASIA_OTHER_LOWEST": (1.258, 0.059),
}

# Student-t(df=6) NLL heteroscedastic variance (c0, c1_old3_var, c2_debiased_fam_var) on <= 2026-11-24
DEFAULT_REGIONAL_FAMILY_HET_VAR: dict[str, tuple[float, float, float]] = {
    "US_HIGHEST": (0.805, 0.211, 1.393),
    "US_LOWEST": (1.100, 0.067, 1.318),
    "EU_HIGHEST": (0.592, 0.295, 1.205),
    "EU_LOWEST": (0.992, 0.348, 1.271),
    "ASIA_OTHER_HIGHEST": (0.732, 0.174, 1.347),
    "ASIA_OTHER_LOWEST": (0.970, 0.071, 1.180),
}

AI_SHADOW_MODELS: tuple[str, ...] = (
    "ecmwf_aifs025_single",
    "ncep_aigfs025",
    "dwd_aicon_global_native",
)
ASIA_ONLY_NEW3_MODELS: frozenset[str] = frozenset(
    {"dwd_aicon_global_native", "icon_global", "ecmwf_ifs"}
)
# Opt-in 2026 shadow models for future v4.6.3+ (strictly 0% weight unless enable_v4_6_3_shadow_models=True)
V4_6_3_AI_SHADOW_MODELS: tuple[str, ...] = (
    "google_weathernext2_ensemble_mean",
    "ecmwf_aifs025_ensemble_mean",
)
V4_6_3_HIGHRES_SHADOW_MODELS: tuple[str, ...] = (
    "dwd_icon_d2_eps_ensemble_mean",
    "ukmo_uk_ensemble_mean_2km",
    "meteoswiss_icon_ch2_ensemble_mean",
)
V4_6_3_COLLECT_ONLY_MODELS: frozenset[str] = frozenset(
    {"google_weathernext3_ensemble_mean"}
)
V4_6_3_OPT_IN_SHADOW_MODELS: frozenset[str] = frozenset(
    (*V4_6_3_AI_SHADOW_MODELS, *V4_6_3_HIGHRES_SHADOW_MODELS, *V4_6_3_COLLECT_ONLY_MODELS)
)
CLEAN_DNWP_AI_MODELS: tuple[str, ...] = ("dnwp_ecmwf_aifs",)
# Pure 1.3-13km high-resolution physical NWP models (never mixed with statistical MOS or coarse 25-55km globals)
CONVECTIVE_HIGHRES_MODELS: tuple[str, ...] = (
    "gfs_hrrr",
    "gem_hrdps_continental",
    "ukmo_uk_deterministic_2km",
    "icon_d2",
    "meteofrance_arome_france",
    "knmi_harmonie_arome_europe",
    "jma_msm",
    "icon_global",
    "ecmwf_ifs",
)
CLEAN_DNWP_HIGHRES_MODELS: tuple[str, ...] = ("dnwp_national_local", "dnwp_hrrr")
# Statistical MOS models present in shadow_models (handled separately via MOS pool to avoid double counting)
MOS_SHADOW_MODELS: tuple[str, ...] = ("ncep_nbm_conus",)
CLEAN_DNWP_MOS_MODELS: tuple[str, ...] = ("dnwp_nws_gridpoints", "dnwp_nws_wfo", "dnwp_nbm")
# Coarser 10-55km regional/global synoptic models (used only as fallback when no convective HighRes exists)
SYNOPTIC_SHADOW_MODELS: tuple[str, ...] = (
    "icon_eu",
    "meteofrance_arpege_europe",
    "ukmo_global_deterministic_10km",
    "gem_global",
    "kma_gdps",
    "meteofrance_arpege_world",
    "jma_gsm",
)
HIGHRES_SHADOW_MODELS: tuple[str, ...] = (
    "gfs_hrrr",
    "ncep_nbm_conus",
    "gem_hrdps_continental",
    "ukmo_uk_deterministic_2km",
    "icon_d2",
    "icon_eu",
    "meteofrance_arome_france",
    "meteofrance_arpege_europe",
    "knmi_harmonie_arome_europe",
    "jma_msm",
    "kma_gdps",
    "jma_gsm",
    "ukmo_global_deterministic_10km",
    "meteofrance_arpege_world",
    "gem_global",
)

# Debiased simplex weights learned strictly on 365-day history <= 2026-11-24: (old3, highres, ai)
DEFAULT_REGIONAL_FAMILY_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "US_HIGHEST": (0.250, 0.443, 0.307),
    "US_LOWEST": (0.474, 0.093, 0.433),
    "EU_HIGHEST": (0.476, 0.221, 0.303),
    "EU_LOWEST": (0.607, 0.251, 0.141),
    "ASIA_OTHER_HIGHEST": (0.576, 0.057, 0.367),
    "ASIA_OTHER_LOWEST": (0.467, 0.276, 0.257),
}

# Inverse-MSE weights (1 / max(0.5, rmse^2)) on 365-day history <= 2026-11-24
DEFAULT_SHADOW_MODEL_WEIGHTS: dict[str, float] = {
    "ukmo_uk_deterministic_2km": 0.7588,
    "icon_d2": 0.7406,
    "icon_eu": 0.6763,
    "meteofrance_arome_france": 0.6161,
    "knmi_harmonie_arome_europe": 0.4559,
    "ncep_nbm_conus": 0.4006,
    "meteofrance_arpege_europe": 0.3853,
    "gem_hrdps_continental": 0.3796,
    "ecmwf_aifs025_single": 0.3539,
    "jma_msm": 0.3365,
    "icon_global": 0.7000,
    "ecmwf_ifs": 0.5500,
    "dwd_aicon_global_native": 0.7500,
    "gem_global": 0.3093,
    "ncep_aigfs025": 0.2983,
    "gfs_hrrr": 0.2718,
    "meteofrance_arpege_world": 0.2716,
    "ukmo_global_deterministic_10km": 0.2665,
    "kma_gdps": 0.1979,
    "jma_gsm": 0.0913,
    # Clean independent Direct NWP slot weights (only active when use_clean_direct_nwp_slots=True)
    "dnwp_nws_gridpoints": 1.5000,
    "dnwp_nws_wfo": 0.8000,
    "dnwp_national_local": 1.0000,
    "dnwp_ecmwf_aifs": 0.5500,
    "dnwp_hrrr": 0.4500,
    "dnwp_nbm": 0.5500,
    # Opt-in clean 31-member NCEP AIGFS ensemble slot (unused unless enable_ncep_aigefs025_slot=True)
    "ncep_aigefs025": 0.4000,
    # Opt-in 2026 shadow model weights (strictly unused unless enable_v4_6_3_shadow_models=True)
    "google_weathernext2_ensemble_mean": 0.7000,
    "ecmwf_aifs025_ensemble_mean": 0.6500,
    "dwd_icon_d2_eps_ensemble_mean": 0.8000,
    "ukmo_uk_ensemble_mean_2km": 0.8500,
    "meteoswiss_icon_ch2_ensemble_mean": 0.7200,
}


def region_of_station(station: Station) -> Literal["US", "EU", "ASIA_OTHER"]:
    """Map ICAO Station country into the 3 regional EMOS calibration pools."""
    c = station.country.strip().upper()
    if c == "US":
        return "US"
    if c in {"FR", "DE", "GB", "NL", "ES", "IT", "AT", "CH", "RU", "TR", "FI", "PL"}:
        return "EU"
    return "ASIA_OTHER"


def region_polarity_key(station: Station, polarity: Polarity) -> str:
    return f"{region_of_station(station)}_{polarity.value}"


ASIA_COASTAL_COUNTRIES: frozenset[str] = frozenset(
    {"CN", "JP", "KR", "TW", "PH", "MY", "SG", "IN", "PK"}
)

# Phase 0 verified Drop-1 shortlist (Section 1.5; gfs_seamless is dropped from mu ONLY, kept in im_var_old3)
PHASE0_DROP1_BY_REGION5_POLARITY: dict[tuple[str, str], frozenset[str]] = {
    ("US", "HIGHEST"): frozenset({"ncep_aigfs025", "gfs_seamless"}),
    ("US", "LOWEST"): frozenset({"gfs_seamless"}),
    ("EU", "HIGHEST"): frozenset({"ncep_aigfs025"}),
    ("EU", "LOWEST"): frozenset({"ncep_aigfs025", "gfs_seamless"}),
    ("UK", "HIGHEST"): frozenset({"gfs_seamless"}),
    ("UK", "LOWEST"): frozenset({"ncep_aigfs025"}),
    ("ASIA/COASTAL", "HIGHEST"): frozenset(),
    ("ASIA/COASTAL", "LOWEST"): frozenset(
        {"ncep_aigfs025", "gfs_seamless", "jma_gsm", "meteofrance_arpege_world"}
    ),
    ("SOUTH/OTHER", "HIGHEST"): frozenset({"meteofrance_arpege_world"}),
    ("SOUTH/OTHER", "LOWEST"): frozenset(
        {"ncep_aigfs025", "gfs_seamless", "meteofrance_arpege_world"}
    ),
}


def region5_of_station(station: Station) -> Literal["US", "EU", "UK", "ASIA/COASTAL", "SOUTH/OTHER"]:
    """Map ICAO Station into the 5-region Phase 0 audit partition."""
    c = station.country.strip().upper()
    if c == "US":
        return "US"
    if c in {"GB", "UK"}:
        return "UK"
    if region_of_station(station) == "EU":
        return "EU"
    if c in ASIA_COASTAL_COUNTRIES:
        return "ASIA/COASTAL"
    return "SOUTH/OTHER"


def phase0_drop1_models_for(
    station: Station,
    polarity: Polarity,
) -> tuple[frozenset[str], bool]:
    """Return ``(excluded_shadow_models, drop_gfs_mu_only)`` for Phase 0 Drop-1 cleanup.

    Preserves ``meteofrance_arpege_world`` on ``NZWN`` (verified on 5m Jul-Nov OOS: +0.0387C MAE /
    -0.0437 BktLL regression when dropped on NZWN).
    """
    r5 = region5_of_station(station)
    pol = polarity.value.upper()
    drops = PHASE0_DROP1_BY_REGION5_POLARITY.get((r5, pol), frozenset())
    drop_gfs = "gfs_seamless" in drops
    shadow_drops = frozenset(m for m in drops if m != "gfs_seamless")
    if station.icao.strip().upper() == "NZWN":
        shadow_drops = frozenset(m for m in shadow_drops if m != "meteofrance_arpege_world")
    return shadow_drops, drop_gfs


def phase2_d0_excluded_models_for(
    station: Station,
    polarity: Polarity,
) -> frozenset[str]:
    """Return shadow models to exclude under the confirmed Phase 0 D0 allowlist.

    Confirmed allowlist:
    - ``dwd_aicon_global_native``: global HI+LO, EXCEPT ``UK LOWEST``.
    - ``google_weathernext2_ensemble_mean``: STRICTLY ``EU HIGHEST`` and ``UK`` (HI+LO).
    - ``dwd_icon_d2_eps_ensemble_mean``: direct replacement for ``icon_d2`` in ``EU/UK HIGHEST`` (excl. ``EPWA``).
    - ``ecmwf_aifs025_ensemble_mean``: 50/50 blend into ``ecmwf_aifs025_single`` (never duplicated).
    - Rejected Phase 0 models (always excluded): ``meteoswiss_icon_ch2_ensemble_mean``,
      ``ukmo_uk_ensemble_mean_2km``, ``google_weathernext3_ensemble_mean``, ``icon_global``, ``ecmwf_ifs``.
    """
    r5 = region5_of_station(station)
    pol = polarity.value.upper()
    icao = station.icao.strip().upper()
    excluded: set[str] = {
        "meteoswiss_icon_ch2_ensemble_mean",
        "ukmo_uk_ensemble_mean_2km",
        "google_weathernext3_ensemble_mean",
        "icon_global",
        "ecmwf_ifs",
    }
    if r5 == "UK" and pol == "LOWEST":
        excluded.add("dwd_aicon_global_native")
    if not ((r5 == "EU" and pol == "HIGHEST") or r5 == "UK"):
        excluded.add("google_weathernext2_ensemble_mean")
    if not (r5 in {"EU", "UK"} and pol == "HIGHEST" and icao != "EPWA"):
        excluded.add("dwd_icon_d2_eps_ensemble_mean")
    return frozenset(excluded)


def _extract_model_extremes_c(
    ensemble: EnsembleSnapshot,
    day_indices: Sequence[int],
    polarity: Polarity,
) -> dict[str, float]:
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    mhm = meta.get("model_hourly_means_c")
    model_extremes: dict[str, float] = {}
    if isinstance(mhm, dict) and day_indices:
        max_idx = max(day_indices)
        for m_name, series in mhm.items():
            if isinstance(series, list) and len(series) > max_idx:
                day_vals = [float(series[i]) for i in day_indices]
                model_extremes[str(m_name)] = (
                    max(day_vals) if polarity == Polarity.HIGHEST else min(day_vals)
                )
    return model_extremes


def has_weighted_nwp_means(
    ensemble: EnsembleSnapshot,
    day_indices: Sequence[int],
    polarity: Polarity,
) -> bool:
    """Return True when all 3 core NWP models exist in ``model_hourly_means_c``."""
    model_extremes = _extract_model_extremes_c(ensemble, day_indices, polarity)
    return all(m in model_extremes for m in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless"))


def compute_weighted_nwp_mean_and_var(
    *,
    ensemble: EnsembleSnapshot,
    day_indices: Sequence[int],
    polarity: Polarity,
    raw_extremes_c: Sequence[float],
    weights: tuple[float, float, float],
    drop_gfs_mu_only: bool = False,
) -> tuple[float, float, float]:
    """Compute (weighted_mean_c, inter_model_var_c, raw_mean_c) from per-model hourly means.

    Falls back cleanly to equal-weight ensemble member mean/variance when per-model
    hourly means are unavailable in older archived snapshots.
    """
    raw_mean = sum(raw_extremes_c) / len(raw_extremes_c) if raw_extremes_c else 0.0
    raw_var = (
        sum((x - raw_mean) ** 2 for x in raw_extremes_c) / len(raw_extremes_c)
        if raw_extremes_c
        else 0.25
    )

    model_extremes = _extract_model_extremes_c(ensemble, day_indices, polarity)
    e_val = model_extremes.get("ecmwf_ifs025")
    g_val = model_extremes.get("gfs_seamless")
    i_val = model_extremes.get("icon_seamless")

    if e_val is not None and g_val is not None and i_val is not None:
        w_e, w_g, w_i = weights
        if drop_gfs_mu_only:
            w_g = 0.0
        w_sum = w_e + w_g + w_i
        if w_sum > _EPS:
            w_mean = (w_e * e_val + w_g * g_val + w_i * i_val) / w_sum
        else:
            w_mean = (e_val + i_val) / 2.0 if drop_gfs_mu_only else (e_val + g_val + i_val) / 3.0
        eq_m = (e_val + g_val + i_val) / 3.0
        im_var = ((e_val - eq_m) ** 2 + (g_val - eq_m) ** 2 + (i_val - eq_m) ** 2) / 3.0
        return w_mean, im_var, raw_mean

    return raw_mean, raw_var, raw_mean


def _parse_shadow_ts(raw: str) -> datetime | None:
    cleaned = raw.strip().replace(" ", "T")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _extract_series_extremes(
    timestamps: Any,
    model_entries: Any,
    series_key: str,
    *,
    local_date: date,
    station_tz: timezone | ZoneInfo,
    polarity: Polarity,
    min_hours: int,
    alias_map: Mapping[str, str] | None = None,
) -> dict[str, float]:
    if not isinstance(timestamps, list) or not isinstance(model_entries, dict):
        return {}
    day_indices: list[int] = []
    for idx, raw_ts in enumerate(timestamps):
        dt = _parse_shadow_ts(str(raw_ts))
        if dt is not None and dt.astimezone(station_tz).date() == local_date:
            day_indices.append(idx)
    if len(day_indices) < min_hours:
        return {}

    extremes: dict[str, float] = {}
    for m_name, entry in model_entries.items():
        if not isinstance(entry, dict):
            continue
        series = entry.get(series_key)
        if not isinstance(series, list):
            continue
        vals: list[float] = []
        for idx in day_indices:
            if idx < len(series) and series[idx] is not None:
                try:
                    v = float(series[idx])
                    if math.isfinite(v):
                        vals.append(v)
                except (TypeError, ValueError):
                    continue
        if len(vals) >= min_hours:
            target_name = alias_map.get(str(m_name), str(m_name)) if alias_map else str(m_name)
            extremes[target_name] = max(vals) if polarity == Polarity.HIGHEST else min(vals)
    return extremes


def extract_direct_nwp_extremes_c(
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_tz: timezone | ZoneInfo,
    polarity: Polarity,
) -> dict[str, float]:
    """Extract fresh NOAA AWS S3 direct GRIB2 HRRR/NBM local-day extremes from ``metadata['direct_nwp']``.

    Requires either >= 10 local-day hours OR >= 6 hours covering the diurnal peak/trough core window
    (12..17 local for HIGHEST, 02..08 local for LOWEST) so partial-day windows never bias the extreme.
    """
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    dnwp = meta.get("direct_nwp")
    if not isinstance(dnwp, dict):
        return {}

    out: dict[str, float] = {}
    for src_key, target_model in (
        ("hrrr_direct_hourly", "gfs_hrrr"),
        ("nbm_direct_hourly", "ncep_nbm_conus"),
    ):
        entry = dnwp.get(src_key)
        if not isinstance(entry, dict):
            continue
        ts_list = entry.get("hourly_timestamps_utc")
        vals_list = entry.get("hourly_c")
        if not isinstance(ts_list, list) or not isinstance(vals_list, list):
            continue
        day_vals: list[float] = []
        day_hours: set[int] = set()
        for raw_ts, raw_v in zip(ts_list, vals_list):
            dt = _parse_shadow_ts(str(raw_ts))
            if dt is None:
                continue
            loc = dt.astimezone(station_tz)
            if loc.date() != local_date:
                continue
            try:
                fv = float(raw_v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                day_vals.append(fv)
                day_hours.add(loc.hour)
        if not day_vals:
            continue
        core_hours = {13, 14, 15, 16} if polarity == Polarity.HIGHEST else {4, 5, 6, 7}
        has_core = len(day_hours & core_hours) >= 3
        min_req = 10 if polarity == Polarity.HIGHEST else 16
        if has_core and len(day_vals) >= min_req:
            out[target_model] = max(day_vals) if polarity == Polarity.HIGHEST else min(day_vals)
    return out


# Canonical allowlist of metadata["direct_nwp"] sub-keys read by historical bias extraction
# (extract_clean_direct_nwp_slots_c is a strict superset of extract_direct_nwp_extremes_c).
HIST_BIAS_DIRECT_NWP_KEYS: frozenset[str] = frozenset(
    {
        "nws_gridpoints_hourly",
        "national_local_hourly",
        "hrrr_direct_hourly",
        "nbm_direct_hourly",
        "ecmwf_aifs_direct_hourly",
        "nws_wfo_minmax",
    }
)


def extract_clean_direct_nwp_slots_c(
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_tz: timezone | ZoneInfo,
    polarity: Polarity,
) -> dict[str, float]:
    """Extract independent ``metadata['direct_nwp']`` sources into dedicated never-colliding model slots.

    Unlike ``extract_direct_nwp_extremes_c`` (which overwrites ``gfs_hrrr`` / ``ncep_nbm_conus``),
    each source receives its own key (``dnwp_nws_gridpoints``, ``dnwp_nws_wfo``, ``dnwp_national_local``,
    ``dnwp_ecmwf_aifs``, ``dnwp_hrrr``, ``dnwp_nbm``) so per-model EWMA bias is never contaminated.
    """
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    dnwp = meta.get("direct_nwp")
    if not isinstance(dnwp, dict):
        return {}

    def _extract_series(entry: Any, *, min_req_high: int = 10, min_req_low: int = 16) -> float | None:
        if not isinstance(entry, dict):
            return None
        ts_list = entry.get("hourly_timestamps_utc")
        vals_list = entry.get("hourly_c")
        if not isinstance(ts_list, list) or not isinstance(vals_list, list):
            return None
        day_vals: list[float] = []
        day_hours: set[int] = set()
        for raw_ts, raw_v in zip(ts_list, vals_list):
            dt = _parse_shadow_ts(str(raw_ts))
            if dt is None:
                continue
            loc = dt.astimezone(station_tz)
            if loc.date() != local_date:
                continue
            try:
                fv = float(raw_v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                day_vals.append(fv)
                day_hours.add(loc.hour)
        if not day_vals:
            return None
        core_hours = {13, 14, 15, 16} if polarity == Polarity.HIGHEST else {4, 5, 6, 7}
        has_core = len(day_hours & core_hours) >= 3
        min_req = min_req_high if polarity == Polarity.HIGHEST else min_req_low
        if has_core and len(day_vals) >= min_req:
            return max(day_vals) if polarity == Polarity.HIGHEST else min(day_vals)
        return None

    out: dict[str, float] = {}
    for src_key, slot_key in (
        ("nws_gridpoints_hourly", "dnwp_nws_gridpoints"),
        ("national_local_hourly", "dnwp_national_local"),
        ("hrrr_direct_hourly", "dnwp_hrrr"),
        ("nbm_direct_hourly", "dnwp_nbm"),
    ):
        val = _extract_series(dnwp.get(src_key))
        if val is not None:
            out[slot_key] = val

    # ECMWF AIFS direct uses 6-hourly steps (4 steps/day) -> allow >= 3 points covering local day
    aifs_entry = dnwp.get("ecmwf_aifs_direct_hourly")
    if isinstance(aifs_entry, dict):
        ts_list = aifs_entry.get("hourly_timestamps_utc")
        vals_list = aifs_entry.get("hourly_c")
        if isinstance(ts_list, list) and isinstance(vals_list, list):
            day_vals = []
            for raw_ts, raw_v in zip(ts_list, vals_list):
                dt = _parse_shadow_ts(str(raw_ts))
                if dt is not None and dt.astimezone(station_tz).date() == local_date:
                    try:
                        fv = float(raw_v)
                        if math.isfinite(fv):
                            day_vals.append(fv)
                    except (TypeError, ValueError):
                        pass
            if len(day_vals) >= 4:
                out["dnwp_ecmwf_aifs"] = max(day_vals) if polarity == Polarity.HIGHEST else min(day_vals)

    wfo = dnwp.get("nws_wfo_minmax")
    if isinstance(wfo, dict):
        fld = "max_c_by_date" if polarity == Polarity.HIGHEST else "min_c_by_date"
        by_date = wfo.get(fld)
        if isinstance(by_date, dict):
            raw_v = by_date.get(local_date.isoformat())
            if raw_v is not None:
                try:
                    fv = float(raw_v)
                    if math.isfinite(fv):
                        out["dnwp_nws_wfo"] = fv
                except (TypeError, ValueError):
                    pass

    return out


def extract_taf_shadow_slot_c(
    ensemble: EnsembleSnapshot,
    local_date: date,
    polarity: Polarity,
) -> tuple[str, float] | None:
    """Extract strictly local-date-matched TAF TX/TN value as ``('mos:taf_high_c'|'mos:taf_low_c', val_c)``."""
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    by_date = meta.get("mos_anchors_by_date")
    if not isinstance(by_date, dict):
        return None
    day_meta = by_date.get(local_date.isoformat())
    if not isinstance(day_meta, dict):
        return None
    key = "taf_high_c" if polarity == Polarity.HIGHEST else "taf_low_c"
    raw_v = day_meta.get(key)
    if raw_v is None:
        return None
    try:
        fv = float(raw_v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return f"mos:{key}", fv


def extract_shadow_model_extremes_c(
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_timezone: str,
    polarity: Polarity,
    *,
    min_hours: int = 12,
    use_v4_6_aligned_calibration: bool = False,
    use_direct_nwp_override: bool = False,
    use_clean_direct_nwp_slots: bool = False,
    exclude_models: Sequence[str] | frozenset[str] | set[str] | None = None,
    enable_ncep_aigefs025_slot: bool = False,
    drop_nbm_when_dnwp_present: bool = False,
    replace_icon_d2_with_d2_eps: bool = False,
    blend_aifs_ens_with_single: bool = False,
) -> dict[str, float]:
    """Extract per-model local-date extremes from ``ensemble.metadata['shadow_models']``."""
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    shadow = meta.get("shadow_models")
    try:
        station_tz: timezone | ZoneInfo = ZoneInfo(station_timezone)
    except Exception:
        station_tz = timezone.utc

    out: dict[str, float] = {}
    aifs_blended_from_ens = False
    if isinstance(shadow, dict):
        out = _extract_series_extremes(
            shadow.get("highres_timestamps_utc"),
            shadow.get("highres"),
            "hourly_c",
            local_date=local_date,
            station_tz=station_tz,
            polarity=polarity,
            min_hours=min_hours,
        )
        alias = (
            {"ecmwf_aifs025": "ecmwf_aifs025_single"}
            if use_v4_6_aligned_calibration
            else {"ecmwf_aifs025": "ecmwf_aifs025_single", "ncep_aigefs025": "ncep_aigfs025"}
        )
        ens_extremes = _extract_series_extremes(
            shadow.get("ensemble_timestamps_utc"),
            shadow.get("ensembles"),
            "hourly_mean_c",
            local_date=local_date,
            station_tz=station_tz,
            polarity=polarity,
            min_hours=min_hours,
            alias_map=alias,
        )
        for k, v in ens_extremes.items():
            if use_v4_6_aligned_calibration and k == "ecmwf_aifs025_single" and k in out:
                # Blend 51-member AIFS ensemble mean (lower variance/MAE) 50/50 with deterministic single run
                out[k] = 0.5 * out[k] + 0.5 * v
                aifs_blended_from_ens = True
            elif k == "ncep_aigefs025" and use_v4_6_aligned_calibration:
                if enable_ncep_aigefs025_slot:
                    out["ncep_aigefs025"] = v
            else:
                out.setdefault(k, v)

    if use_direct_nwp_override:
        direct_ext = extract_direct_nwp_extremes_c(
            ensemble=ensemble,
            local_date=local_date,
            station_tz=station_tz,
            polarity=polarity,
        )
        for k, v in direct_ext.items():
            out[k] = v

    if use_clean_direct_nwp_slots:
        clean_slots = extract_clean_direct_nwp_slots_c(
            ensemble=ensemble,
            local_date=local_date,
            station_tz=station_tz,
            polarity=polarity,
        )
        for k, v in clean_slots.items():
            out[k] = v
    if blend_aifs_ens_with_single and "ecmwf_aifs025_ensemble_mean" in out:
        aifs_ens_val = out.pop("ecmwf_aifs025_ensemble_mean")
        if "ecmwf_aifs025_single" in out:
            if not aifs_blended_from_ens:
                out["ecmwf_aifs025_single"] = 0.5 * out["ecmwf_aifs025_single"] + 0.5 * aifs_ens_val
        else:
            out["ecmwf_aifs025_single"] = aifs_ens_val
    if drop_nbm_when_dnwp_present and "dnwp_nbm" in out:
        out.pop("ncep_nbm_conus", None)
    if exclude_models:
        for k in tuple(exclude_models):
            out.pop(k, None)
    if replace_icon_d2_with_d2_eps and "dwd_icon_d2_eps_ensemble_mean" in out:
        out.pop("icon_d2", None)
    return out


def _weighted_shadow_family_mean(
    extremes: Mapping[str, float],
    models: Sequence[str],
    weights_map: Mapping[str, float],
) -> float | None:
    num = 0.0
    den = 0.0
    for m_name in models:
        val = extremes.get(m_name)
        if val is None:
            continue
        w = max(0.05, float(weights_map.get(m_name, 0.30)))
        num += w * val
        den += w
    return (num / den) if den > _EPS else None


def extract_phys_ai_family_means(
    *,
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_timezone: str,
    day_indices: Sequence[int],
    polarity: Polarity,
    raw_extremes_c: Sequence[float],
    nwp_weights: tuple[float, float, float],
    model_weights: Mapping[str, float] | None = None,
    extra_highres_models: Sequence[str] = (),
    use_v4_6_aligned_calibration: bool = False,
    use_direct_nwp_override: bool = False,
    exclude_models: Sequence[str] | frozenset[str] | set[str] | None = None,
    enable_v4_6_3_shadow_models: bool = False,
    drop_gfs_mu_only: bool = False,
    enable_ncep_aigefs025_slot: bool = False,
    drop_nbm_when_dnwp_present: bool = False,
    replace_icon_d2_with_d2_eps: bool = False,
    blend_aifs_ens_with_single: bool = False,
) -> tuple[float, float | None, float | None, float, float]:
    """Return ``(mu_old3, mu_highres, mu_ai, im_var_old3, raw_mean)`` for one Station-date."""
    mu_old3, im_var, raw_mean = compute_weighted_nwp_mean_and_var(
        ensemble=ensemble,
        day_indices=day_indices,
        polarity=polarity,
        raw_extremes_c=raw_extremes_c,
        weights=nwp_weights,
        drop_gfs_mu_only=drop_gfs_mu_only,
    )
    shadow_extremes = extract_shadow_model_extremes_c(
        ensemble=ensemble,
        local_date=local_date,
        station_timezone=station_timezone,
        polarity=polarity,
        use_v4_6_aligned_calibration=use_v4_6_aligned_calibration,
        use_direct_nwp_override=use_direct_nwp_override,
        exclude_models=exclude_models,
        enable_ncep_aigefs025_slot=enable_ncep_aigefs025_slot,
        drop_nbm_when_dnwp_present=drop_nbm_when_dnwp_present,
        replace_icon_d2_with_d2_eps=replace_icon_d2_with_d2_eps,
        blend_aifs_ens_with_single=blend_aifs_ens_with_single,
    )
    if not shadow_extremes:
        return mu_old3, None, None, im_var, raw_mean

    w_map = model_weights if model_weights is not None else DEFAULT_SHADOW_MODEL_WEIGHTS
    base_hr = (*HIGHRES_SHADOW_MODELS, *V4_6_3_HIGHRES_SHADOW_MODELS) if enable_v4_6_3_shadow_models else HIGHRES_SHADOW_MODELS
    hr_pool = (*base_hr, *extra_highres_models) if extra_highres_models else base_hr
    ai_pool = (*AI_SHADOW_MODELS, *V4_6_3_AI_SHADOW_MODELS) if enable_v4_6_3_shadow_models else AI_SHADOW_MODELS
    if enable_ncep_aigefs025_slot:
        ai_pool = (*ai_pool, "ncep_aigefs025")
    mu_hr = _weighted_shadow_family_mean(shadow_extremes, hr_pool, w_map)
    mu_ai = _weighted_shadow_family_mean(shadow_extremes, ai_pool, w_map)
    return mu_old3, mu_hr, mu_ai, im_var, raw_mean


def compute_phys_ai_mean_and_var(
    *,
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_timezone: str,
    day_indices: Sequence[int],
    polarity: Polarity,
    raw_extremes_c: Sequence[float],
    nwp_weights: tuple[float, float, float],
    family_weights: tuple[float, float, float],
    model_weights: Mapping[str, float] | None = None,
    extra_highres_models: Sequence[str] = (),
    use_v4_6_aligned_calibration: bool = False,
    use_direct_nwp_override: bool = False,
    exclude_models: Sequence[str] | frozenset[str] | set[str] | None = None,
    enable_v4_6_3_shadow_models: bool = False,
    drop_gfs_mu_only: bool = False,
    enable_ncep_aigefs025_slot: bool = False,
    drop_nbm_when_dnwp_present: bool = False,
    replace_icon_d2_with_d2_eps: bool = False,
    blend_aifs_ens_with_single: bool = False,
) -> tuple[float, float, float, bool]:
    """Compute ``(blended_mean_c, im_var_c, raw_mean_c, shadow_active)`` combining Old3 + HighRes + AI."""
    mu_old3, mu_hr, mu_ai, im_var, raw_mean = extract_phys_ai_family_means(
        ensemble=ensemble,
        local_date=local_date,
        station_timezone=station_timezone,
        day_indices=day_indices,
        polarity=polarity,
        raw_extremes_c=raw_extremes_c,
        nwp_weights=nwp_weights,
        model_weights=model_weights,
        extra_highres_models=extra_highres_models,
        use_v4_6_aligned_calibration=use_v4_6_aligned_calibration,
        use_direct_nwp_override=use_direct_nwp_override,
        exclude_models=exclude_models,
        enable_v4_6_3_shadow_models=enable_v4_6_3_shadow_models,
        drop_gfs_mu_only=drop_gfs_mu_only,
        enable_ncep_aigefs025_slot=enable_ncep_aigefs025_slot,
        drop_nbm_when_dnwp_present=drop_nbm_when_dnwp_present,
        replace_icon_d2_with_d2_eps=replace_icon_d2_with_d2_eps,
        blend_aifs_ens_with_single=blend_aifs_ens_with_single,
    )
    if mu_hr is None and mu_ai is None:
        return mu_old3, im_var, raw_mean, False

    w_old3, w_hr, w_ai = family_weights
    terms: list[tuple[float, float]] = [(mu_old3, max(0.0, float(w_old3)))]
    if mu_hr is not None:
        terms.append((mu_hr, max(0.0, float(w_hr))))
    if mu_ai is not None:
        terms.append((mu_ai, max(0.0, float(w_ai))))

    w_tot = sum(w for _, w in terms)
    if w_tot <= _EPS:
        return mu_old3, im_var, raw_mean, False
    blended = sum(v * w for v, w in terms) / w_tot
    return blended, im_var, raw_mean, True


def _get_family_obs_value(
    obs: Any,
    field_name: str,
    fallback_fields: tuple[str, ...] = (),
) -> float | None:
    val = getattr(obs, field_name, None)
    if val is None:
        for fb in fallback_fields:
            val = getattr(obs, fb, None)
            if val is not None:
                break
    return float(val) if val is not None else None


def _ewma_family_bias(
    valid_station_obs: Sequence[Any],
    valid_global_obs: Sequence[Any],
    *,
    field_name: str,
    event_local_date: date,
    half_life_days: float,
    shrinkage_days: float,
    use_robust_t_location: bool = False,
    location_nu: float = 6.0,
    use_n_eff: bool = False,
    fallback_fields: tuple[str, ...] = (),
) -> float:
    hl = max(1.0, float(half_life_days))
    g_errs: list[float] = []
    for o in valid_global_obs:
        val = _get_family_obs_value(o, field_name, fallback_fields)
        if val is not None:
            g_errs.append(float(o.observed_extreme_c) - val)
    if len(g_errs) >= 5:
        med_g = float(np.median(g_errs))
        prior_b = ((len(g_errs) / (len(g_errs) + 10.0)) * med_g) if use_n_eff else med_g
    else:
        prior_b = 0.0

    weights: list[float] = []
    errs: list[float] = []
    for o in valid_station_obs:
        val = _get_family_obs_value(o, field_name, fallback_fields)
        if val is None:
            continue
        age = (event_local_date - o.local_date).days
        if age <= 0:
            continue
        weights.append(0.5 ** ((age - 1) / hl))
        errs.append(float(o.observed_extreme_c) - val)

    if not errs:
        return prior_b
    w_sum = sum(weights)
    if w_sum <= _EPS:
        return prior_b
    shrk = max(0.5, float(shrinkage_days))
    if use_robust_t_location:
        raw_b = solve_weighted_t_mle_location(errs, weights, nu=location_nu)
    else:
        raw_b = sum(w * e for w, e in zip(weights, errs)) / w_sum
    eff = (w_sum * w_sum) / max(sum(w * w for w in weights), _EPS) if use_n_eff else w_sum
    return (eff * raw_b + shrk * prior_b) / (eff + shrk)


def compute_debiased_family_var(
    *,
    mu_old3: float,
    mu_hr: float | None,
    mu_ai: float | None,
    recent_bias_obs: Sequence[Any],
    global_bias_obs: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    window_days: int = 60,
    half_life_days: float = 14.0,
    shrinkage_days: float = 7.0,
    strict_temporal: bool = False,
) -> float | None:
    """Compute leak-free variance across debiased (Old3, HighRes, AI) family means.

    Returns ``None`` when fewer than 2 families are available so callers cleanly fall back
    to the 2-parameter Old3 heteroscedastic variance without under-dispersing.
    """
    if mu_hr is None and mu_ai is None:
        return None
    s_valid = _filter_valid_bias_obs(
        recent_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="family_bias_observation",
        dedupe_by_date=True,
    )
    g_valid = _filter_valid_bias_obs(
        global_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="global_family_bias_observation",
        dedupe_by_date=False,
    )

    b_old3 = _ewma_family_bias(
        s_valid, g_valid, field_name="old3_extreme_c",
        event_local_date=event_local_date, half_life_days=half_life_days, shrinkage_days=shrinkage_days,
    )
    vals: list[float] = [float(mu_old3) + b_old3]
    if mu_hr is not None:
        b_hr = _ewma_family_bias(
            s_valid, g_valid, field_name="highres_extreme_c",
            event_local_date=event_local_date, half_life_days=half_life_days, shrinkage_days=shrinkage_days,
        )
        vals.append(float(mu_hr) + b_hr)
    if mu_ai is not None:
        b_ai = _ewma_family_bias(
            s_valid, g_valid, field_name="ai_extreme_c",
            event_local_date=event_local_date, half_life_days=half_life_days, shrinkage_days=shrinkage_days,
        )
        vals.append(float(mu_ai) + b_ai)

    if len(vals) < 2:
        return None
    mean_v = sum(vals) / len(vals)
    var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
    return max(0.0, min(16.0, float(var_v)))


def compute_debiased_family_details(
    *,
    mu_old3: float,
    mu_hr: float | None,
    mu_ai: float | None,
    family_weights: tuple[float, float, float],
    recent_bias_obs: Sequence[Any],
    global_bias_obs: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    window_days: int = 60,
    half_life_days: float = 10.0,
    shrinkage_days: float = 6.0,
    strict_temporal: bool = False,
    use_robust_t_location: bool = True,
    location_nu: float = 6.0,
) -> tuple[float, float | None, float, float, float | None, float | None]:
    """Debias Old3, HighRes, and AI families separately; return ``(debiased_mean, fam_var, eff_bias, b_old3, b_hr, b_ai)``."""
    s_valid = _filter_valid_bias_obs(
        recent_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="family_bias_observation",
        dedupe_by_date=True,
    )
    g_valid = _filter_valid_bias_obs(
        global_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="global_family_bias_observation",
        dedupe_by_date=False,
    )

    b_old3 = _ewma_family_bias(
        s_valid,
        g_valid,
        field_name="old3_extreme_c",
        event_local_date=event_local_date,
        half_life_days=half_life_days,
        shrinkage_days=shrinkage_days,
        use_robust_t_location=use_robust_t_location,
        location_nu=location_nu,
        use_n_eff=True,
        fallback_fields=("raw_forecast_extreme_c", "forecast_extreme_c"),
    )
    d_old3 = float(mu_old3) + b_old3
    w_old3, w_hr, w_ai = family_weights
    raw_terms: list[tuple[float, float]] = [(float(mu_old3), max(0.0, float(w_old3)))]
    deb_terms: list[tuple[float, float]] = [(d_old3, max(0.0, float(w_old3)))]
    fam_vals: list[float] = [d_old3]
    b_hr: float | None = None
    b_ai: float | None = None

    if mu_hr is not None:
        b_hr = _ewma_family_bias(
            s_valid,
            g_valid,
            field_name="highres_extreme_c",
            event_local_date=event_local_date,
            half_life_days=half_life_days,
            shrinkage_days=shrinkage_days,
            use_robust_t_location=use_robust_t_location,
            location_nu=location_nu,
            use_n_eff=True,
        )
        d_hr = float(mu_hr) + b_hr
        raw_terms.append((float(mu_hr), max(0.0, float(w_hr))))
        deb_terms.append((d_hr, max(0.0, float(w_hr))))
        fam_vals.append(d_hr)

    if mu_ai is not None:
        b_ai = _ewma_family_bias(
            s_valid,
            g_valid,
            field_name="ai_extreme_c",
            event_local_date=event_local_date,
            half_life_days=half_life_days,
            shrinkage_days=shrinkage_days,
            use_robust_t_location=use_robust_t_location,
            location_nu=location_nu,
            use_n_eff=True,
        )
        d_ai = float(mu_ai) + b_ai
        raw_terms.append((float(mu_ai), max(0.0, float(w_ai))))
        deb_terms.append((d_ai, max(0.0, float(w_ai))))
        fam_vals.append(d_ai)

    w_tot = sum(w for _, w in deb_terms)
    if w_tot <= _EPS:
        debiased_mean = d_old3
        raw_blended = float(mu_old3)
    else:
        debiased_mean = sum(v * w for v, w in deb_terms) / w_tot
        raw_blended = sum(v * w for v, w in raw_terms) / w_tot

    if len(fam_vals) < 2:
        fam_var: float | None = None
    else:
        mean_v = sum(fam_vals) / len(fam_vals)
        var_v = sum((v - mean_v) ** 2 for v in fam_vals) / len(fam_vals)
        fam_var = max(0.0, min(16.0, float(var_v)))
    return debiased_mean, fam_var, (debiased_mean - raw_blended), b_old3, b_hr, b_ai


@dataclass(frozen=True)
class PerModelDebiasResult:
    """Result of v4.3/v4.4 per-model EWMA debiasing with clean convective HighRes and MOS separation."""

    debiased_mean_c: float
    fam_var: float | None
    effective_bias_c: float
    old3_bias_c: float
    hr_bias_c: float | None
    ai_bias_c: float | None
    debiased_old3_c: float
    debiased_hr_c: float | None
    debiased_ai_c: float | None
    debiased_syn_c: float | None = None
    debiased_mos_c: float | None = None
    mos_bias_c: float | None = None
    model_biases_c: dict[str, float] | None = None


def compute_horizon_adjusted_family_weights(
    base_weights: Sequence[float],
    hours_to_peak: float | None,
    *,
    has_mos: bool = False,
) -> tuple[float, ...]:
    """Shift family weight smoothly toward fresh mesoscale HighRes + MOS as lead time drops below 24h."""
    raw = [max(0.0, float(x)) for x in base_weights[:4]]
    if len(raw) < 3:
        raw = [0.50, 0.25, 0.25]
    tot0 = sum(raw)
    norm = [x / tot0 for x in raw] if tot0 > _EPS else ([0.40, 0.25, 0.25, 0.10] if len(raw) == 4 else [0.50, 0.25, 0.25])
    if hours_to_peak is None or float(hours_to_peak) >= 24.0:
        return tuple(norm)

    urgency = max(0.0, min(1.0, (24.0 - float(hours_to_peak)) / 18.0))
    w_old3 = norm[0]
    w_hr = norm[1]
    w_ai = norm[2]
    has_4th = len(norm) >= 4
    w_mos = norm[3] if has_4th else 0.0

    hr_boost = 0.12 * urgency
    mos_boost = 0.08 * urgency if (has_4th and has_mos) else 0.0
    total_boost = hr_boost + mos_boost
    slow_sum = w_old3 + w_ai
    if slow_sum > _EPS:
        scale_slow = max(0.25, (slow_sum - total_boost) / slow_sum)
        w_old3_new = max(0.02, w_old3 * scale_slow)
        w_ai_new = max(0.02, w_ai * scale_slow)
    else:
        w_old3_new = w_old3
        w_ai_new = w_ai
    w_hr_new = w_hr + hr_boost
    if has_4th:
        w_mos_new = w_mos + mos_boost
        adj = [w_old3_new, w_hr_new, w_ai_new, w_mos_new]
    else:
        adj = [w_old3_new, w_hr_new, w_ai_new]
    adj_sum = sum(adj)
    return tuple(x / adj_sum for x in adj)


def _ewma_shadow_model_bias(
    station_valid: Sequence[Any],
    global_valid: Sequence[Any],
    *,
    model_name: str,
    event_local_date: date,
    half_life_days: float,
    shrinkage_days: float,
    use_robust_t_location: bool = True,
    location_nu: float = 6.0,
    precomputed_prior_bias: float | None = None,
) -> float:
    """Compute per-model EWMA station bias from ``obs.shadow_extremes_c[model_name]``."""
    hl = max(1.0, float(half_life_days))
    if precomputed_prior_bias is not None:
        prior_bias = precomputed_prior_bias
    else:
        g_errs: list[float] = []
        for obs in global_valid:
            sm = obs.shadow_extremes_c if hasattr(obs, "shadow_extremes_c") else None
            if sm is None or not isinstance(sm, dict):
                continue
            val = sm.get(model_name)
            if val is None:
                continue
            fval = float(val)
            if not math.isfinite(fval):
                continue
            g_errs.append(float(obs.observed_extreme_c) - fval)
        prior_bias = sorted(g_errs)[len(g_errs) // 2] if len(g_errs) >= 5 else 0.0

    s_errs: list[float] = []
    s_w: list[float] = []
    for obs in station_valid:
        sm = obs.shadow_extremes_c if hasattr(obs, "shadow_extremes_c") else None
        if sm is None or not isinstance(sm, dict):
            continue
        val = sm.get(model_name)
        if val is None:
            continue
        fval = float(val)
        if not math.isfinite(fval):
            continue
        age = (event_local_date - obs.local_date).days
        s_errs.append(float(obs.observed_extreme_c) - fval)
        s_w.append(0.5 ** ((age - 1) / hl))
    if not s_errs:
        return prior_bias
    w_sum = sum(s_w)
    if use_robust_t_location and len(s_errs) >= 3:
        raw_b = solve_weighted_t_mle_location(s_errs, s_w, nu=location_nu)
    else:
        raw_b = sum(w * e for w, e in zip(s_w, s_errs)) / max(w_sum, _EPS)
    n_eff = (w_sum * w_sum) / max(sum(w * w for w in s_w), _EPS)
    return (n_eff * raw_b + shrinkage_days * prior_bias) / (n_eff + shrinkage_days)


_GLOBAL_PM_CACHE: dict[tuple[int, date, int], tuple[Sequence[Any], datetime | None, list[Any], dict[str, float], float]] = {}
_GLOBAL_SCALE_CACHE: dict[tuple[int, date, int, float, float, str], tuple[Sequence[Any], datetime | None, float]] = {}


def _max_obs_utc(obs_list: Sequence[Any]) -> datetime | None:
    max_ts: datetime | None = None
    for obs in obs_list:
        ts = obs.observed_at_utc
        if ts is None:
            continue
        u = ts if ts.tzinfo is timezone.utc else (
            ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        )
        if max_ts is None or u > max_ts:
            max_ts = u
    return max_ts


def _get_cached_global_pm_priors(
    global_bias_obs: Sequence[Any],
    *,
    event_local_date: date,
    decision_time: datetime,
    window_days: int,
    strict_temporal: bool,
) -> tuple[list[Any], dict[str, float], float]:
    """Compute (g_valid, shadow_model_prior_biases, old3_prior_bias) with O(1) identity-safe caching."""
    dec_utc = decision_time if decision_time.tzinfo is timezone.utc else (
        decision_time.replace(tzinfo=timezone.utc) if decision_time.tzinfo is None else decision_time.astimezone(timezone.utc)
    )
    ck = (id(global_bias_obs), event_local_date, int(window_days))
    with _CACHE_LOCK:
        cached = _GLOBAL_PM_CACHE.get(ck)
    if cached is not None and cached[0] is global_bias_obs:
        max_ts = cached[1]
        if max_ts is None or max_ts < dec_utc:
            return cached[2], cached[3], cached[4]

    g_valid = _filter_valid_bias_obs(
        global_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="global_per_model_bias_observation",
        dedupe_by_date=False,
    )
    # Single pass over g_valid for all shadow models + old3 prior
    errs_by_model: dict[str, list[float]] = {}
    old3_g_errs: list[float] = []
    for obs in g_valid:
        y = float(obs.observed_extreme_c)
        o3_val = _get_family_obs_value(obs, "old3_extreme_c")
        if o3_val is not None:
            old3_g_errs.append(y - o3_val)
        sm = obs.shadow_extremes_c if hasattr(obs, "shadow_extremes_c") else None
        if isinstance(sm, dict):
            for mk, raw_v in sm.items():
                if raw_v is None:
                    continue
                fv = float(raw_v)
                if math.isfinite(fv):
                    errs_by_model.setdefault(str(mk), []).append(y - fv)

    prior_by_model: dict[str, float] = {}
    for mk, vals in errs_by_model.items():
        if len(vals) >= 5:
            vals.sort()
            prior_by_model[mk] = vals[len(vals) // 2]
        else:
            prior_by_model[mk] = 0.0

    if len(old3_g_errs) >= 5:
        med_g = float(np.median(old3_g_errs))
        old3_prior = (len(old3_g_errs) / (len(old3_g_errs) + 10.0)) * med_g
    else:
        old3_prior = 0.0

    max_ts_all = _max_obs_utc(global_bias_obs)
    if max_ts_all is None or max_ts_all < dec_utc:
        with _CACHE_LOCK:
            if len(_GLOBAL_PM_CACHE) >= 48:
                _GLOBAL_PM_CACHE.clear()
            _GLOBAL_PM_CACHE[ck] = (global_bias_obs, max_ts_all, g_valid, prior_by_model, old3_prior)
    return g_valid, prior_by_model, old3_prior


def compute_debiased_per_model_details(
    *,
    mu_old3: float,
    shadow_extremes: Mapping[str, float],
    family_weights: Sequence[float],
    model_weights: Mapping[str, float] | None,
    recent_bias_obs: Sequence[Any],
    global_bias_obs: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    window_days: int = 60,
    half_life_days: float = 10.0,
    shrinkage_days: float = 6.0,
    strict_temporal: bool = False,
    use_robust_t_location: bool = True,
    location_nu: float = 6.0,
    extra_highres_models: Sequence[str] = (),
    skip_synoptic_fallback: bool = False,
    use_clean_direct_nwp_slots: bool = False,
    enable_v4_6_3_shadow_models: bool = False,
    enable_ncep_aigefs025_slot: bool = False,
) -> PerModelDebiasResult:
    """Debias each physical/AI model independently before clean family aggregation.

    - Convective HighRes (1.3-3km) is strictly isolated from statistical MOS (``ncep_nbm_conus``)
      and coarser 10-55km synoptic models (``arpege_europe``, ``ukmo_10km``, ``jma_gsm``).
    - Coarser synoptic shadow models only act as a half-weight fallback when zero convective
      models cover the station.
    """
    s_valid = _filter_valid_bias_obs(
        recent_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="per_model_bias_observation",
        dedupe_by_date=True,
    )
    g_valid, prior_by_model, old3_prior_b = _get_cached_global_pm_priors(
        global_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
    )
    w_map = model_weights if model_weights is not None else DEFAULT_SHADOW_MODEL_WEIGHTS
    w_old3 = float(family_weights[0])
    w_hr = float(family_weights[1])
    w_ai = float(family_weights[2])
    w_mos = float(family_weights[3]) if len(family_weights) >= 4 else 0.0

    # Fast exact old3 bias using cached old3_prior_b
    hl_o3 = max(1.0, float(half_life_days))
    w_o3_list: list[float] = []
    e_o3_list: list[float] = []
    for o in s_valid:
        val_o3 = _get_family_obs_value(o, "old3_extreme_c")
        if val_o3 is None:
            continue
        age_o3 = (event_local_date - o.local_date).days
        if age_o3 <= 0:
            continue
        w_o3_list.append(0.5 ** ((age_o3 - 1) / hl_o3))
        e_o3_list.append(float(o.observed_extreme_c) - val_o3)
    if not e_o3_list:
        b_old3 = old3_prior_b
    else:
        w_sum_o3 = sum(w_o3_list)
        if w_sum_o3 <= _EPS:
            b_old3 = old3_prior_b
        else:
            shrk_o3 = max(0.5, float(shrinkage_days))
            if use_robust_t_location:
                raw_b_o3 = solve_weighted_t_mle_location(e_o3_list, w_o3_list, nu=location_nu)
            else:
                raw_b_o3 = sum(w * e for w, e in zip(w_o3_list, e_o3_list)) / w_sum_o3
            eff_o3 = (w_sum_o3 * w_sum_o3) / max(sum(w * w for w in w_o3_list), _EPS)
            b_old3 = (eff_o3 * raw_b_o3 + shrk_o3 * old3_prior_b) / (eff_o3 + shrk_o3)
    d_old3 = float(mu_old3) + b_old3

    model_biases_c: dict[str, float] = {}

    def _agg_pool(pool_models: Sequence[str]) -> tuple[float | None, float | None, float | None]:
        raw_num = 0.0
        deb_num = 0.0
        den = 0.0
        for m_name in pool_models:
            val = shadow_extremes.get(m_name)
            if val is None or not math.isfinite(float(val)):
                continue
            w = max(0.05, float(w_map.get(m_name, 0.30)))
            b_m = _ewma_shadow_model_bias(
                s_valid,
                g_valid,
                model_name=m_name,
                event_local_date=event_local_date,
                half_life_days=half_life_days,
                shrinkage_days=shrinkage_days,
                use_robust_t_location=use_robust_t_location,
                location_nu=location_nu,
                precomputed_prior_bias=prior_by_model.get(str(m_name), 0.0),
            )
            model_biases_c[str(m_name)] = b_m
            fval = float(val)
            raw_num += w * fval
            deb_num += w * (fval + b_m)
            den += w
        if den <= _EPS:
            return None, None, None
        raw_m = raw_num / den
        deb_m = deb_num / den
        return raw_m, deb_m, (deb_m - raw_m)

    seen_hr: set[str] = set()
    hr_pool: list[str] = []
    conv_hr = (
        (*CONVECTIVE_HIGHRES_MODELS, *V4_6_3_HIGHRES_SHADOW_MODELS)
        if enable_v4_6_3_shadow_models
        else CONVECTIVE_HIGHRES_MODELS
    )
    hr_sources = (
        (*conv_hr, *CLEAN_DNWP_HIGHRES_MODELS, *extra_highres_models)
        if use_clean_direct_nwp_slots
        else (*conv_hr, *extra_highres_models)
    )
    for m_name in hr_sources:
        if m_name not in seen_hr:
            seen_hr.add(m_name)
            hr_pool.append(m_name)
    raw_hr, d_hr, b_hr = _agg_pool(hr_pool)
    base_ai = (*AI_SHADOW_MODELS, *V4_6_3_AI_SHADOW_MODELS) if enable_v4_6_3_shadow_models else AI_SHADOW_MODELS
    if enable_ncep_aigefs025_slot:
        base_ai = (*base_ai, "ncep_aigefs025")
    ai_pool = (*base_ai, *CLEAN_DNWP_AI_MODELS) if use_clean_direct_nwp_slots else base_ai
    raw_ai, d_ai, b_ai = _agg_pool(ai_pool)
    raw_mos: float | None = None
    d_mos: float | None = None
    b_mos: float | None = None
    if w_mos > _EPS:
        mos_pool = (*MOS_SHADOW_MODELS, *CLEAN_DNWP_MOS_MODELS) if use_clean_direct_nwp_slots else MOS_SHADOW_MODELS
        raw_mos, d_mos, b_mos = _agg_pool(mos_pool)
    raw_syn: float | None = None
    d_syn: float | None = None
    b_syn: float | None = None
    if d_hr is None and d_mos is None and not (skip_synoptic_fallback and d_ai is not None):
        syn_pool = tuple(m for m in SYNOPTIC_SHADOW_MODELS if m not in seen_hr)
        raw_syn, d_syn, b_syn = _agg_pool(syn_pool)

    # Protect against coarse-grid terrain outliers in Old3 (e.g., Alpine/coastal cells like LIMC)
    # when both HighRes and AI agree closely against an extreme Old3 excursion.
    eff_w_old3 = max(0.0, float(w_old3))
    if d_hr is not None and d_ai is not None:
        hr_ai_gap = abs(d_hr - d_ai)
        hr_ai_mid = 0.5 * (d_hr + d_ai)
        old3_gap = abs(d_old3 - hr_ai_mid)
        if hr_ai_gap <= 1.5 and old3_gap > 2.2:
            eff_w_old3 *= max(0.15, (2.2 / old3_gap) ** 2)

    raw_terms: list[tuple[float, float]] = [(float(mu_old3), eff_w_old3)]
    deb_terms: list[tuple[float, float]] = [(d_old3, eff_w_old3)]
    fam_vals: list[float] = []
    if d_hr is not None and raw_hr is not None:
        raw_terms.append((raw_hr, max(0.0, float(w_hr))))
        deb_terms.append((d_hr, max(0.0, float(w_hr))))
        fam_vals.append(d_hr)
    elif d_syn is not None and raw_syn is not None:
        syn_w = 0.5 * max(0.0, float(w_hr))
        raw_terms.append((raw_syn, syn_w))
        deb_terms.append((d_syn, syn_w))
        fam_vals.append(d_syn)
    if d_ai is not None and raw_ai is not None:
        raw_terms.append((raw_ai, max(0.0, float(w_ai))))
        deb_terms.append((d_ai, max(0.0, float(w_ai))))
        fam_vals.append(d_ai)
    if d_mos is not None and raw_mos is not None and w_mos > _EPS:
        raw_terms.append((raw_mos, max(0.0, float(w_mos))))
        deb_terms.append((d_mos, max(0.0, float(w_mos))))
        fam_vals.append(d_mos)

    # Include Old3 in family dispersion with winsorized excursion so a coarse-grid terrain bug
    # cannot explode sigma to 3.2C when HighRes and AI agree closely.
    if len(fam_vals) >= 2:
        anchor_mid = sum(fam_vals) / len(fam_vals)
        capped_old3 = anchor_mid + max(-2.0, min(2.0, d_old3 - anchor_mid))
        fam_vals_for_var = [capped_old3, *fam_vals]
    else:
        fam_vals_for_var = [d_old3, *fam_vals]

    w_tot = sum(w for _, w in deb_terms)
    if w_tot <= _EPS:
        debiased_mean = d_old3
        raw_blended = float(mu_old3)
    else:
        debiased_mean = sum(v * w for v, w in deb_terms) / w_tot
        raw_blended = sum(v * w for v, w in raw_terms) / w_tot

    if len(fam_vals_for_var) < 2:
        fam_var: float | None = None
    else:
        mean_v = sum(fam_vals_for_var) / len(fam_vals_for_var)
        var_v = sum((v - mean_v) ** 2 for v in fam_vals_for_var) / len(fam_vals_for_var)
        fam_var = max(0.0, min(9.0, float(var_v)))

    return PerModelDebiasResult(
        debiased_mean_c=debiased_mean,
        fam_var=fam_var,
        effective_bias_c=(debiased_mean - raw_blended),
        old3_bias_c=b_old3,
        hr_bias_c=b_hr if b_hr is not None else b_syn,
        ai_bias_c=b_ai,
        debiased_old3_c=d_old3,
        debiased_hr_c=d_hr,
        debiased_ai_c=d_ai,
        debiased_syn_c=d_syn,
        debiased_mos_c=d_mos,
        mos_bias_c=b_mos,
        model_biases_c=model_biases_c or None,
    )


def compute_debiased_family_means_and_var(
    *,
    mu_old3: float,
    mu_hr: float | None,
    mu_ai: float | None,
    family_weights: tuple[float, float, float],
    recent_bias_obs: Sequence[Any],
    global_bias_obs: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    window_days: int = 60,
    half_life_days: float = 10.0,
    shrinkage_days: float = 6.0,
    strict_temporal: bool = False,
    use_robust_t_location: bool = True,
    location_nu: float = 6.0,
) -> tuple[float, float | None, float]:
    """Debias Old3, HighRes, and AI families separately before blending; return ``(debiased_mean_c, fam_var, effective_bias_c)``."""
    debiased_mean, fam_var, eff_bias, _, _, _ = compute_debiased_family_details(
        mu_old3=mu_old3,
        mu_hr=mu_hr,
        mu_ai=mu_ai,
        family_weights=family_weights,
        recent_bias_obs=recent_bias_obs,
        global_bias_obs=global_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        half_life_days=half_life_days,
        shrinkage_days=shrinkage_days,
        strict_temporal=strict_temporal,
        use_robust_t_location=use_robust_t_location,
        location_nu=location_nu,
    )
    return debiased_mean, fam_var, eff_bias


def compute_horizon_sigma_multiplier(
    hours_to_peak: float,
    *,
    ref_hours: float = 36.0,
    floor_mult: float = 0.70,
    cap_mult: float = 1.15,
    exponent: float = 0.85,
) -> float:
    """Contract pre-market sigma smoothly as lead time to daily peak shrinks."""
    ratio = max(0.0, min(1.8, float(hours_to_peak) / max(1.0, float(ref_hours))))
    f2 = max(0.25, min(1.0, float(floor_mult))) ** 2
    return max(
        float(floor_mult),
        min(float(cap_mult), math.sqrt(f2 + (1.0 - f2) * (ratio ** float(exponent)))),
    )


def extract_ai_ensemble_daily_std_c(
    ensemble: EnsembleSnapshot,
    local_date: date,
    polarity: Polarity,
    *,
    aifs51_only: bool = False,
) -> float | None:
    """Return member-count weighted RMS daily extreme spread across AI ensemble models."""
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    shadow = meta.get("shadow_models")
    if not isinstance(shadow, dict):
        return None
    ens_dict = shadow.get("ensembles")
    if not isinstance(ens_dict, dict):
        return None

    day_iso = local_date.isoformat()
    std_key = "daily_max_std_c" if polarity == Polarity.HIGHEST else "daily_min_std_c"
    p10_key = "daily_max_p10_c" if polarity == Polarity.HIGHEST else "daily_min_p10_c"
    p90_key = "daily_max_p90_c" if polarity == Polarity.HIGHEST else "daily_min_p90_c"

    weighted_var_sum = 0.0
    weight_sum = 0.0
    for m_name, payload in ens_dict.items():
        if not isinstance(payload, dict):
            continue
        if aifs51_only and str(m_name) != "ecmwf_aifs025":
            continue
        std_val: float | None = None
        raw_map = payload.get(std_key)
        if isinstance(raw_map, dict) and raw_map.get(day_iso) is not None:
            try:
                cand = float(raw_map[day_iso])
                if math.isfinite(cand) and cand > 0.0:
                    std_val = cand
            except (TypeError, ValueError):
                std_val = None
        if std_val is None:
            p10_map = payload.get(p10_key)
            p90_map = payload.get(p90_key)
            if isinstance(p10_map, dict) and isinstance(p90_map, dict):
                raw_10 = p10_map.get(day_iso)
                raw_90 = p90_map.get(day_iso)
                if raw_10 is not None and raw_90 is not None:
                    try:
                        cand = (float(raw_90) - float(raw_10)) / 2.563
                        if math.isfinite(cand) and cand > 0.0:
                            std_val = cand
                    except (TypeError, ValueError):
                        std_val = None
        if std_val is None:
            continue
        try:
            m_cnt = max(1.0, float(payload.get("member_count") or 1.0))
        except (TypeError, ValueError):
            m_cnt = 1.0
        weighted_var_sum += m_cnt * (std_val * std_val)
        weight_sum += m_cnt

    if weight_sum <= _EPS:
        return None
    rms_std = math.sqrt(weighted_var_sum / weight_sum)
    return max(0.10, min(5.0, rms_std))


def extract_minutely_15_peak_delta_c(
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_timezone: str,
    polarity: Polarity,
    *,
    min_hours: int = 12,
    exclude_models: Sequence[str] | frozenset[str] | set[str] | None = None,
) -> float:
    """Compute bounded average sub-hourly minutely_15 peak/trough delta against hourly curves."""
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    shadow = meta.get("shadow_models")
    if not isinstance(shadow, dict):
        return 0.0
    hr_dict = shadow.get("highres")
    if not isinstance(hr_dict, dict):
        return 0.0
    try:
        station_tz: timezone | ZoneInfo = ZoneInfo(station_timezone)
    except Exception:
        station_tz = timezone.utc

    hourly_extremes = _extract_series_extremes(
        shadow.get("highres_timestamps_utc"),
        hr_dict,
        "hourly_c",
        local_date=local_date,
        station_tz=station_tz,
        polarity=polarity,
        min_hours=min_hours,
    )
    if exclude_models:
        for k in tuple(exclude_models):
            hourly_extremes.pop(k, None)
    if not hourly_extremes:
        return 0.0

    day_iso = local_date.isoformat()
    m15_key = "minutely_15_daily_max_c" if polarity == Polarity.HIGHEST else "minutely_15_daily_min_c"
    deltas: list[float] = []
    for m_name, hourly_ext in hourly_extremes.items():
        payload = hr_dict.get(m_name)
        if not isinstance(payload, dict):
            continue
        m15_map = payload.get(m15_key)
        if not isinstance(m15_map, dict) or m15_map.get(day_iso) is None:
            continue
        try:
            m15_val = float(m15_map[day_iso])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(m15_val):
            continue
        delta = m15_val - hourly_ext
        if polarity == Polarity.HIGHEST:
            deltas.append(max(0.0, min(0.8, delta)))
        else:
            deltas.append(min(0.0, max(-0.8, delta)))
    return (sum(deltas) / len(deltas)) if deltas else 0.0


def _obs_forecast_extreme_c(
    obs: Any,
    obs_field: Literal["forecast_extreme_c", "raw_forecast_extreme_c"] = "forecast_extreme_c",
) -> float:
    if obs_field == "raw_forecast_extreme_c":
        raw_val = getattr(obs, "raw_forecast_extreme_c", None)
        if raw_val is not None:
            return float(raw_val)
    return float(obs.forecast_extreme_c)


def solve_weighted_t_mle_location(
    errors: Sequence[float],
    weights: Sequence[float],
    nu: float = 7.0,
    n_iters: int = 8,
) -> float:
    """Solve weighted 1D Student-t(nu) MLE location via IRLS so storm outliers don't pull station bias."""
    if not errors:
        return 0.0
    x = np.asarray(errors, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= _EPS:
        return 0.0
    mu = float(np.sum(w * x) / w_sum)
    diff = x - mu
    s2 = max(0.09, float(np.sum(w * (diff * diff)) / w_sum))
    for _ in range(n_iters):
        diff = x - mu
        diff2 = diff * diff
        u = (nu + 1.0) / (nu + diff2 / s2)
        wu = w * u
        wu_sum = float(np.sum(wu))
        if wu_sum <= _EPS:
            break
        mu = float(np.sum(wu * x) / wu_sum)
        diff = x - mu
        diff2 = diff * diff
        u = (nu + 1.0) / (nu + diff2 / s2)
        s2 = max(0.09, float(np.sum(w * u * diff2) / w_sum))
    return mu


def _filter_valid_bias_obs(
    obs_list: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    window_days: int,
    strict_temporal: bool,
    label: str,
    *,
    dedupe_by_date: bool = True,
) -> list[Any]:
    valid: list[Any] = []
    seen_dates: set[date] = set()
    dec_utc = decision_time if decision_time.tzinfo is timezone.utc else (
        decision_time.replace(tzinfo=timezone.utc) if decision_time.tzinfo is None else decision_time.astimezone(timezone.utc)
    )
    for obs in obs_list:
        if not obs.is_routine:
            continue
        age_days = (event_local_date - obs.local_date).days
        if age_days <= 0 or age_days > window_days:
            continue
        obs_ts = obs.observed_at_utc
        if obs_ts is not None:
            obs_utc = obs_ts if obs_ts.tzinfo is timezone.utc else (
                obs_ts.replace(tzinfo=timezone.utc) if obs_ts.tzinfo is None else obs_ts.astimezone(timezone.utc)
            )
            if obs_utc >= dec_utc:
                if strict_temporal:
                    assert_before_decision(obs_ts, decision_time, label=label)
                continue
        if dedupe_by_date:
            if obs.local_date in seen_dates:
                continue
            seen_dates.add(obs.local_date)
        valid.append(obs)
    return valid


def compute_ewma_station_bias(
    *,
    recent_bias_obs: Sequence[Any],
    global_bias_obs: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    window_days: int = 60,
    half_life_days: float = 14.0,
    shrinkage_days: float = 6.0,
    strict_temporal: bool = False,
    use_robust_t_location: bool = False,
    location_nu: float = 7.0,
    obs_field: Literal["forecast_extreme_c", "raw_forecast_extreme_c"] = "forecast_extreme_c",
) -> float:
    """Compute leak-free EWMA station bias shrunk toward global robust median prior."""
    g_valid: list[float] = []
    for obs in global_bias_obs:
        if not obs.is_routine:
            continue
        age = (event_local_date - obs.local_date).days
        if age <= 0 or age > window_days:
            continue
        if obs.observed_at_utc is not None:
            try:
                assert_before_decision(obs.observed_at_utc, decision_time, label="global_bias_observation")
            except TemporalIntegrityError:
                if strict_temporal:
                    raise
                continue
        g_valid.append(float(obs.observed_extreme_c) - _obs_forecast_extreme_c(obs, obs_field))

    if len(g_valid) >= 5:
        g_valid.sort()
        mid = len(g_valid) // 2
        med_g = g_valid[mid] if len(g_valid) % 2 == 1 else 0.5 * (g_valid[mid - 1] + g_valid[mid])
        prior_bias_c = (len(g_valid) / (len(g_valid) + 10.0)) * med_g
    else:
        prior_bias_c = 0.0

    s_valid = _filter_valid_bias_obs(
        recent_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="bias_observation",
    )
    if not s_valid:
        return prior_bias_c

    hl = max(1.0, float(half_life_days))
    weights = [0.5 ** (((event_local_date - obs.local_date).days - 1) / hl) for obs in s_valid]
    errs = [float(obs.observed_extreme_c) - _obs_forecast_extreme_c(obs, obs_field) for obs in s_valid]
    w_sum = sum(weights)
    if use_robust_t_location:
        raw_bias_c = solve_weighted_t_mle_location(errs, weights, nu=location_nu)
    else:
        raw_bias_c = sum(w * e for w, e in zip(weights, errs)) / max(w_sum, _EPS)
    n_eff = (w_sum * w_sum) / max(sum(w * w for w in weights), _EPS)
    return (n_eff * raw_bias_c + shrinkage_days * prior_bias_c) / (n_eff + shrinkage_days)


def solve_weighted_t_mle_sigma_mult(
    z_vals: Sequence[float],
    weights: Sequence[float],
    nu: float = 7.0,
    n_iters: int = 6,
) -> float:
    """Solve 1D weighted Student-t(nu) MLE for variance-matched sigma multiplier via IRLS."""
    if not z_vals:
        return 1.0
    z = np.asarray(z_vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= _EPS:
        return 1.0
    var_to_scale = math.sqrt((nu - 2.0) / nu) if nu > 2.0 else 1.0
    s_t = var_to_scale
    z2 = z * z
    for _ in range(n_iters):
        s2 = max(0.04, s_t * s_t)
        u = (nu + 1.0) / (nu + z2 / s2)
        s_t = math.sqrt(max(0.04, float(np.sum(w * u * z2) / w_sum)))
    return s_t / max(var_to_scale, _EPS)


def compute_ewma_t_mle_scale(
    *,
    recent_bias_obs: Sequence[Any],
    global_bias_obs: Sequence[Any],
    station_bias_c: float,
    het_std_fallback_c: float,
    event_local_date: date,
    decision_time: datetime,
    nu: float = 7.0,
    window_days: int = 60,
    half_life_days: float = 21.0,
    prior_strength: float = 10.0,
    strict_temporal: bool = False,
    obs_field: Literal["forecast_extreme_c", "raw_forecast_extreme_c"] = "forecast_extreme_c",
) -> float:
    """Compute per-station EWMA Student-t MLE scale multiplier shrunk toward 1.0."""
    hl = max(1.0, float(half_life_days))
    fallback_std = max(0.35, float(het_std_fallback_c))

    # Global standardized residual prior centered at 1.0 (O(1) identity-safe cache when all obs < decision_time)
    dec_utc = decision_time if decision_time.tzinfo is timezone.utc else (
        decision_time.replace(tzinfo=timezone.utc) if decision_time.tzinfo is None else decision_time.astimezone(timezone.utc)
    )
    sc_key = (id(global_bias_obs), event_local_date, int(window_days), hl, float(nu), str(obs_field))
    with _CACHE_LOCK:
        sc_cached = _GLOBAL_SCALE_CACHE.get(sc_key)
    use_cached_gp = False
    global_prior = 1.0
    if sc_cached is not None and sc_cached[0] is global_bias_obs:
        if sc_cached[1] is None or sc_cached[1] < dec_utc:
            global_prior = sc_cached[2]
            use_cached_gp = True

    if not use_cached_gp:
        g_z: list[float] = []
        g_w: list[float] = []
        g_errs: list[tuple[int, float, float]] = []
        all_have_std = True
        for obs in global_bias_obs:
            if not obs.is_routine:
                continue
            age = (event_local_date - obs.local_date).days
            if age <= 0 or age > window_days:
                continue
            obs_ts = obs.observed_at_utc
            if obs_ts is not None:
                obs_utc = obs_ts if obs_ts.tzinfo is timezone.utc else (
                    obs_ts.replace(tzinfo=timezone.utc) if obs_ts.tzinfo is None else obs_ts.astimezone(timezone.utc)
                )
                if obs_utc >= dec_utc:
                    if strict_temporal:
                        assert_before_decision(obs_ts, decision_time, label="global_bias_observation")
                    continue
            if obs_field == "raw_forecast_extreme_c":
                raw_s = getattr(obs, "raw_forecast_std_c", None)
                if raw_s is not None and float(raw_s) > 0.25:
                    ref_s = float(raw_s)
                else:
                    ref_s = fallback_std
                    all_have_std = False
            else:
                if obs.forecast_std_c is not None and obs.forecast_std_c > 0.25:
                    ref_s = float(obs.forecast_std_c)
                else:
                    ref_s = fallback_std
                    all_have_std = False
            g_errs.append((age, float(obs.observed_extreme_c) - _obs_forecast_extreme_c(obs, obs_field), ref_s))

        if len(g_errs) >= 15:
            g_med = sorted(e for _, e, _ in g_errs)[len(g_errs) // 2]
            for age, err, ref_s in g_errs:
                g_z.append((err - g_med) / ref_s)
                g_w.append(0.5 ** ((age - 1) / hl))
            g_raw = solve_weighted_t_mle_sigma_mult(g_z, g_w, nu=nu)
            gw_sum = sum(g_w)
            gn_eff = (gw_sum * gw_sum) / max(sum(w * w for w in g_w), _EPS)
            global_prior = max(0.75, min(1.35, (gn_eff * g_raw + 30.0 * 1.0) / (gn_eff + 30.0)))
        else:
            global_prior = 1.0

        if all_have_std:
            max_ts_sc = _max_obs_utc(global_bias_obs)
            if max_ts_sc is None or max_ts_sc < dec_utc:
                with _CACHE_LOCK:
                    if len(_GLOBAL_SCALE_CACHE) >= 48:
                        _GLOBAL_SCALE_CACHE.clear()
                    _GLOBAL_SCALE_CACHE[sc_key] = (global_bias_obs, max_ts_sc, global_prior)

    s_valid = _filter_valid_bias_obs(
        recent_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="bias_observation",
    )
    if len(s_valid) < 3:
        return global_prior

    s_z: list[float] = []
    s_w: list[float] = []
    for obs in s_valid:
        age = (event_local_date - obs.local_date).days
        if obs_field == "raw_forecast_extreme_c":
            raw_s = getattr(obs, "raw_forecast_std_c", None)
            ref_s = float(raw_s) if (raw_s is not None and float(raw_s) > 0.25) else fallback_std
        else:
            ref_s = (
                float(obs.forecast_std_c)
                if (obs.forecast_std_c is not None and obs.forecast_std_c > 0.25)
                else fallback_std
            )
        res = (float(obs.observed_extreme_c) - _obs_forecast_extreme_c(obs, obs_field)) - station_bias_c
        s_z.append(res / ref_s)
        s_w.append(0.5 ** ((age - 1) / hl))

    raw_mult = solve_weighted_t_mle_sigma_mult(s_z, s_w, nu=nu)
    w_sum = sum(s_w)
    n_eff = (w_sum * w_sum) / max(sum(w * w for w in s_w), _EPS)
    shrunk = (n_eff * raw_mult + prior_strength * global_prior) / (n_eff + prior_strength)
    return max(0.55, min(2.0, shrunk))


def map_student_t_cdf_to_probabilities(
    *,
    mu_c: float,
    sigma_c: float,
    nu: float,
    bounds_c: Sequence[tuple[float, float, bool]],
    impossible_mask: Sequence[bool],
    cdf_floor: float = _CDF_FLOOR,
) -> list[float]:
    """Integrate variance-matched Student-t(nu) CDF over exact °C bucket bounds."""
    n_buckets = len(bounds_c)
    if n_buckets == 0:
        return []
    possible_indices = [i for i in range(n_buckets) if not impossible_mask[i]]
    if not possible_indices:
        return [0.0] * n_buckets

    eff_sigma = max(0.20, float(sigma_c))
    scale = eff_sigma * math.sqrt((nu - 2.0) / nu) if nu > 2.0 else eff_sigma

    lo_arr = np.asarray([bounds_c[i][0] for i in possible_indices], dtype=np.float64)
    hi_arr = np.asarray([bounds_c[i][1] for i in possible_indices], dtype=np.float64)
    c_lo = np.where(np.isfinite(lo_arr), special.stdtr(nu, (lo_arr - mu_c) / scale), 0.0)
    c_hi = np.where(np.isfinite(hi_arr), special.stdtr(nu, (hi_arr - mu_c) / scale), 1.0)
    raw = np.maximum(cdf_floor, c_hi - c_lo)
    total = float(np.sum(raw))
    if total <= _EPS:
        u = 1.0 / len(possible_indices)
        return [u if not impossible_mask[i] else 0.0 for i in range(n_buckets)]

    out = [0.0] * n_buckets
    for pos, b_idx in enumerate(possible_indices):
        out[b_idx] = float(raw[pos]) / total
    drift = 1.0 - sum(out)
    if drift != 0.0:
        anchor_idx = max(possible_indices, key=lambda i: out[i])
        out[anchor_idx] = max(0.0, out[anchor_idx] + drift)
    return out


def apply_bucket_temperature_scale(
    probs: Sequence[float],
    impossible_mask: Sequence[bool],
    temperature: float,
) -> list[float]:
    """Apply logit-space temperature scaling (p_i^(1/T) normalized) over non-impossible buckets."""
    n_buckets = len(probs)
    if n_buckets == 0 or temperature <= 0.0 or abs(temperature - 1.0) < 1e-6:
        return list(probs)
    possible_indices = [i for i in range(n_buckets) if i < len(impossible_mask) and not impossible_mask[i]]
    if not possible_indices:
        return [0.0] * n_buckets
    inv_t = 1.0 / float(temperature)
    logits = [math.log(max(float(probs[i]), 1e-12)) * inv_t for i in possible_indices]
    max_logit = max(logits)
    exps = [math.exp(z - max_logit) for z in logits]
    total = sum(exps)
    if total <= _EPS:
        u = 1.0 / len(possible_indices)
        return [u if (i < len(impossible_mask) and not impossible_mask[i]) else 0.0 for i in range(n_buckets)]
    out = [0.0] * n_buckets
    for pos, b_idx in enumerate(possible_indices):
        out[b_idx] = exps[pos] / total
    drift = 1.0 - sum(out)
    if drift != 0.0:
        anchor_idx = max(possible_indices, key=lambda i: out[i])
        out[anchor_idx] = max(0.0, out[anchor_idx] + drift)
    return out


def map_shash_cdf_to_probabilities(
    *,
    mu_c: float,
    sigma_c: float,
    skew: float,
    tail: float,
    bounds_c: Sequence[tuple[float, float, bool]],
    impossible_mask: Sequence[bool],
    cdf_floor: float = _CDF_FLOOR,
) -> list[float]:
    """Integrate Jones-Pewsey (2009) Sinh-Arcsinh Normal (SHASH) CDF over exact C bucket bounds."""
    n_buckets = len(bounds_c)
    if n_buckets == 0:
        return []
    possible_indices = [i for i in range(n_buckets) if not impossible_mask[i]]
    if not possible_indices:
        return [0.0] * n_buckets

    eff_scale = max(0.20, float(sigma_c))
    eff_tail = max(0.25, float(tail))
    eff_skew = float(skew)

    lo_arr = np.asarray([bounds_c[i][0] for i in possible_indices], dtype=np.float64)
    hi_arr = np.asarray([bounds_c[i][1] for i in possible_indices], dtype=np.float64)
    c_lo = np.where(
        np.isfinite(lo_arr),
        special.ndtr(np.sinh(eff_tail * np.arcsinh((lo_arr - mu_c) / eff_scale) - eff_skew)),
        0.0,
    )
    c_hi = np.where(
        np.isfinite(hi_arr),
        special.ndtr(np.sinh(eff_tail * np.arcsinh((hi_arr - mu_c) / eff_scale) - eff_skew)),
        1.0,
    )
    raw = np.maximum(cdf_floor, c_hi - c_lo)
    total = float(np.sum(raw))
    if total <= _EPS:
        u = 1.0 / len(possible_indices)
        return [u if not impossible_mask[i] else 0.0 for i in range(n_buckets)]

    out = [0.0] * n_buckets
    for pos, b_idx in enumerate(possible_indices):
        out[b_idx] = float(raw[pos]) / total
    drift = 1.0 - sum(out)
    if drift != 0.0:
        anchor_idx = max(possible_indices, key=lambda i: out[i])
        out[anchor_idx] = max(0.0, out[anchor_idx] + drift)
    return out


@lru_cache(maxsize=8)
def load_warmstart_bias_cache(path_str: str) -> dict[str, list[dict[str, Any]]]:
    """Load cached pre-OOS DailyBiasObservation dicts keyed by '{ICAO}_{POLARITY}'."""
    p = Path(path_str)
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def compute_external_mos_posterior(
    *,
    ensemble: EnsembleSnapshot,
    polarity: Polarity,
    emos_mean_c: float,
    emos_std_c: float | None = None,
    mos_anchor_weight: float = 0.30,
    sigma_shrink_strength: float = 0.0,
    skip_nbm_anchor: bool = False,
    local_date: date | None = None,
    use_lamp_taf_anchors: bool = False,
    hours_to_close: float | None = None,
    region: str | None = None,
    use_v4_6_aligned_calibration: bool = False,
    enable_asia_mosmix_anchor: bool = False,
    dedupe_nbm_anchor: bool = False,
    use_direct_nwp_anchor: bool = False,
    station_timezone: str | None = None,
    enable_intl_taf_anchor: bool = False,
    taf_bias_c: float = 0.0,
    us_lowest_lamp_unc_c: float | None = None,
    skip_us_daytime_anchors: bool = False,
) -> tuple[float, float]:
    """Blend external $0 MOS/TAF/LAMP anchors and contract sigma_c smoothly on agreement.

    Returns ``(anchor_shift_c, sigma_scale_factor)``.
    """
    if mos_anchor_weight <= 0.0 or not isinstance(ensemble.metadata, dict):
        return 0.0, 1.0
    meta = ensemble.metadata
    by_date = meta.get("mos_anchors_by_date")
    has_dated_day_meta = False
    if local_date is not None and isinstance(by_date, dict) and by_date:
        day_meta = by_date.get(local_date.isoformat())
        if not isinstance(day_meta, dict) or not day_meta:
            if not use_direct_nwp_anchor:
                return 0.0, 1.0
            src_meta = {}
        else:
            src_meta = day_meta
            has_dated_day_meta = True
    else:
        src_meta = meta

    pol_tag = "high" if polarity == Polarity.HIGHEST else "low"
    suffix = f"{pol_tag}_c"
    eff_skip_nbm = (
        skip_nbm_anchor
        if (dedupe_nbm_anchor or not use_v4_6_aligned_calibration)
        else False
    )
    nbm_candidates = ("nbp",) if eff_skip_nbm else ("nbp", "nbm")
    intl_taf_direct_val: float | None = None
    if use_v4_6_aligned_calibration:
        reg_u = (region or "").strip().upper()
        prefix_list_v46: list[tuple[str, ...]] = []
        if reg_u == "US":
            if not (skip_us_daytime_anchors and polarity == Polarity.HIGHEST):
                prefix_list_v46.append(nbm_candidates)
            if hours_to_close is None or float(hours_to_close) <= 30.0:
                prefix_list_v46.append(("lamp",))
            if not (skip_us_daytime_anchors and polarity == Polarity.HIGHEST):
                prefix_list_v46.append(("nws_point",))
            if not enable_intl_taf_anchor or polarity == Polarity.HIGHEST:
                prefix_list_v46.append(("taf",))
            elif polarity == Polarity.LOWEST and has_dated_day_meta:
                raw_taf = src_meta.get(f"taf_{suffix}")
                if raw_taf is not None:
                    try:
                        ft = float(raw_taf)
                        if math.isfinite(ft):
                            intl_taf_direct_val = ft + float(taf_bias_c)
                    except (TypeError, ValueError):
                        pass
        elif reg_u == "EU":
            prefix_list_v46.append(("mosmix",))
            if not enable_intl_taf_anchor:
                prefix_list_v46.append(("taf",))
            elif polarity == Polarity.LOWEST and has_dated_day_meta:
                # Hard ban on TAF in EU_HIGHEST (corr = -0.398); allow debiased TAF in LOWEST
                raw_taf = src_meta.get(f"taf_{suffix}")
                if raw_taf is not None:
                    try:
                        ft = float(raw_taf)
                        if math.isfinite(ft):
                            intl_taf_direct_val = ft + float(taf_bias_c)
                    except (TypeError, ValueError):
                        pass
        else:
            if enable_asia_mosmix_anchor:
                prefix_list_v46.append(("mosmix",))
            if not enable_intl_taf_anchor:
                prefix_list_v46.append(("taf",))
            elif has_dated_day_meta:
                raw_taf = src_meta.get(f"taf_{suffix}")
                if raw_taf is not None:
                    try:
                        ft = float(raw_taf)
                        if math.isfinite(ft):
                            intl_taf_direct_val = ft + float(taf_bias_c)
                    except (TypeError, ValueError):
                        pass
        prefix_groups: tuple[tuple[str, ...], ...] = tuple(prefix_list_v46)
        lamp_unc = (
            max(0.35, float(us_lowest_lamp_unc_c))
            if (us_lowest_lamp_unc_c is not None and reg_u == "US" and polarity == Polarity.LOWEST)
            else 0.85
        )
        default_unc_by_pref: dict[str, float] = {
            "mosmix": 0.80,
            "nbm": 0.85,
            "lamp": lamp_unc,
            "nws_point": 0.95,
            "taf": 1.45,
        }
    elif use_lamp_taf_anchors:
        prefix_list: list[tuple[str, ...]] = [("mosmix",), nbm_candidates]
        if hours_to_close is None or float(hours_to_close) <= 30.0:
            prefix_list.append(("lamp",))
        prefix_list.append(("taf",))
        prefix_list.append(("nws_point",))
        prefix_groups = tuple(prefix_list)
        default_unc_by_pref = {"lamp": 0.85, "taf": 0.90, "nws_point": 1.25}
    else:
        prefix_groups = (("mosmix",), nbm_candidates, ("nws_point",))
        default_unc_by_pref = {}
    entries: list[tuple[str, float, float | None]] = []
    for group in prefix_groups:
        for pref in group:
            raw_v = src_meta.get(f"{pref}_{pol_tag}_p50_c") if pref == "nbp" else None
            if raw_v is None:
                raw_v = src_meta.get(f"{pref}_{suffix}")
            if raw_v is None and polarity == Polarity.HIGHEST:
                raw_v = src_meta.get(f"{pref}_extreme_c")
            if raw_v is None:
                continue
            try:
                val = float(raw_v)
                if not math.isfinite(val):
                    continue
            except (TypeError, ValueError):
                continue

            unc_val: float | None = None
            if pref == "nbp":
                raw_p10 = src_meta.get(f"nbp_{pol_tag}_p10_c")
                raw_p90 = src_meta.get(f"nbp_{pol_tag}_p90_c")
                if raw_p10 is not None and raw_p90 is not None:
                    try:
                        p10_f, p90_f = float(raw_p10), float(raw_p90)
                        if math.isfinite(p10_f) and math.isfinite(p90_f) and p90_f > p10_f + 0.1:
                            # Normal 10th-90th span = 2 * 1.28155 * sigma
                            unc_val = (p90_f - p10_f) / (2.0 * 1.2815515655446004)
                    except (TypeError, ValueError):
                        unc_val = None
            if unc_val is None:
                raw_unc = src_meta.get(f"{pref}_uncertainty_c")
                if raw_unc is not None:
                    try:
                        u = float(raw_unc)
                        if math.isfinite(u) and u > 0.1:
                            unc_val = u
                    except (TypeError, ValueError):
                        unc_val = None
            if unc_val is None and pref in default_unc_by_pref:
                unc_val = default_unc_by_pref[pref]
            entries.append((pref, val, unc_val))
            break

    if use_direct_nwp_anchor and local_date is not None:
        try:
            st_tz: timezone | ZoneInfo = ZoneInfo(station_timezone) if station_timezone else timezone.utc
        except Exception:
            st_tz = timezone.utc
        dnwp_slots = extract_clean_direct_nwp_slots_c(ensemble, local_date, st_tz, polarity)
        reg_u_dn = (region or "").strip().upper()
        if reg_u_dn == "US":
            if "dnwp_nws_gridpoints" in dnwp_slots:
                entries.append(("dnwp_nws_gridpoints", dnwp_slots["dnwp_nws_gridpoints"], 0.65))
            if "dnwp_nws_wfo" in dnwp_slots:
                entries.append(("dnwp_nws_wfo", dnwp_slots["dnwp_nws_wfo"], 0.75))
        else:
            if "dnwp_national_local" in dnwp_slots:
                entries.append(("dnwp_national_local", dnwp_slots["dnwp_national_local"], 0.80))

    if not entries:
        if intl_taf_direct_val is not None:
            reg_u_t = (region or "").strip().upper()
            w_taf = 0.15 if (polarity == Polarity.HIGHEST and reg_u_t not in {"US", "EU"}) else 0.10
            taf_delta = max(-2.5, min(2.5, intl_taf_direct_val - emos_mean_c))
            return w_taf * taf_delta, 1.0
        return 0.0, 1.0

    eff_emos_std = max(0.35, float(emos_std_c)) if emos_std_c is not None else 1.0
    has_uncertainty = any(u is not None for _, _, u in entries)
    if not has_uncertainty:
        anchor_mean = sum(v for _, v, _ in entries) / len(entries)
        eff_weight = mos_anchor_weight
    else:
        emos_var = eff_emos_std * eff_emos_std
        base_w = max(0.05, min(0.55, mos_anchor_weight))
        fallback_mos_var = emos_var * ((1.0 - base_w) / base_w)

        prec_sum = 0.0
        weighted_val_sum = 0.0
        for pref, val, unc in entries:
            if use_v4_6_aligned_calibration:
                corr_inf = 1.10 if pref in {"mosmix", "nbm", "nbp", "lamp"} else 1.25
            else:
                corr_inf = 1.15 if (use_lamp_taf_anchors and region == "EU" and pref == "mosmix") else 1.4
            var_k = ((max(0.35, unc) * corr_inf) ** 2) if unc is not None else fallback_mos_var
            prec_k = 1.0 / max(0.05, var_k)
            prec_sum += prec_k
            weighted_val_sum += prec_k * val

        anchor_mean = weighted_val_sum / prec_sum
        bayes_w = prec_sum / (prec_sum + (1.0 / emos_var))
        if use_v4_6_aligned_calibration and (region or "").strip().upper() not in {"US", "EU"}:
            eff_weight = max(0.0, min(0.10, bayes_w))
        else:
            eff_weight = max(0.10, min(0.45, bayes_w))

    raw_delta = max(-2.5, min(2.5, anchor_mean - emos_mean_c))
    shift_c = eff_weight * raw_delta
    if intl_taf_direct_val is not None:
        reg_u_t = (region or "").strip().upper()
        w_taf = 0.15 if (polarity == Polarity.HIGHEST and reg_u_t not in {"US", "EU"}) else 0.10
        taf_delta = max(-2.5, min(2.5, intl_taf_direct_val - (emos_mean_c + shift_c)))
        shift_c += w_taf * taf_delta

    sigma_scale = 1.0
    eff_shrink_str = (
        0.0
        if (use_v4_6_aligned_calibration and (region or "").strip().upper() not in {"US", "EU"})
        else float(sigma_shrink_strength)
    )
    strength = max(0.0, min(1.0, eff_shrink_str))
    if strength > _EPS:
        z_diff = abs(anchor_mean - emos_mean_c) / eff_emos_std
        # Smooth Gaussian agreement gate (<= 1 sigma agrees strongly; large disagreement preserves uncertainty)
        agreement = math.exp(-0.5 * (z_diff / 1.5) ** 2)
        var_reduction = min(0.45, strength * eff_weight * agreement)
        sigma_scale = math.sqrt(max(0.55, 1.0 - var_reduction))
    return shift_c, sigma_scale


DEFAULT_TSEMOS_AR1_PHI_BY_SEGMENT: dict[str, float] = {
    "LOWEST": 0.18,
    "EU_HIGHEST": 0.12,
}


def compute_tsemos_ar1_shift_c(
    *,
    recent_bias_obs: Sequence[Any],
    station_bias_c: float,
    event_local_date: date,
    decision_time: datetime,
    segment_key: str,
    phi_by_segment: Mapping[str, float] | None = None,
    clip_resid_c: float = 2.5,
    strict_temporal: bool = False,
) -> float:
    """Compute strictly-causal tsEMOS AR(1) lag-1 residual persistence shift in °C.

    Uses only a completed Routine METAR observation from ``event_local_date - 1 day``
    with ``observed_at_utc < decision_time`` and subtracts the station EWMA bias so
    only short-term synoptic persistence (snow cover, inversions, fog) is carried over.
    """
    phi_map = phi_by_segment if phi_by_segment is not None else DEFAULT_TSEMOS_AR1_PHI_BY_SEGMENT
    phi_raw = phi_map.get(segment_key, phi_map.get("ALL", 0.0))
    phi = max(0.0, min(0.40, float(phi_raw)))
    if phi <= _EPS:
        return 0.0

    valid = _filter_valid_bias_obs(
        recent_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=3,
        strict_temporal=strict_temporal,
        label="tsemos_ar1_observation",
        dedupe_by_date=True,
    )
    lag1_obs = None
    for obs in valid:
        if (event_local_date - obs.local_date).days == 1:
            lag1_obs = obs
            break
    if lag1_obs is None:
        return 0.0

    raw_err = float(lag1_obs.observed_extreme_c) - float(lag1_obs.forecast_extreme_c)
    debiased_resid = raw_err - float(station_bias_c)
    lim = max(0.5, float(clip_resid_c))
    clamped = max(-lim, min(lim, debiased_resid))
    return phi * clamped


def compute_nbp_relative_spread_scale(
    *,
    ensemble: EnsembleSnapshot,
    polarity: Polarity,
    region: str | None,
    local_date: date | None,
    alpha: float = 0.35,
    ref_span_c: float = 2.78,
) -> float:
    """Compute variance-neutral state-dependent σ multiplier from NOAA NBP P10–P90 span.

    Active only for ``US`` ``HIGHEST`` markets where NBP percentiles are available.
    Preserves average dispersion (centered around ``ref_span_c``) while narrowing calm
    days and widening high-uncertainty frontal days.
    """
    if alpha <= _EPS or polarity != Polarity.HIGHEST or (region or "").strip().upper() != "US":
        return 1.0
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    by_date = meta.get("mos_anchors_by_date")
    if local_date is not None and isinstance(by_date, dict) and local_date.isoformat() in by_date:
        src = by_date[local_date.isoformat()]
    else:
        src = meta
    if not isinstance(src, dict):
        return 1.0
    raw_p10 = src.get("nbp_high_p10_c")
    raw_p90 = src.get("nbp_high_p90_c")
    if raw_p10 is None or raw_p90 is None:
        return 1.0
    try:
        p10 = float(raw_p10)
        p90 = float(raw_p90)
    except (TypeError, ValueError):
        return 1.0
    if not (math.isfinite(p10) and math.isfinite(p90)) or p90 <= p10 + 0.3:
        return 1.0
    span = p90 - p10
    ref = max(0.5, float(ref_span_c))
    mult = (span / ref) ** max(0.0, min(0.8, float(alpha)))
    return max(0.75, min(1.35, mult))


def compute_shadow_slot_ewma_bias(
    *,
    model_name: str,
    recent_bias_obs: Sequence[Any],
    global_bias_obs: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    window_days: int = 60,
    half_life_days: float = 8.0,
    shrinkage_days: float = 4.5,
    strict_temporal: bool = False,
    use_robust_t_location: bool = True,
    location_nu: float = 6.0,
) -> float:
    """Public causal EWMA bias estimator for any single shadow/MOS slot (e.g. ``mos:taf_high_c``)."""
    s_valid = _filter_valid_bias_obs(
        recent_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="slot_bias_observation",
        dedupe_by_date=True,
    )
    g_valid = _filter_valid_bias_obs(
        global_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="global_slot_bias_observation",
        dedupe_by_date=False,
    )
    return _ewma_shadow_model_bias(
        s_valid,
        g_valid,
        model_name=model_name,
        event_local_date=event_local_date,
        half_life_days=half_life_days,
        shrinkage_days=shrinkage_days,
        use_robust_t_location=use_robust_t_location,
        location_nu=location_nu,
    )


def extract_forecast_dtr_c(day_trajectories: Sequence[Sequence[float]]) -> float | None:
    """Compute forecasted diurnal temperature range (max - min of hourly ensemble mean) in °C."""
    if not day_trajectories:
        return None
    n_h = len(day_trajectories[0])
    if n_h < 6:
        return None
    n_m = len(day_trajectories)
    hourly_means = [
        sum(float(traj[h]) for traj in day_trajectories) / n_m
        for h in range(n_h)
    ]
    dtr = max(hourly_means) - min(hourly_means)
    return float(dtr) if math.isfinite(dtr) and dtr >= 0.0 else None


def compute_dtr_kalman_adjustment_c(
    *,
    dtr_fcst_c: float | None,
    recent_bias_obs: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    window_days: int = 60,
    min_obs: int = 14,
    max_abs_beta: float = 0.15,
    q_alpha: float = 0.04,
    q_beta: float = 0.0005,
    r_obs: float = 1.5,
    strict_temporal: bool = False,
) -> float:
    """Patch B1: 2-parameter AMOS Kalman filter DTR-dependent bias anomaly adjustment in °C.

    Models ``err_t = alpha_t + beta_t * clip(DTR_fcst - DTR_bar, -6, +6)`` strictly causally
    on station history (< event_local_date, observed_at_utc < decision_time) and returns
    ONLY the zero-centered slope term ``beta_t * clip(DTR_fcst - DTR_bar, -6, +6)`` so
    average-DTR days keep the exact calibrated Layer-0 EWMA center.
    """
    if dtr_fcst_c is None or not math.isfinite(float(dtr_fcst_c)):
        return 0.0
    s_valid = _filter_valid_bias_obs(
        recent_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="dtr_kalman_observation",
        dedupe_by_date=True,
    )
    dtr_obs = [
        o for o in s_valid
        if getattr(o, "forecast_dtr_c", None) is not None
        and math.isfinite(float(o.forecast_dtr_c))
    ]
    if len(dtr_obs) < max(5, int(min_obs)):
        return 0.0

    dtr_obs.sort(key=lambda o: o.local_date)
    dtr_bar = sum(float(o.forecast_dtr_c) for o in dtr_obs) / len(dtr_obs)

    # 2x2 scalar Kalman filter state: theta = [alpha, beta], P = [[p00, p01], [p10, p11]]
    alpha = 0.0
    beta = 0.0
    p00, p01, p11 = 1.0, 0.0, 0.005
    qa = max(1e-5, float(q_alpha))
    qb = max(1e-6, float(q_beta))
    r = max(0.1, float(r_obs))
    lim_beta = max(0.01, float(max_abs_beta))

    for o in dtr_obs:
        x = max(-6.0, min(6.0, float(o.forecast_dtr_c) - dtr_bar))
        y = float(o.observed_extreme_c) - float(o.forecast_extreme_c)
        # Predict step
        p00 += qa
        p11 += qb
        # Innovation
        pred = alpha + beta * x
        innov = y - pred
        # S = H P H^T + R
        s_val = p00 + 2.0 * x * p01 + (x * x) * p11 + r
        if s_val <= _EPS:
            continue
        k0 = (p00 + p01 * x) / s_val
        k1 = (p01 + p11 * x) / s_val
        alpha += k0 * innov
        beta = max(-lim_beta, min(lim_beta, beta + k1 * innov))
        # Joseph-safe / standard covariance update
        np00 = max(1e-6, (1.0 - k0) * p00 - k0 * x * p01)
        np01 = (1.0 - k0) * p01 - k0 * x * p11
        np11 = max(1e-7, p11 - k1 * (p01 + x * p11))
        p00, p01, p11 = np00, np01, np11

    x_now = max(-6.0, min(6.0, float(dtr_fcst_c) - dtr_bar))
    return float(beta * x_now)


_ADAWEATHER_CACHE: dict[tuple[Any, ...], tuple[Any, dict[str, float]]] = {}


def compute_adaweather_model_weights(
    *,
    base_weights: Mapping[str, float],
    candidate_models: Sequence[str],
    global_bias_obs: Sequence[Any],
    event_local_date: date,
    decision_time: datetime,
    same_region_icaos: frozenset[str] | None = None,
    window_days: int = 60,
    gamma: float = 0.96,
    eta: float = 0.35,
    blend_lambda: float = 0.40,
    min_obs_days: int = 14,
    bias_half_life_days: float = 8.0,
    bias_shrinkage_days: float = 4.5,
    strict_temporal: bool = False,
) -> dict[str, float]:
    """Patch B2: Regularized online AdaWeather (Hedge) shadow model weights over prior.

    Updates strictly causally on debiased squared errors for ``date < event_local_date``
    within the station's region and blends ``(1 - lambda) * w_prior + lambda * w_ada``.
    Models with fewer than ``min_obs_days`` observed days retain ``w_prior`` unchanged.
    """
    out = dict(base_weights)
    cands = [str(m) for m in candidate_models]
    if len(cands) < 2 or blend_lambda <= _EPS or eta <= _EPS:
        return out

    # Identity-safe cache: depends only on immutable global_bias_obs tuple + date + pool + hyperparameters
    # (when strict_temporal=True and global_bias_obs is a tuple from replay baker, all rows are already < decision_time).
    ada_ck: tuple[Any, ...] | None = None
    if isinstance(global_bias_obs, tuple):
        ada_ck = (
            id(global_bias_obs),
            len(global_bias_obs),
            tuple(cands),
            same_region_icaos,
            event_local_date,
            window_days,
            gamma,
            eta,
            blend_lambda,
            min_obs_days,
            bias_half_life_days,
            bias_shrinkage_days,
            tuple(base_weights.get(m) for m in cands),
        )
        with _CACHE_LOCK:
            cached_ada = _ADAWEATHER_CACHE.get(ada_ck)
        if cached_ada is not None and cached_ada[0] is global_bias_obs:
            out.update(cached_ada[1])
            return out

    g_valid = _filter_valid_bias_obs(
        global_bias_obs,
        event_local_date=event_local_date,
        decision_time=decision_time,
        window_days=window_days,
        strict_temporal=strict_temporal,
        label="adaweather_bias_observation",
        dedupe_by_date=False,
    )
    if same_region_icaos is not None:
        g_valid = [
            o for o in g_valid
            if getattr(o, "station_icao", None)
            and str(o.station_icao).strip().upper() in same_region_icaos
        ]
    if not g_valid:
        if ada_ck is not None:
            with _CACHE_LOCK:
                if len(_ADAWEATHER_CACHE) >= 256:
                    _ADAWEATHER_CACHE.clear()
                _ADAWEATHER_CACHE[ada_ck] = (global_bias_obs, {})
        return out

    # Group strictly by local_date in chronological order for causal per-station bias tracking
    by_date: dict[date, list[Any]] = {}
    for o in g_valid:
        by_date.setdefault(o.local_date, []).append(o)
    sorted_dates = sorted(by_date.keys())

    hl = max(1.0, float(bias_half_life_days))
    decay = 0.5 ** (1.0 / hl)
    shrk = max(0.5, float(bias_shrinkage_days))
    eff_gamma = max(0.5, min(0.999, float(gamma)))

    ewma_mse_num: dict[str, float] = {m: 0.0 for m in cands}
    ewma_mse_den: dict[str, float] = {m: 0.0 for m in cands}
    obs_days_cnt: dict[str, int] = {m: 0 for m in cands}

    # Causal rolling bias state per (station, model): (ewma_err_num, ewma_w_den, last_date)
    st_bias_state: dict[tuple[str, str], tuple[float, float, date]] = {}
    reg_errs_by_model: dict[str, list[float]] = {m: [] for m in cands}

    for d in sorted_dates:
        age = (event_local_date - d).days
        if age <= 0:
            continue
        day_weight = eff_gamma ** (age - 1)
        day_sq_errs: dict[str, list[float]] = {}
        day_commits: list[tuple[str, str, float]] = []
        # Compute per-model regional median once per day (reg_errs_by_model is updated only at end of day!)
        day_prior_b = {
            m: (float(np.median(reg_errs_by_model[m])) if len(reg_errs_by_model[m]) >= 5 else 0.0)
            for m in cands
        }

        for o in by_date[d]:
            sm = getattr(o, "shadow_extremes_c", None)
            if not isinstance(sm, dict):
                continue
            st = str(getattr(o, "station_icao", "") or "").strip().upper()
            obs_y = float(o.observed_extreme_c)
            for m in cands:
                raw_v = sm.get(m)
                if raw_v is None:
                    continue
                fv = float(raw_v)
                if not math.isfinite(fv):
                    continue
                prior_b = day_prior_b[m]
                prev = st_bias_state.get((st, m))
                if prev is not None:
                    p_num, p_den, p_d = prev
                    gap = max(1, (d - p_d).days)
                    fac = decay ** gap
                    c_num = p_num * fac
                    c_den = p_den * fac
                    raw_b = c_num / max(c_den, _EPS)
                    b_causal = (c_den * raw_b + shrk * prior_b) / (c_den + shrk)
                else:
                    b_causal = prior_b
                deb_err = obs_y - (fv + b_causal)
                day_sq_errs.setdefault(m, []).append(deb_err * deb_err)
                day_commits.append((st, m, obs_y - fv))

        for m, sqs in day_sq_errs.items():
            if not sqs:
                continue
            mse_d = sum(sqs) / len(sqs)
            ewma_mse_num[m] += day_weight * mse_d
            ewma_mse_den[m] += day_weight
            obs_days_cnt[m] += 1

        # Commit today's errors AFTER scoring today (strictly causal!)
        for st, m, raw_err in day_commits:
            reg_errs_by_model[m].append(raw_err)
            prev = st_bias_state.get((st, m))
            if prev is not None:
                p_num, p_den, p_d = prev
                gap = max(1, (d - p_d).days)
                fac = decay ** gap
                st_bias_state[(st, m)] = (p_num * fac + raw_err, p_den * fac + 1.0, d)
            else:
                st_bias_state[(st, m)] = (raw_err, 1.0, d)

    eligible = [m for m in cands if obs_days_cnt[m] >= int(min_obs_days) and ewma_mse_den[m] > _EPS]
    if len(eligible) < 2:
        if ada_ck is not None:
            with _CACHE_LOCK:
                if len(_ADAWEATHER_CACHE) >= 256:
                    _ADAWEATHER_CACHE.clear()
                _ADAWEATHER_CACHE[ada_ck] = (global_bias_obs, {})
        return out

    mses = {m: ewma_mse_num[m] / ewma_mse_den[m] for m in eligible}
    min_mse = min(mses.values())
    prior_sum = sum(max(0.05, float(base_weights.get(m, DEFAULT_SHADOW_MODEL_WEIGHTS.get(m, 0.30)))) for m in eligible)
    raw_ada = {
        m: max(0.05, float(base_weights.get(m, DEFAULT_SHADOW_MODEL_WEIGHTS.get(m, 0.30))))
        * math.exp(-float(eta) * (mses[m] - min_mse))
        for m in eligible
    }
    ada_sum = sum(raw_ada.values())
    if ada_sum <= _EPS:
        if ada_ck is not None:
            with _CACHE_LOCK:
                if len(_ADAWEATHER_CACHE) >= 256:
                    _ADAWEATHER_CACHE.clear()
                _ADAWEATHER_CACHE[ada_ck] = (global_bias_obs, {})
        return out

    lam = max(0.0, min(1.0, float(blend_lambda)))
    updates: dict[str, float] = {}
    for m in eligible:
        w_p = max(0.05, float(base_weights.get(m, DEFAULT_SHADOW_MODEL_WEIGHTS.get(m, 0.30))))
        w_a = raw_ada[m] * (prior_sum / ada_sum)
        val = max(0.05, (1.0 - lam) * w_p + lam * w_a)
        out[m] = val
        updates[m] = val
    if ada_ck is not None:
        with _CACHE_LOCK:
            if len(_ADAWEATHER_CACHE) >= 256:
                _ADAWEATHER_CACHE.clear()
            _ADAWEATHER_CACHE[ada_ck] = (global_bias_obs, updates)
    return out
