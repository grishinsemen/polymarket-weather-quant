"""Strictly pre-OOS (<= 2026-11-24) LightGBM atmospheric & boundary-layer residual corrector.

Predicts a bounded mean-shift correction ``delta_mu_c`` on top of EMOS + tsEMOS AR(1) using
only strictly causal features available before ``decision_time``:
- Day-aligned ``cloud_cover_mean`` (already present in EnsembleSnapshot metadata)
- Strictly causal ``lag1_res``, ``prior_obs_minus_mu``, ``delta_obs_temp_24h`` from bias history
- ``ensemble_std_c``, ``model_spread_c``, local ``peak_hour_sin/cos``, ``doy_sin/cos``
- Station geography (``lat``, ``lon``, ``elevation_m``, ``region_code``, ``polarity_is_highest``)
- Optional FREE MOSMIX/NBM atmospheric covariates (``wind_speed_mean``, ``wind_dir_sin/cos``,
  ``relative_humidity_mean``, ``pressure_msl_tendency_24h``), trained with group-dropout so
  missing values degrade cleanly via native LightGBM NaN routing.
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from weather_quant.domain.clock import ensure_utc
from weather_quant.domain.models import EnsembleSnapshot, Polarity, Station
from weather_quant.probability.student_t_emos import region_of_station

logger = logging.getLogger(__name__)

ATMO_LGB_FEATURE_NAMES: tuple[str, ...] = (
    "cloud_cover_mean",
    "lag1_res",
    "prior_obs_minus_mu",
    "delta_obs_temp_24h",
    "ensemble_std_c",
    "model_spread_c",
    "peak_hour_sin",
    "peak_hour_cos",
    "doy_sin",
    "doy_cos",
    "polarity_is_highest",
    "station_lat",
    "station_lon",
    "station_elevation_m",
    "region_code",
    "wind_speed_mean",
    "wind_dir_sin",
    "wind_dir_cos",
    "relative_humidity_mean",
    "pressure_msl_tendency_24h",
)

DEFAULT_ATMO_LGB_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "atmo_residual_lgb_preoos.txt"


@lru_cache(maxsize=4)
def _load_booster(model_path_str: str) -> Any | None:
    path = Path(model_path_str)
    if not path.exists():
        return None
    try:
        import lightgbm as lgb

        # Normalize Windows CRLF line endings so LightGBM's C++ parser never aborts after git checkout.
        model_text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        return lgb.Booster(model_str=model_text)
    except Exception as exc:
        logger.debug("Failed to load LightGBM atmo corrector from %s: %s", path, exc)
        return None


def _extract_day_cloud_cover_mean(
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_tz: str,
) -> float:
    meta = ensemble.metadata or {}
    cc_vals = meta.get("cloud_cover")
    cc_ts = meta.get("cloud_cover_timestamps_utc")
    if isinstance(cc_vals, list) and isinstance(cc_ts, list) and len(cc_vals) == len(cc_ts):
        tz = ZoneInfo(station_tz)
        day_vals: list[float] = []
        for raw_t, raw_v in zip(cc_ts, cc_vals):
            if raw_v is None or not isinstance(raw_t, str):
                continue
            try:
                t_clean = raw_t[:-1] + "+00:00" if raw_t.endswith("Z") else raw_t
                dt_u = datetime.fromisoformat(t_clean)
                if dt_u.tzinfo is None:
                    dt_u = dt_u.replace(tzinfo=timezone.utc)
                if dt_u.astimezone(tz).date() == local_date:
                    day_vals.append(float(raw_v))
            except (TypeError, ValueError):
                continue
        if day_vals:
            return float(sum(day_vals) / len(day_vals))
    return float("nan")


def _extract_optional_atmo_covariates(
    ensemble: EnsembleSnapshot,
    local_date: date,
) -> tuple[float, float, float, float, float]:
    """Extract optional FREE MOSMIX/NBM atmospheric covariates from ``mos_anchors_by_date``."""
    meta = ensemble.metadata or {}
    by_date = meta.get("mos_anchors_by_date")
    if not isinstance(by_date, Mapping):
        return (float("nan"),) * 5
    day_node = by_date.get(local_date.isoformat())
    if not isinstance(day_node, Mapping):
        return (float("nan"),) * 5

    def _pick(*keys: str) -> float:
        for k in keys:
            v = day_node.get(k)
            if v is not None:
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        return fv
                except (TypeError, ValueError):
                    continue
        return float("nan")

    # MOSMIX/NBM wind is stored in m/s; training dataset (Open-Meteo) uses km/h (1 m/s = 3.6 km/h)
    w_ms = _pick("mosmix_atmo_wind_speed_mean_ms", "nbm_atmo_wind_speed_mean_ms")
    wind_kmh = w_ms * 3.6 if math.isfinite(w_ms) else float("nan")
    w_sin = _pick("mosmix_atmo_wind_dir_sin", "nbm_atmo_wind_dir_sin")
    w_cos = _pick("mosmix_atmo_wind_dir_cos", "nbm_atmo_wind_dir_cos")
    rh = _pick("mosmix_atmo_relative_humidity_mean", "nbm_atmo_relative_humidity_mean")
    p_tend = _pick("mosmix_atmo_pressure_msl_tendency_24h", "nbm_atmo_pressure_msl_tendency_24h")
    return wind_kmh, w_sin, w_cos, rh, p_tend


def _extract_causal_bias_features(
    recent_bias_obs: Sequence[Any],
    *,
    station_bias_c: float,
    base_mu_c: float,
    event_local_date: date,
    decision_time: datetime,
) -> tuple[float, float, float]:
    """Extract strictly causal ``(lag1_res, prior_obs_minus_mu, delta_obs_temp_24h)``."""
    dec_u = ensure_utc(decision_time)
    valid: list[tuple[date, float, float]] = []
    for obs in recent_bias_obs:
        obs_at = getattr(obs, "observed_at_utc", None)
        obs_d = getattr(obs, "local_date", None)
        obs_t = getattr(obs, "observed_temp_c", None)
        fc_t = getattr(obs, "forecast_extreme_c", None)
        if obs_at is None or obs_d is None or obs_t is None or fc_t is None:
            continue
        if ensure_utc(obs_at) >= dec_u:
            continue
        if isinstance(obs_d, str):
            try:
                obs_d = date.fromisoformat(obs_d)
            except ValueError:
                continue
        if not isinstance(obs_d, date) or obs_d >= event_local_date:
            continue
        valid.append((obs_d, float(obs_t), float(fc_t)))

    if not valid:
        return float("nan"), float("nan"), float("nan")

    valid.sort(key=lambda x: x[0])
    d1, obs1, fc1 = valid[-1]
    gap1 = (event_local_date - d1).days
    if gap1 > 3:
        return float("nan"), float("nan"), float("nan")

    lag1_res = max(-4.0, min(4.0, (obs1 - fc1) - station_bias_c))
    prior_obs_minus_mu = obs1 - base_mu_c

    delta_24h = float("nan")
    if len(valid) >= 2:
        d2, obs2, _fc2 = valid[-2]
        if 1 <= (d1 - d2).days <= 2:
            delta_24h = obs1 - obs2

    return lag1_res, prior_obs_minus_mu, delta_24h


def build_atmo_feature_vector(
    *,
    station: Station,
    local_date: date,
    polarity: Polarity,
    ensemble: EnsembleSnapshot,
    base_mu_c: float,
    raw_std_c: float,
    peak_utc: datetime | None,
    recent_bias_obs: Sequence[Any],
    station_bias_c: float,
    decision_time: datetime,
) -> np.ndarray:
    """Assemble the exact 20-feature float32 vector matching ``ATMO_LGB_FEATURE_NAMES``."""
    cloud_mean = _extract_day_cloud_cover_mean(ensemble, local_date, station.timezone)
    lag1_res, prior_obs_minus_mu, delta_24h = _extract_causal_bias_features(
        recent_bias_obs,
        station_bias_c=station_bias_c,
        base_mu_c=base_mu_c,
        event_local_date=local_date,
        decision_time=decision_time,
    )
    meta = ensemble.metadata or {}
    spread_raw = meta.get("model_spread_c")
    model_spread = float(spread_raw) if isinstance(spread_raw, (int, float)) and math.isfinite(float(spread_raw)) else float("nan")

    if peak_utc is not None:
        local_hr = ensure_utc(peak_utc).astimezone(ZoneInfo(station.timezone)).hour
        angle = 2.0 * math.pi * (local_hr / 24.0)
        peak_sin, peak_cos = math.sin(angle), math.cos(angle)
    else:
        peak_sin, peak_cos = float("nan"), float("nan")

    doy = local_date.timetuple().tm_yday
    doy_ang = 2.0 * math.pi * (doy / 365.25)
    doy_sin, doy_cos = math.sin(doy_ang), math.cos(doy_ang)

    pol_hi = 1.0 if polarity == Polarity.HIGHEST else 0.0
    reg = region_of_station(station)
    reg_code = 0.0 if reg == "US" else (1.0 if reg == "EU" else 2.0)

    wind_kmh, w_sin, w_cos, rh, p_tend = _extract_optional_atmo_covariates(ensemble, local_date)

    return np.array(
        [
            [
                cloud_mean,
                lag1_res,
                prior_obs_minus_mu,
                delta_24h,
                float(raw_std_c),
                model_spread,
                peak_sin,
                peak_cos,
                doy_sin,
                doy_cos,
                pol_hi,
                float(station.lat),
                float(station.lon),
                float(station.elevation_m),
                reg_code,
                wind_kmh,
                w_sin,
                w_cos,
                rh,
                p_tend,
            ]
        ],
        dtype=np.float32,
    )


def compute_atmo_residual_lgb_shift_c(
    *,
    station: Station,
    local_date: date,
    polarity: Polarity,
    ensemble: EnsembleSnapshot,
    base_mu_c: float,
    raw_std_c: float,
    peak_utc: datetime | None,
    recent_bias_obs: Sequence[Any],
    station_bias_c: float,
    decision_time: datetime,
    weight: float = 0.5,
    clip_c: float = 1.5,
    model_path: Path | str | None = None,
) -> float:
    """Return bounded ``weight * pred_residual_c`` in °C from the pre-OOS LightGBM model."""
    w = float(weight)
    if w <= 0.0:
        return 0.0
    path_str = str(model_path or DEFAULT_ATMO_LGB_MODEL_PATH)
    booster = _load_booster(path_str)
    if booster is None:
        return 0.0
    try:
        x = build_atmo_feature_vector(
            station=station,
            local_date=local_date,
            polarity=polarity,
            ensemble=ensemble,
            base_mu_c=base_mu_c,
            raw_std_c=raw_std_c,
            peak_utc=peak_utc,
            recent_bias_obs=recent_bias_obs,
            station_bias_c=station_bias_c,
            decision_time=decision_time,
        )
        raw_pred = float(booster.predict(x)[0])
        if not math.isfinite(raw_pred):
            return 0.0
        lim = max(0.1, float(clip_c))
        return max(-lim, min(lim, w * raw_pred))
    except Exception as exc:
        logger.debug("Atmo residual LightGBM inference failed: %s", exc)
        return 0.0
