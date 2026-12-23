"""Autonomous Intraday Nowcast primitives for Stage 5 (MOS/HRRR + METAR dT/dt, cloud, wind & Kalman transition)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from weather_quant.domain.models import EnsembleSnapshot, MetarObservation, Polarity, Station
from weather_quant.probability.student_t_emos import (
    AI_SHADOW_MODELS,
    CONVECTIVE_HIGHRES_MODELS,
    DEFAULT_SHADOW_MODEL_WEIGHTS,
    HIGHRES_SHADOW_MODELS,
    MOS_SHADOW_MODELS,
    SYNOPTIC_SHADOW_MODELS,
    V4_6_3_AI_SHADOW_MODELS,
    V4_6_3_HIGHRES_SHADOW_MODELS,
    region_polarity_key,
)

_EPS = 1e-9
_MAX_SHADOW_AGE_HOURS = 12.0


@dataclass(frozen=True)
class IntradayPriorCurve:
    """Calibrated hourly prior curve combining Old3 trajectories with fresh shadow HighRes/AI/15m/LAMP."""

    mean_curve_c: list[float]
    std_curve_c: list[float]
    used_shadow_models: tuple[str, ...]
    used_minutely_15: bool
    used_lamp: bool


@dataclass(frozen=True)
class IntradayNowcastFeatures:
    """Physical intraday features extracted strictly from Routine METARs prior to decision_time."""

    slope_1h_c_per_h: float | None
    slope_3h_c_per_h: float | None
    slope_residual_c_per_h: float
    cloud_oktas_now: int | None
    cloud_radiation_adj_c: float
    wind_shift_deg: float | None
    wind_speed_jump_kt: float | None
    sigma_inflation_factor: float
    trend_decay_hours: float


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _parse_optional_utc(raw_ts: Any) -> datetime | None:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None
    cleaned = raw_ts.strip().replace(" ", "T")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        return _ensure_utc(datetime.fromisoformat(cleaned))
    except ValueError:
        return None


def _align_shadow_curve_to_day(
    *,
    day_timestamps: Sequence[datetime],
    src_timestamps_raw: Any,
    series_vals: Any,
) -> list[float] | None:
    """Interpolate/align shadow hourly curve onto ``day_timestamps`` when coverage >= 6 hours."""
    if not isinstance(src_timestamps_raw, Sequence) or isinstance(src_timestamps_raw, (str, bytes)):
        return None
    if not isinstance(series_vals, Sequence) or isinstance(series_vals, (str, bytes)):
        return None
    if len(src_timestamps_raw) == 0 or len(series_vals) == 0:
        return None

    pts_t: list[float] = []
    pts_v: list[float] = []
    origin = _ensure_utc(day_timestamps[0])
    for raw_t, raw_v in zip(src_timestamps_raw, series_vals):
        if raw_v is None:
            continue
        dt = _parse_optional_utc(raw_t)
        if dt is None:
            continue
        try:
            v = float(raw_v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            pts_t.append((dt - origin).total_seconds() / 3600.0)
            pts_v.append(v)

    if len(pts_t) < 6:
        return None
    day_hours = np.asarray([(_ensure_utc(t) - origin).total_seconds() / 3600.0 for t in day_timestamps], dtype=np.float64)
    in_day = sum(1 for h in pts_t if day_hours[0] - 1.5 <= h <= day_hours[-1] + 1.5)
    if in_day < 6:
        return None
    order = np.argsort(pts_t)
    aligned = np.interp(day_hours, np.asarray(pts_t, dtype=np.float64)[order], np.asarray(pts_v, dtype=np.float64)[order])
    return [float(x) for x in aligned]


def _blend_weighted_curves(
    curves_by_model: Mapping[str, list[float]],
    models: Sequence[str],
    model_weights: Mapping[str, float],
    n_hours: int,
) -> list[float] | None:
    terms = [
        (curves_by_model[m], max(0.05, float(model_weights.get(m, 0.30))))
        for m in models
        if m in curves_by_model
    ]
    if not terms:
        return None
    w_tot = sum(w for _, w in terms)
    return [
        sum(curve[h] * w for curve, w in terms) / w_tot
        for h in range(n_hours)
    ]


def extract_ai_ensemble_hourly_std_curve(
    ensemble: EnsembleSnapshot,
    day_timestamps: Sequence[datetime],
) -> list[float] | None:
    """Align member-count weighted RMS hourly_std_c from shadow AI ensembles onto day_timestamps."""
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    shadow = meta.get("shadow_models")
    if not isinstance(shadow, dict) or not day_timestamps:
        return None
    ens_dict = shadow.get("ensembles")
    ens_ts = shadow.get("ensemble_timestamps_utc")
    if not isinstance(ens_dict, dict) or not isinstance(ens_ts, list):
        return None

    origin = _ensure_utc(day_timestamps[0])
    day_hours = np.asarray(
        [(_ensure_utc(ts) - origin).total_seconds() / 3600.0 for ts in day_timestamps],
        dtype=np.float64,
    )
    curves: list[np.ndarray] = []
    weights: list[float] = []
    for payload in ens_dict.values():
        if not isinstance(payload, dict):
            continue
        raw_stds = payload.get("hourly_std_c")
        if not isinstance(raw_stds, list) or len(raw_stds) != len(ens_ts):
            continue
        pts_t: list[float] = []
        pts_v: list[float] = []
        for raw_t, raw_v in zip(ens_ts, raw_stds):
            if raw_v is None:
                continue
            dt = _parse_optional_utc(raw_t)
            if dt is None:
                continue
            try:
                fval = float(raw_v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval) and fval > 0.0:
                pts_t.append((dt - origin).total_seconds() / 3600.0)
                pts_v.append(max(0.15, fval))
        if len(pts_t) < 6:
            continue
        order = np.argsort(pts_t)
        aligned = np.interp(
            day_hours,
            np.asarray(pts_t, dtype=np.float64)[order],
            np.asarray(pts_v, dtype=np.float64)[order],
        )
        try:
            m_cnt = max(1.0, float(payload.get("member_count") or 30.0))
        except (TypeError, ValueError):
            m_cnt = 30.0
        curves.append(aligned)
        weights.append(m_cnt)

    if not curves:
        return None
    w_arr = np.asarray(weights, dtype=np.float64)[:, None]
    c_arr = np.stack(curves, axis=0)
    rms = np.sqrt(np.sum(w_arr * (c_arr ** 2), axis=0) / max(float(np.sum(w_arr)), _EPS))
    return [float(x) for x in rms]


def build_intraday_prior_curve(
    *,
    station: Station,
    polarity: Polarity,
    local_date_iso: str,
    day_timestamps: Sequence[datetime],
    bias_trajectories: Sequence[Sequence[float]],
    ensemble: EnsembleSnapshot,
    decision_time: datetime,
    bias_c: float,
    family_weights: tuple[float, ...] | None = None,
    model_weights: Mapping[str, float] | None = None,
    max_shadow_age_hours: float = _MAX_SHADOW_AGE_HOURS,
    apply_minutely_15: bool = True,
    hr_bias_c: float | None = None,
    ai_bias_c: float | None = None,
    mos_bias_c: float | None = None,
    per_model_biases_c: Mapping[str, float] | None = None,
    use_clean_shadow_pools: bool = False,
    include_icon_eu_in_highres: bool = False,
    old3_anchor_remove_c: float = 0.0,
    post_blend_shift_c: float = 0.0,
    blend_ai_hourly_std_weight: float = 0.0,
    skip_legacy_lamp_shift: bool = False,
    use_v4_6_aligned_calibration: bool = False,
    exclude_models: Sequence[str] | frozenset[str] | set[str] | None = None,
    enable_v4_6_3_shadow_models: bool = False,
    replace_icon_d2_with_d2_eps: bool = False,
    enable_ncep_aigefs025_slot: bool = False,
) -> IntradayPriorCurve:
    """Build hourly prior mean/std curves combining Old3 trajectories with fresh HighRes/AI/15m/LAMP."""
    n_members = len(bias_trajectories)
    n_hours = len(day_timestamps)
    old3_mean: list[float] = []
    std_curve: list[float] = []
    for h in range(n_hours):
        col = [float(bias_trajectories[m][h]) for m in range(n_members)]
        m_val = sum(col) / n_members
        var_val = sum((v - m_val) ** 2 for v in col) / n_members
        old3_mean.append(m_val)
        std_curve.append(math.sqrt(var_val))

    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    shadow = meta.get("shadow_models")
    used_models: list[str] = []
    used_m15 = False
    used_lamp = False

    mean_curve = list(old3_mean)
    shadow_fresh = True
    if isinstance(shadow, dict):
        fetched_at = _parse_optional_utc(shadow.get("fetched_at_utc"))
        if fetched_at is not None:
            age_h = (_ensure_utc(decision_time) - fetched_at).total_seconds() / 3600.0
            if age_h > max_shadow_age_hours or age_h < -0.5:
                shadow_fresh = False

    if isinstance(shadow, dict) and shadow_fresh:
        eff_hr_bias = hr_bias_c if hr_bias_c is not None else bias_c
        eff_ai_bias = ai_bias_c if ai_bias_c is not None else bias_c
        eff_mos_bias = mos_bias_c if mos_bias_c is not None else 0.0
        curves_by_model: dict[str, list[float]] = {}
        excluded_set = set(exclude_models) if exclude_models else set()
        hr_dict = shadow.get("highres")
        hr_ts = shadow.get("highres_timestamps_utc")
        if isinstance(hr_dict, dict):
            for m_name, payload in hr_dict.items():
                if not isinstance(payload, dict):
                    continue
                if str(m_name) in excluded_set:
                    continue
                aligned = _align_shadow_curve_to_day(
                    day_timestamps=day_timestamps,
                    src_timestamps_raw=hr_ts,
                    series_vals=payload.get("hourly_c"),
                )
                if aligned is not None:
                    m_key = str(m_name)
                    if use_clean_shadow_pools:
                        if per_model_biases_c is not None and m_key in per_model_biases_c:
                            m_bias = float(per_model_biases_c[m_key])
                        elif m_key in AI_SHADOW_MODELS or (
                            enable_v4_6_3_shadow_models and m_key in V4_6_3_AI_SHADOW_MODELS
                        ):
                            m_bias = eff_ai_bias
                        elif m_key in MOS_SHADOW_MODELS:
                            m_bias = eff_mos_bias
                        else:
                            m_bias = eff_hr_bias
                    else:
                        # Legacy behavior: shift shadow curve by family/station bias
                        m_bias = eff_hr_bias
                    curves_by_model[m_key] = [v + m_bias for v in aligned]
                    used_models.append(m_key)

        ens_dict = shadow.get("ensembles")
        ens_ts = shadow.get("ensemble_timestamps_utc")
        alias = (
            {"ecmwf_aifs025": "ecmwf_aifs025_single"}
            if use_v4_6_aligned_calibration
            else {"ecmwf_aifs025": "ecmwf_aifs025_single", "ncep_aigefs025": "ncep_aigfs025"}
        )
        if isinstance(ens_dict, dict):
            for m_name, payload in ens_dict.items():
                if not isinstance(payload, dict):
                    continue
                if use_v4_6_aligned_calibration and str(m_name) == "ncep_aigefs025" and not enable_ncep_aigefs025_slot:
                    continue
                target_name = alias.get(str(m_name), str(m_name))
                if target_name in excluded_set or str(m_name) in excluded_set:
                    continue
                if not use_clean_shadow_pools and target_name in curves_by_model:
                    continue
                aligned = _align_shadow_curve_to_day(
                    day_timestamps=day_timestamps,
                    src_timestamps_raw=ens_ts,
                    series_vals=payload.get("hourly_mean_c"),
                )
                if aligned is not None:
                    default_ens_bias = (
                        eff_hr_bias
                        if (enable_v4_6_3_shadow_models and target_name in V4_6_3_HIGHRES_SHADOW_MODELS)
                        else eff_ai_bias
                    )
                    ai_m_bias = (
                        float(per_model_biases_c[target_name])
                        if (use_clean_shadow_pools and per_model_biases_c is not None and target_name in per_model_biases_c)
                        else default_ens_bias
                    )
                    shifted_ens = [v + ai_m_bias for v in aligned]
                    if use_clean_shadow_pools and target_name in curves_by_model:
                        det_curve = curves_by_model[target_name]
                        curves_by_model[target_name] = [
                            0.5 * det_curve[h] + 0.5 * shifted_ens[h] for h in range(n_hours)
                        ]
                    else:
                        curves_by_model[target_name] = shifted_ens
                        used_models.append(target_name)

        if (
            enable_v4_6_3_shadow_models
            and replace_icon_d2_with_d2_eps
            and "dwd_icon_d2_eps_ensemble_mean" in curves_by_model
        ):
            curves_by_model.pop("icon_d2", None)

        w_map = model_weights if model_weights is not None else DEFAULT_SHADOW_MODEL_WEIGHTS
        ai_pool = (*AI_SHADOW_MODELS, *V4_6_3_AI_SHADOW_MODELS) if enable_v4_6_3_shadow_models else AI_SHADOW_MODELS
        if enable_ncep_aigefs025_slot:
            ai_pool = (*ai_pool, "ncep_aigefs025")
        if use_clean_shadow_pools:
            base_conv = (
                (*CONVECTIVE_HIGHRES_MODELS, *V4_6_3_HIGHRES_SHADOW_MODELS)
                if enable_v4_6_3_shadow_models
                else CONVECTIVE_HIGHRES_MODELS
            )
            hr_pool = (*base_conv, "icon_eu") if include_icon_eu_in_highres else base_conv
            hr_curve = _blend_weighted_curves(curves_by_model, hr_pool, w_map, n_hours)
            ai_curve = _blend_weighted_curves(curves_by_model, ai_pool, w_map, n_hours)
            if hr_curve is None:
                syn_pool = tuple(
                    m for m in SYNOPTIC_SHADOW_MODELS if not (include_icon_eu_in_highres and m == "icon_eu")
                )
                hr_curve = _blend_weighted_curves(curves_by_model, syn_pool, w_map, n_hours)
            mos_curve = _blend_weighted_curves(curves_by_model, MOS_SHADOW_MODELS, w_map, n_hours)
        else:
            legacy_hr = (
                (*HIGHRES_SHADOW_MODELS, *V4_6_3_HIGHRES_SHADOW_MODELS)
                if enable_v4_6_3_shadow_models
                else HIGHRES_SHADOW_MODELS
            )
            hr_curve = _blend_weighted_curves(curves_by_model, legacy_hr, w_map, n_hours)
            ai_curve = _blend_weighted_curves(curves_by_model, ai_pool, w_map, n_hours)
            mos_curve = None

        w_old3 = float(family_weights[0]) if family_weights else 0.50
        w_hr = float(family_weights[1]) if family_weights else 0.25
        w_ai = float(family_weights[2]) if family_weights else 0.25
        if use_v4_6_aligned_calibration:
            # Cap 6-hourly interpolated AI curve weight in intraday diurnal shape so 1h physical NWP drives dT/dt
            excess_ai = max(0.0, w_ai - 0.22)
            w_ai = min(w_ai, 0.22)
            w_old3 += excess_ai
        w_mos = float(family_weights[3]) if (use_clean_shadow_pools and family_weights and len(family_weights) >= 4) else 0.0
        has_shadow_family = hr_curve is not None or ai_curve is not None or (mos_curve is not None and w_mos > _EPS)
        if has_shadow_family:
            old3_base = (
                [v - old3_anchor_remove_c for v in old3_mean]
                if abs(old3_anchor_remove_c) > _EPS
                else old3_mean
            )
            fam_terms: list[tuple[list[float], float]] = [(old3_base, max(0.0, w_old3))]
            if hr_curve is not None:
                fam_terms.append((hr_curve, max(0.0, w_hr)))
            if ai_curve is not None:
                fam_terms.append((ai_curve, max(0.0, w_ai)))
            if mos_curve is not None and w_mos > _EPS:
                fam_terms.append((mos_curve, max(0.0, w_mos)))
            w_sum = sum(w for _, w in fam_terms)
            if w_sum > _EPS:
                mean_curve = [
                    (sum(c[h] * w for c, w in fam_terms) / w_sum) + post_blend_shift_c
                    for h in range(n_hours)
                ]

        # Incorporate sub-hourly HRRR minutely_15 peak/trough delta against hourly peak so 15m spikes aren't clipped.
        if apply_minutely_15 and isinstance(hr_dict, dict):
            m15_key = "minutely_15_daily_max_c" if polarity == Polarity.HIGHEST else "minutely_15_daily_min_c"
            m15_deltas: list[float] = []
            for m_name, payload in hr_dict.items():
                if str(m_name) not in curves_by_model or not isinstance(payload, dict):
                    continue
                m15_map = payload.get(m15_key)
                if not isinstance(m15_map, dict) or local_date_iso not in m15_map:
                    continue
                try:
                    m15_val = float(m15_map[local_date_iso]) + eff_hr_bias
                except (TypeError, ValueError):
                    continue
                hourly_curve = curves_by_model[str(m_name)]
                hourly_ext = max(hourly_curve) if polarity == Polarity.HIGHEST else min(hourly_curve)
                delta = m15_val - hourly_ext
                if polarity == Polarity.HIGHEST:
                    delta = max(0.0, min(0.8, delta))
                else:
                    delta = min(0.0, max(-0.8, delta))
                m15_deltas.append(delta)
            if m15_deltas:
                used_m15 = True
                avg_delta = sum(m15_deltas) / len(m15_deltas)
                ext_idx = (
                    int(np.argmax(mean_curve)) if polarity == Polarity.HIGHEST else int(np.argmin(mean_curve))
                )
                origin = _ensure_utc(day_timestamps[0])
                ext_hour = (_ensure_utc(day_timestamps[ext_idx]) - origin).total_seconds() / 3600.0
                for h, ts in enumerate(day_timestamps):
                    h_hr = (_ensure_utc(ts) - origin).total_seconds() / 3600.0
                    mean_curve[h] += avg_delta * math.exp(-0.5 * ((h_hr - ext_hour) / 2.0) ** 2)

    # Blend shadow AI ensemble hourly_std_c into std_curve when enabled (v4.5+),
    # using a conservative floor max(s, blended) so underdispersed morning AI spread never narrows Old3.
    if blend_ai_hourly_std_weight > 0.0 and shadow_fresh:
        ai_std_curve = extract_ai_ensemble_hourly_std_curve(ensemble, day_timestamps)
        if ai_std_curve is not None and len(ai_std_curve) == len(std_curve):
            w_ai_s = max(0.0, min(1.0, float(blend_ai_hourly_std_weight)))
            std_curve = [
                max(s, math.sqrt((1.0 - w_ai_s) * (s * s) + w_ai_s * ((1.05 * a) ** 2)))
                for s, a in zip(std_curve, ai_std_curve)
            ]

    # Pull US daytime peak/trough curve gently toward fresh LAMP (LAV) nowcast target when available.
    # Skip when LAMP is already incorporated in Layer 2 post_blend_shift_c to avoid double-shifting.
    lamp_key = "lamp_high_c" if polarity == Polarity.HIGHEST else "lamp_low_c"
    raw_lamp = None if skip_legacy_lamp_shift else meta.get(lamp_key)
    if raw_lamp is not None:
        try:
            lamp_val = float(raw_lamp)
        except (TypeError, ValueError):
            lamp_val = math.nan
        if math.isfinite(lamp_val):
            used_lamp = True
            cur_ext = max(mean_curve) if polarity == Polarity.HIGHEST else min(mean_curve)
            lamp_diff = max(-2.0, min(2.0, lamp_val - cur_ext))
            # Inverse-variance pull capped at 0.25 so extreme outliers cannot overpower NWP physics.
            shift = 0.22 * lamp_diff
            ext_idx = int(np.argmax(mean_curve)) if polarity == Polarity.HIGHEST else int(np.argmin(mean_curve))
            origin = _ensure_utc(day_timestamps[0])
            ext_hour = (_ensure_utc(day_timestamps[ext_idx]) - origin).total_seconds() / 3600.0
            for h, ts in enumerate(day_timestamps):
                h_hr = (_ensure_utc(ts) - origin).total_seconds() / 3600.0
                mean_curve[h] += shift * math.exp(-0.5 * ((h_hr - ext_hour) / 3.0) ** 2)

    _ = (station, region_polarity_key(station, polarity))
    return IntradayPriorCurve(
        mean_curve_c=mean_curve,
        std_curve_c=std_curve,
        used_shadow_models=tuple(sorted(set(used_models))),
        used_minutely_15=used_m15,
        used_lamp=used_lamp,
    )


def _compute_observed_slope(
    obs_points: Sequence[tuple[datetime, float]],
    target_hours_back: float,
    min_hours: float,
    max_hours: float,
) -> tuple[float | None, tuple[datetime, float] | None]:
    if len(obs_points) < 2:
        return None, None
    t_latest, temp_latest = obs_points[-1]
    best_pt: tuple[datetime, float] | None = None
    best_diff = float("inf")
    for ts, temp in obs_points[:-1]:
        dt_h = (t_latest - ts).total_seconds() / 3600.0
        if min_hours <= dt_h <= max_hours:
            diff = abs(dt_h - target_hours_back)
            if diff < best_diff:
                best_diff = diff
                best_pt = (ts, temp)
    if best_pt is None:
        return None, None
    dt_h = (t_latest - best_pt[0]).total_seconds() / 3600.0
    if dt_h <= 0.25:
        return None, None
    return (temp_latest - best_pt[1]) / dt_h, best_pt


def _circular_deg_diff(d1: int, d2: int) -> float:
    raw = abs(d1 - d2) % 360
    return float(min(raw, 360 - raw))


def _resolve_expected_cloud_frac(
    *,
    ensemble: EnsembleSnapshot,
    day_timestamps: Sequence[datetime],
    station_tz: ZoneInfo,
    polarity: Polarity,
    t_latest: datetime,
    peak_utc: datetime,
    align_to_day: bool,
) -> float:
    """Resolve expected cloud fraction for the active local day heating/cooling window."""
    meta = ensemble.metadata if isinstance(ensemble.metadata, dict) else {}
    if align_to_day and day_timestamps:
        shadow = meta.get("shadow_models")
        candidate_pairs: list[tuple[Any, Any]] = []
        if isinstance(shadow, dict):
            candidate_pairs.append((shadow.get("highres_timestamps_utc"), shadow.get("cloud_cover")))
        candidate_pairs.append((meta.get("cloud_cover_timestamps_utc"), meta.get("cloud_cover")))

        day_start = _ensure_utc(day_timestamps[0])
        day_end = _ensure_utc(day_timestamps[-1]) + timedelta(hours=1)
        win_start = max(day_start, t_latest - timedelta(hours=1))
        win_end = min(day_end, peak_utc + timedelta(hours=1))

        for raw_ts, raw_cc in candidate_pairs:
            if (
                not isinstance(raw_ts, Sequence)
                or not isinstance(raw_cc, Sequence)
                or isinstance(raw_ts, (str, bytes))
                or isinstance(raw_cc, (str, bytes))
                or len(raw_ts) != len(raw_cc)
            ):
                continue
            day_pts: list[tuple[datetime, float]] = []
            for ts_item, val in zip(raw_ts, raw_cc):
                if val is None:
                    continue
                ts_utc = _parse_optional_utc(ts_item)
                if ts_utc is None:
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fval) and day_start <= ts_utc < day_end:
                    day_pts.append((ts_utc, fval))
            if not day_pts:
                continue

            peak_pts = [v for ts_u, v in day_pts if win_start <= ts_u <= win_end]
            if peak_pts:
                return max(0.0, min(1.0, (sum(peak_pts) / len(peak_pts)) / 100.0))

            if polarity == Polarity.HIGHEST:
                active_pts = [v for ts_u, v in day_pts if 8 <= ts_u.astimezone(station_tz).hour <= 16]
            else:
                active_pts = [
                    v
                    for ts_u, v in day_pts
                    if ts_u.astimezone(station_tz).hour >= 21 or ts_u.astimezone(station_tz).hour <= 7
                ]
            chosen = active_pts or [v for _, v in day_pts]
            return max(0.0, min(1.0, (sum(chosen) / len(chosen)) / 100.0))

    forecast_cloud_raw = meta.get("cloud_cover")
    if isinstance(forecast_cloud_raw, Sequence) and not isinstance(forecast_cloud_raw, (str, bytes)):
        valid_fc = [float(v) for v in forecast_cloud_raw if v is not None and math.isfinite(float(v))]
        if valid_fc:
            return max(0.0, min(1.0, (sum(valid_fc) / len(valid_fc)) / 100.0))
    return 0.50


def extract_intraday_metar_features(
    *,
    valid_obs: Sequence[MetarObservation],
    obs_temps_c: Sequence[float],
    day_timestamps: Sequence[datetime],
    prior_mean_curve_c: Sequence[float],
    station_tz: ZoneInfo,
    polarity: Polarity,
    ensemble: EnsembleSnapshot,
    align_cloud_cover_to_day: bool = False,
    slope_residual_scale: float = 1.0,
    base_trend_decay_hours: float = 2.5,
) -> IntradayNowcastFeatures:
    """Compute dT/dt slope residual, cloud radiation adjustment, and wind-shift uncertainty factor."""
    obs_points = [(_ensure_utc(obs.observed_at_utc), float(t)) for obs, t in zip(valid_obs, obs_temps_c)]
    origin = _ensure_utc(day_timestamps[0])
    grid_hours = np.asarray([(_ensure_utc(ts) - origin).total_seconds() / 3600.0 for ts in day_timestamps], dtype=np.float64)
    grid_means = np.asarray(prior_mean_curve_c, dtype=np.float64)

    def _prior_at(ts: datetime) -> float:
        h = (_ensure_utc(ts) - origin).total_seconds() / 3600.0
        return float(np.interp(h, grid_hours, grid_means))

    slope_1h, pt_1h = _compute_observed_slope(obs_points, target_hours_back=1.0, min_hours=0.5, max_hours=1.8)
    slope_3h, pt_3h = _compute_observed_slope(obs_points, target_hours_back=3.0, min_hours=1.9, max_hours=4.2)

    t_latest = obs_points[-1][0]
    res_terms: list[tuple[float, float]] = []
    if slope_1h is not None and pt_1h is not None:
        dt1 = (t_latest - pt_1h[0]).total_seconds() / 3600.0
        prior_s1 = (_prior_at(t_latest) - _prior_at(pt_1h[0])) / dt1
        res_terms.append((slope_1h - prior_s1, 0.65))
    if slope_3h is not None and pt_3h is not None:
        dt3 = (t_latest - pt_3h[0]).total_seconds() / 3600.0
        prior_s3 = (_prior_at(t_latest) - _prior_at(pt_3h[0])) / dt3
        res_terms.append((slope_3h - prior_s3, 0.35))

    if res_terms:
        w_tot = sum(w for _, w in res_terms)
        raw_res = sum(v * w for v, w in res_terms) / w_tot
        # Shrink slightly when only 1 slope horizon is available
        shrink = 1.0 if len(res_terms) == 2 else 0.70
        scale_s = max(0.0, min(1.0, float(slope_residual_scale)))
        slope_residual = max(-1.5, min(1.5, raw_res * shrink * scale_s))
    else:
        slope_residual = 0.0

    # Cloud cover effect (routine METAR oktas 0..8, graceful fallback if None)
    latest_obs = valid_obs[-1]
    recent_clouds = [
        o.cloud_cover_oktas
        for o in valid_obs[-3:]
        if o.cloud_cover_oktas is not None
    ]
    cloud_now = (
        round(sum(recent_clouds) / len(recent_clouds))
        if recent_clouds
        else latest_obs.cloud_cover_oktas
    )

    ext_idx = int(np.argmax(grid_means)) if polarity == Polarity.HIGHEST else int(np.argmin(grid_means))
    peak_utc = _ensure_utc(day_timestamps[ext_idx])
    hours_to_peak = (peak_utc - t_latest).total_seconds() / 3600.0
    local_hour = t_latest.astimezone(station_tz).hour

    # Compare observed cloud fraction vs forecast cloud_cover aligned to the active local window
    expected_cloud_frac = _resolve_expected_cloud_frac(
        ensemble=ensemble,
        day_timestamps=day_timestamps,
        station_tz=station_tz,
        polarity=polarity,
        t_latest=t_latest,
        peak_utc=peak_utc,
        align_to_day=align_cloud_cover_to_day,
    )

    cloud_adj = 0.0
    if cloud_now is not None and hours_to_peak > 0.5:
        obs_cloud_frac = max(0.0, min(1.0, float(cloud_now) / 8.0))
        excess_cloud = obs_cloud_frac - expected_cloud_frac
        rem_scale = min(1.0, hours_to_peak / 4.0)
        if polarity == Polarity.HIGHEST and 8 <= local_hour <= 16:
            # Overcast during daytime heating dampens peak upside; clearer sky helps solar heating
            cloud_adj = max(-0.45, min(0.25, -0.55 * excess_cloud * rem_scale))
        elif polarity == Polarity.LOWEST and (local_hour >= 21 or local_hour <= 7):
            # Clear night sky amplifies radiative cooling; overcast insulates
            calm_boost = 1.25 if (latest_obs.wind_speed_kt is not None and latest_obs.wind_speed_kt <= 6) else 1.0
            cloud_adj = max(-0.40, min(0.35, 0.50 * excess_cloud * rem_scale * calm_boost))

    # Wind direction shift & wind speed jump detection (sea breeze / frontal boundary)
    wind_shift_deg: float | None = None
    wind_speed_jump_kt: float | None = None
    prev_wind_obs = [
        o for o in valid_obs[:-1]
        if 0.7 <= (t_latest - _ensure_utc(o.observed_at_utc)).total_seconds() / 3600.0 <= 3.5
    ]
    if prev_wind_obs:
        if (
            latest_obs.wind_dir_deg is not None
            and (latest_obs.wind_speed_kt or 0) >= 4
        ):
            diffs = [
                _circular_deg_diff(latest_obs.wind_dir_deg, o.wind_dir_deg)
                for o in prev_wind_obs
                if o.wind_dir_deg is not None and (o.wind_speed_kt or 0) >= 4
            ]
            if diffs:
                wind_shift_deg = max(diffs)
        if latest_obs.wind_speed_kt is not None:
            spd_diffs = [
                abs(latest_obs.wind_speed_kt - o.wind_speed_kt)
                for o in prev_wind_obs
                if o.wind_speed_kt is not None
            ]
            if spd_diffs:
                wind_speed_jump_kt = float(max(spd_diffs))

    shift_intensity = 0.0
    if wind_shift_deg is not None and wind_shift_deg >= 50.0:
        shift_intensity = max(shift_intensity, min(1.0, (wind_shift_deg - 50.0) / 70.0))
    if wind_speed_jump_kt is not None and wind_speed_jump_kt >= 6.0:
        shift_intensity = max(shift_intensity, min(1.0, (wind_speed_jump_kt - 6.0) / 10.0))

    sigma_inflation = 1.0 + 0.30 * shift_intensity
    trend_decay_h = max(0.5, float(base_trend_decay_hours)) - 0.5 * max(0.5, float(base_trend_decay_hours)) * shift_intensity

    return IntradayNowcastFeatures(
        slope_1h_c_per_h=slope_1h,
        slope_3h_c_per_h=slope_3h,
        slope_residual_c_per_h=slope_residual,
        cloud_oktas_now=cloud_now,
        cloud_radiation_adj_c=cloud_adj,
        wind_shift_deg=wind_shift_deg,
        wind_speed_jump_kt=wind_speed_jump_kt,
        sigma_inflation_factor=sigma_inflation,
        trend_decay_hours=trend_decay_h,
    )


def adjust_future_prior_curves(
    *,
    day_timestamps: Sequence[datetime],
    prior_mean_curve_c: Sequence[float],
    prior_std_curve_c: Sequence[float],
    latest_obs_utc: datetime,
    features: IntradayNowcastFeatures,
) -> tuple[list[float], list[float]]:
    """Apply decaying dT/dt + cloud adjustments and wind-shift std inflation strictly to future hours."""
    adj_mean = [float(v) for v in prior_mean_curve_c]
    adj_std = [float(v) for v in prior_std_curve_c]
    ref_utc = _ensure_utc(latest_obs_utc)

    for idx, ts in enumerate(day_timestamps):
        dt_h = (_ensure_utc(ts) - ref_utc).total_seconds() / 3600.0
        if dt_h <= 0.0:
            continue
        decay = math.exp(-dt_h / max(0.5, features.trend_decay_hours))
        slope_push = features.slope_residual_c_per_h * min(2.5, dt_h) * decay
        cloud_push = features.cloud_radiation_adj_c * (1.0 - math.exp(-dt_h / 1.5)) * math.exp(-max(0.0, dt_h - 2.0) / 5.0)
        adj_mean[idx] += slope_push + cloud_push
        adj_std[idx] *= features.sigma_inflation_factor

    return adj_mean, adj_std


def compute_kalman_nowcast_weight(
    *,
    prior_std_curve_c: Sequence[float],
    simulated_extremes_c: Sequence[float],
    lock_probability: float,
    obs_count: int,
    day_timestamps: Sequence[datetime],
    prior_mean_curve_c: Sequence[float],
    latest_obs_utc: datetime,
    polarity: Polarity,
    soft_early_ramp: bool = False,
    max_pre_close_weight: float = 1.0,
) -> float:
    """Compute smooth inverse-variance Kalman transition weight in [0, 1] from Premarket Prior to Nowcast."""
    has_future_hours = bool(day_timestamps) and _ensure_utc(latest_obs_utc) < _ensure_utc(day_timestamps[-1])
    eff_cap = max(0.05, min(1.0, float(max_pre_close_weight))) if has_future_hours else 1.0
    if lock_probability >= 0.99 or obs_count <= 0:
        return eff_cap if lock_probability >= 0.99 else 0.0

    arr = np.asarray(simulated_extremes_c, dtype=np.float64)
    ext_idx = int(np.argmax(prior_mean_curve_c)) if polarity == Polarity.HIGHEST else int(np.argmin(prior_mean_curve_c))
    eff_prior = max(0.35, float(prior_std_curve_c[ext_idx]) if ext_idx < len(prior_std_curve_c) else 0.35)
    sigma_nowcast = float(np.std(arr)) if len(arr) > 0 else eff_prior
    if sigma_nowcast < 0.05:
        return eff_cap

    resolved_var_share = max(0.0, min(1.0, 1.0 - (sigma_nowcast / eff_prior) ** 2))

    peak_utc = _ensure_utc(day_timestamps[ext_idx])
    day_start = _ensure_utc(day_timestamps[0])
    total_to_peak = max(1.0, (peak_utc - day_start).total_seconds() / 3600.0)
    hours_left = (peak_utc - _ensure_utc(latest_obs_utc)).total_seconds() / 3600.0
    diurnal_progress = max(0.0, min(1.0, 1.0 - (hours_left / total_to_peak)))

    obs_ramp = min(1.0, obs_count / 4.0)
    # Morning (~1 obs far before peak): w ~ 0.05..0.15 (Prior keeps 85-95%); peak/post-peak: w -> 0.78..eff_cap
    structural_ramp = obs_ramp * (0.12 + 0.78 * (diurnal_progress ** 1.5))
    if soft_early_ramp and hours_left > 6.0 and lock_probability < 0.85:
        eff_resolved = resolved_var_share * diurnal_progress
        early_cap = 0.15 if hours_left >= 10.0 else (0.15 + 0.30 * (10.0 - hours_left) / 4.0)
        raw_w = max(eff_resolved, structural_ramp, float(lock_probability))
        return max(0.05, min(eff_cap, early_cap, raw_w))
    return max(0.05, min(eff_cap, max(resolved_var_share, structural_ramp, float(lock_probability))))


def blend_prior_and_nowcast_probs(
    *,
    prior_probs: Sequence[float],
    nowcast_probs: Sequence[float],
    impossible_mask: Sequence[bool],
    nowcast_weight: float,
    use_log_opinion_pool: bool = False,
    log_pool_floor: float = 1e-6,
) -> list[float]:
    """Blend impossible-masked Premarket Student-t prior and Intraday Nowcast probabilities cleanly."""
    n = len(prior_probs)
    if n == 0:
        return []
    possible_indices = [i for i in range(n) if not impossible_mask[i]]
    if not possible_indices:
        return [0.0] * n

    masked_prior = [0.0 if impossible_mask[i] else max(0.0, float(prior_probs[i])) for i in range(n)]
    p_sum = sum(masked_prior)
    if p_sum > _EPS:
        masked_prior = [v / p_sum for v in masked_prior]
    else:
        u = 1.0 / len(possible_indices)
        masked_prior = [u if not impossible_mask[i] else 0.0 for i in range(n)]

    masked_nowcast = [0.0 if impossible_mask[i] else max(0.0, float(nowcast_probs[i])) for i in range(n)]
    n_sum = sum(masked_nowcast)
    if n_sum > _EPS:
        masked_nowcast = [v / n_sum for v in masked_nowcast]
    else:
        masked_nowcast = list(masked_prior)

    w = max(0.0, min(1.0, float(nowcast_weight)))
    if use_log_opinion_pool:
        floor = max(1e-9, float(log_pool_floor))
        blended = [
            0.0
            if impossible_mask[i]
            else (
                (max(floor, masked_prior[i]) ** (1.0 - w))
                * (max(floor, masked_nowcast[i]) ** w)
            )
            for i in range(n)
        ]
    else:
        blended = [
            0.0 if impossible_mask[i] else ((1.0 - w) * masked_prior[i] + w * masked_nowcast[i])
            for i in range(n)
        ]
    tot = sum(blended)
    if tot <= _EPS:
        u = 1.0 / len(possible_indices)
        return [u if not impossible_mask[i] else 0.0 for i in range(n)]
    out = [v / tot for v in blended]
    drift = 1.0 - sum(out)
    if drift != 0.0:
        anchor = max(possible_indices, key=lambda i: out[i])
        out[anchor] = max(0.0, out[anchor] + drift)
    return out
