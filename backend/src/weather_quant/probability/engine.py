"""Deep 3-layer Ensemble Probability Engine: Physical Ensemble + Station Bias + Intraday METAR."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
from pydantic import BaseModel
from scipy import special, stats

from weather_quant.domain.clock import Clock, SystemClock, TemporalIntegrityError, assert_before_decision
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    MetarObservation,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.probability.censored_max import simulate_censored_extreme
from weather_quant.probability.intraday_nowcast import (
    adjust_future_prior_curves,
    blend_prior_and_nowcast_probs,
    build_intraday_prior_curve,
    compute_kalman_nowcast_weight,
    extract_intraday_metar_features,
)
from weather_quant.probability.atmo_corrector import compute_atmo_residual_lgb_shift_c
from weather_quant.probability.student_t_emos import (
    ASIA_ONLY_NEW3_MODELS,
    CLEAN_DNWP_AI_MODELS,
    CLEAN_DNWP_HIGHRES_MODELS,
    CLEAN_DNWP_MOS_MODELS,
    CONVECTIVE_HIGHRES_MODELS,
    DEFAULT_REGIONAL_DEBIASED_HET_VAR,
    DEFAULT_REGIONAL_FAMILY_HET_VAR,
    DEFAULT_REGIONAL_FAMILY_WEIGHTS,
    DEFAULT_REGIONAL_NWP_WEIGHTS,
    DEFAULT_SHADOW_MODEL_WEIGHTS,
    MOS_SHADOW_MODELS,
    V4_6_3_AI_SHADOW_MODELS,
    V4_6_3_COLLECT_ONLY_MODELS,
    V4_6_3_HIGHRES_SHADOW_MODELS,
    V4_6_3_OPT_IN_SHADOW_MODELS,
    apply_bucket_temperature_scale,
    compute_adaweather_model_weights,
    compute_debiased_family_details,
    compute_debiased_family_var,
    compute_debiased_per_model_details,
    compute_dtr_kalman_adjustment_c,
    compute_ewma_station_bias,
    compute_ewma_t_mle_scale,
    compute_external_mos_posterior,
    compute_horizon_adjusted_family_weights,
    compute_horizon_sigma_multiplier,
    compute_nbp_relative_spread_scale,
    compute_phys_ai_mean_and_var,
    compute_shadow_slot_ewma_bias,
    compute_tsemos_ar1_shift_c,
    compute_weighted_nwp_mean_and_var,
    extract_ai_ensemble_daily_std_c,
    extract_forecast_dtr_c,
    extract_minutely_15_peak_delta_c,
    extract_phys_ai_family_means,
    extract_shadow_model_extremes_c,
    extract_taf_shadow_slot_c,
    has_weighted_nwp_means,
    map_shash_cdf_to_probabilities,
    map_student_t_cdf_to_probabilities,
    phase0_drop1_models_for,
    phase2_d0_excluded_models_for,
    region5_of_station,
    region_of_station,
    region_polarity_key,
    solve_weighted_t_mle_location,
)

if TYPE_CHECKING:
    from weather_quant.storage.database import Database

DEFAULT_MODEL_VERSION = "ensemble-3layer-v1"
DEFAULT_SPREAD_INFLATION = 1.50
DEFAULT_BIAS_SHRINKAGE_DAYS = 6.0
DEFAULT_SCALE_SHRINKAGE_DAYS = 6.0
Z_P90 = 1.2815515655446004
MIN_FULL_LOCAL_DAY_HOURS = 23


def bias_premarket_cutoff_utc(
    local_date: date,
    station_tz: ZoneInfo | timezone,
) -> datetime:
    """Canonical local 00:00 + 2h UTC cutoff shared by archive history loader and bias engine."""
    return (
        datetime(local_date.year, local_date.month, local_date.day, 0, 0, tzinfo=station_tz)
        .astimezone(timezone.utc)
        + timedelta(hours=2)
    )


def covered_local_dates_from_timestamps(
    timestamps_utc: Sequence[datetime],
    station_tz: ZoneInfo | timezone,
    *,
    min_hours: int = MIN_FULL_LOCAL_DAY_HOURS,
) -> set[date]:
    """Return local dates with at least *min_hours* hourly timestamps in *station_tz*."""
    day_counts: dict[date, int] = {}
    for ts in timestamps_utc:
        d_ts = (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(station_tz).date()
        day_counts[d_ts] = day_counts.get(d_ts, 0) + 1
    return {d_ts for d_ts, cnt in day_counts.items() if cnt >= min_hours}


def select_bias_candidates_by_local_date(
    candidates: Sequence[tuple[datetime, Sequence[datetime], Any]],
    *,
    station_tz: ZoneInfo | timezone,
    select_freshest_premarket: bool,
    target_dates: set[date] | None = None,
    decision_time_utc: datetime | None = None,
    min_hours: int = MIN_FULL_LOCAL_DAY_HOURS,
) -> dict[date, Any]:
    """Select one historical ensemble candidate per local_date using the canonical engine rule.

    Each candidate is ``(ingested_at_utc, hourly_timestamps_utc, payload)`` where ``payload`` has
    already been verified to contain non-empty member temperatures.
    """
    if not candidates:
        return {}
    decision_utc: datetime | None = None
    if decision_time_utc is not None:
        decision_utc = (
            decision_time_utc
            if decision_time_utc.tzinfo
            else decision_time_utc.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)

    ordered = sorted(
        candidates,
        key=lambda item: (
            item[0] if item[0].tzinfo else item[0].replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc),
    )
    selected: dict[date, Any] = {}
    if select_freshest_premarket:
        cutoffs: dict[date, datetime] = (
            {d: bias_premarket_cutoff_utc(d, station_tz) for d in target_dates}
            if target_dates is not None
            else {}
        )
        remaining: set[date] | None = set(target_dates) if target_dates is not None else None
        for ingested_raw, timestamps_utc, payload in reversed(ordered):
            if remaining is not None and not remaining:
                break
            if not timestamps_utc:
                continue
            s_ingested = (
                ingested_raw if ingested_raw.tzinfo else ingested_raw.replace(tzinfo=timezone.utc)
            ).astimezone(timezone.utc)
            if decision_utc is not None and s_ingested >= decision_utc:
                continue
            covered_days = covered_local_dates_from_timestamps(
                timestamps_utc, station_tz, min_hours=min_hours
            )
            for d in covered_days:
                if remaining is not None:
                    if d not in remaining:
                        continue
                    cutoff = cutoffs[d]
                    if s_ingested <= cutoff:
                        selected[d] = payload
                        remaining.remove(d)
                else:
                    if d in selected:
                        continue
                    cutoff = cutoffs.get(d)
                    if cutoff is None:
                        cutoff = bias_premarket_cutoff_utc(d, station_tz)
                        cutoffs[d] = cutoff
                    if s_ingested <= cutoff:
                        selected[d] = payload
    else:
        remaining_early: set[date] | None = set(target_dates) if target_dates is not None else None
        for _ingested_raw, timestamps_utc, payload in ordered:
            if remaining_early is not None and not remaining_early:
                break
            if not timestamps_utc:
                continue
            covered_days = covered_local_dates_from_timestamps(
                timestamps_utc, station_tz, min_hours=min_hours
            )
            for d in covered_days:
                if remaining_early is not None:
                    if d in remaining_early:
                        selected[d] = payload
                        remaining_early.remove(d)
                elif d not in selected:
                    selected[d] = payload
    return selected


def ensemble_covers_local_date(
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_timezone: str,
    *,
    min_hours: int = MIN_FULL_LOCAL_DAY_HOURS,
) -> bool:
    """Return True if *ensemble* contains at least *min_hours* hourly timestamps on *local_date*."""
    if not ensemble.hourly_timestamps_utc:
        return False
    try:
        station_tz = ZoneInfo(station_timezone)
    except Exception:
        return True
    count = sum(
        1
        for ts in ensemble.hourly_timestamps_utc
        if (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(station_tz).date()
        == local_date
    )
    return count >= min_hours


@dataclass(frozen=True)
class PremarketLayer2State:
    """Calibrated Layer 2 premarket state shared by live inference and calibration audits."""

    raw_mean_c: float
    raw_std_c: float
    forecast_ref_c: float
    forecast_ref_std_c: float
    bias_c: float
    scale: float
    mu_c: float
    sigma_c: float
    p10_c: float
    p50_c: float
    p90_c: float
    student_t_nu: float | None
    student_t_scale: float | None
    bias_probs: list[float]
    bias_trajectories: list[list[float]]
    bias_extremes_c: list[float]
    old3_bias_c: float | None = None
    debiased_old3_c: float | None = None
    hr_bias_c: float | None = None
    ai_bias_c: float | None = None
    mos_bias_c: float | None = None
    model_biases_c: dict[str, float] | None = None
    post_blend_shift_c: float = 0.0

    def pit(self, actual_extreme_c: float) -> float:
        """Compute Probability Integral Transform P(Y <= actual_extreme_c) under the Layer 2 distribution."""
        if self.student_t_nu is not None and self.student_t_scale is not None:
            return float(
                special.stdtr(
                    self.student_t_nu,
                    (actual_extreme_c - self.mu_c) / max(1e-6, self.student_t_scale),
                )
            )
        arr = np.asarray(self.bias_extremes_c, dtype=np.float64)
        return float(np.mean(arr <= actual_extreme_c))


class DailyBiasObservation(BaseModel):
    """Historical forecast vs verified Routine METAR extreme pair for Station Bias MOS."""

    local_date: date
    forecast_extreme_c: float
    observed_extreme_c: float
    forecast_std_c: float | None = None
    observed_at_utc: datetime | None = None
    is_routine: bool = True
    raw_forecast_extreme_c: float | None = None
    raw_forecast_std_c: float | None = None
    old3_extreme_c: float | None = None
    highres_extreme_c: float | None = None
    ai_extreme_c: float | None = None
    shadow_extremes_c: dict[str, float] | None = None
    station_icao: str | None = None
    forecast_dtr_c: float | None = None
    wn3_dtr_c: float | None = None
    wn3_spread_c: float | None = None


def to_event_unit(temp_c: float, unit: Literal["C", "F"]) -> float:
    return temp_c * 9.0 / 5.0 + 32.0 if unit == "F" else temp_c


def round_half_up(value: float) -> int:
    """Round to nearest integer, with exact .5 rounded up toward +infinity.

    Matches Polymarket Aviation Weather Center settlement rules across all °C and °F markets
    (e.g. +16.5 -> +17, -1.7 -> -2, -8.5 -> -8, and -22.5°C == -8.5°F -> -8°F).
    """
    return int(math.floor(value + 0.5 + 1e-12))


def round_half_away(value: float) -> int:
    """Compatibility alias delegating to Polymarket half-up settlement rounding."""
    return round_half_up(value)


def bucket_effective_bounds(bucket: Bucket) -> tuple[float, float, bool]:
    """Return (low, high, is_integer_grid) continuous interval for a Bucket in its native unit."""
    bounds = [b for b in (bucket.lower_bound, bucket.upper_bound) if b is not None]
    is_integer = all(float(b).is_integer() for b in bounds)
    if is_integer:
        low = bucket.lower_bound - 0.5 if bucket.lower_bound is not None else -math.inf
        high = bucket.upper_bound + 0.5 if bucket.upper_bound is not None else math.inf
    else:
        low = bucket.lower_bound if bucket.lower_bound is not None else -math.inf
        high = bucket.upper_bound if bucket.upper_bound is not None else math.inf
    return low, high, is_integer


def _fahrenheit_int_min_tenth_c(target_f: int) -> float:
    """Smallest 0.1°C tenth whose half-up °F conversion rounds to >= target_f."""
    approx_k = int(math.floor(((target_f - 0.5 - 32.0) * 5.0 / 9.0) * 10.0)) - 3
    k = approx_k
    while round_half_up((k / 10.0) * 9.0 / 5.0 + 32.0) < target_f:
        k += 1
    return k / 10.0


def _fahrenheit_int_max_tenth_c(target_f: int) -> float:
    """Largest 0.1°C tenth whose half-up °F conversion rounds to <= target_f."""
    approx_k = int(math.ceil(((target_f + 0.5 - 32.0) * 5.0 / 9.0) * 10.0)) + 3
    k = approx_k
    while round_half_up((k / 10.0) * 9.0 / 5.0 + 32.0) > target_f:
        k -= 1
    return k / 10.0


def bucket_effective_bounds_c(
    bucket: Bucket,
    *,
    remark_tenths_enabled: bool = True,
) -> tuple[float, float, bool]:
    """Return exact continuous (low_c, high_c, is_integer_grid) interval in °C.

    For US integer °F Buckets with Routine METAR ``RMK`` tenths (0.1°C), this computes
    exact quantization bounds ``[c_min - 0.05, c_max + 0.05)`` capturing the 18°F cycle
    asymmetry where every 9th 2°F bucket spans 1.20°C (12 tenths) instead of 1.10°C (11 tenths).
    """
    low_native, high_native, is_integer = bucket_effective_bounds(bucket)
    if bucket.unit == "C":
        return low_native, high_native, is_integer

    if is_integer and remark_tenths_enabled:
        low_c = (
            round(_fahrenheit_int_min_tenth_c(int(bucket.lower_bound)) - 0.05, 6)
            if bucket.lower_bound is not None
            else -math.inf
        )
        high_c = (
            round(_fahrenheit_int_max_tenth_c(int(bucket.upper_bound)) + 0.05, 6)
            if bucket.upper_bound is not None
            else math.inf
        )
        return low_c, high_c, True

    low_c = (low_native - 32.0) * 5.0 / 9.0 if math.isfinite(low_native) else -math.inf
    high_c = (high_native - 32.0) * 5.0 / 9.0 if math.isfinite(high_native) else math.inf
    return low_c, high_c, is_integer


def map_extremes_c_to_probabilities(
    extremes_c: Sequence[float],
    buckets: Sequence[Bucket],
    impossible_mask: Sequence[bool],
    *,
    remark_tenths_enabled: bool = True,
    smoothing_alpha: float = 0.001,
) -> list[float]:
    """Map continuous °C extremes onto Bucket slices using exact °C/°F quantization bounds."""
    n_buckets = len(buckets)
    if n_buckets == 0:
        return []

    bounds = [
        bucket_effective_bounds_c(b, remark_tenths_enabled=remark_tenths_enabled)
        for b in buckets
    ]
    possible_indices = [i for i in range(n_buckets) if not impossible_mask[i]]

    if not possible_indices:
        anchor = sorted(extremes_c)[len(extremes_c) // 2] if extremes_c else 0.0
        best_idx = min(range(n_buckets), key=lambda i: bucket_distance(anchor, bounds[i][0], bounds[i][1]))
        return [1.0 if i == best_idx else 0.0 for i in range(n_buckets)]

    counts = [0.0] * n_buckets
    if extremes_c:
        for val in extremes_c:
            matching = [
                i
                for i in possible_indices
                if bounds[i][0] <= val < bounds[i][1]
            ]
            if matching:
                share = 1.0 / len(matching)
                for idx in matching:
                    counts[idx] += share
            else:
                nearest = min(
                    possible_indices,
                    key=lambda i: bucket_distance(val, bounds[i][0], bounds[i][1]),
                )
                counts[nearest] += 1.0
        total_members = float(len(extremes_c))
    else:
        total_members = 1.0
        uniform = 1.0 / len(possible_indices)
        for idx in possible_indices:
            counts[idx] = uniform

    probs = [0.0] * n_buckets
    for idx in possible_indices:
        probs[idx] = (counts[idx] / total_members) + smoothing_alpha

    total_prob = sum(probs)
    if total_prob <= 0.0:
        uniform = 1.0 / len(possible_indices)
        return [uniform if not impossible_mask[i] else 0.0 for i in range(n_buckets)]

    normalized = [p / total_prob if not impossible_mask[i] else 0.0 for i, p in enumerate(probs)]
    drift = 1.0 - sum(normalized)
    if drift != 0.0:
        anchor_idx = max(possible_indices, key=lambda i: normalized[i])
        normalized[anchor_idx] = max(0.0, normalized[anchor_idx] + drift)
    return normalized


def bucket_distance(value: float, low: float, high: float) -> float:
    if value < low:
        return low - value
    if value >= high:
        return value - high
    return 0.0


def map_extremes_to_probabilities(
    extremes_unit: Sequence[float],
    buckets: Sequence[Bucket],
    impossible_mask: Sequence[bool],
    smoothing_alpha: float = 0.001,
) -> list[float]:
    """Map continuous extremes onto Bucket slices, apply calibrated smoothing, normalize to 1.0."""
    n_buckets = len(buckets)
    if n_buckets == 0:
        return []

    bounds = [bucket_effective_bounds(b) for b in buckets]
    possible_indices = [i for i in range(n_buckets) if not impossible_mask[i]]

    if not possible_indices:
        # Degenerate safeguard: concentrate on bucket closest to median extreme
        anchor = sorted(extremes_unit)[len(extremes_unit) // 2] if extremes_unit else 0.0
        best_idx = min(range(n_buckets), key=lambda i: bucket_distance(anchor, bounds[i][0], bounds[i][1]))
        return [1.0 if i == best_idx else 0.0 for i in range(n_buckets)]

    counts = [0.0] * n_buckets
    if extremes_unit:
        for val in extremes_unit:
            matching = [
                i
                for i in possible_indices
                if bounds[i][0] <= val < bounds[i][1]
            ]
            if matching:
                share = 1.0 / len(matching)
                for idx in matching:
                    counts[idx] += share
            else:
                nearest = min(
                    possible_indices,
                    key=lambda i: bucket_distance(val, bounds[i][0], bounds[i][1]),
                )
                counts[nearest] += 1.0
        total_members = float(len(extremes_unit))
    else:
        total_members = 1.0
        uniform = 1.0 / len(possible_indices)
        for idx in possible_indices:
            counts[idx] = uniform

    probs = [0.0] * n_buckets
    for idx in possible_indices:
        probs[idx] = (counts[idx] / total_members) + smoothing_alpha

    total_prob = sum(probs)
    if total_prob <= 0.0:
        uniform = 1.0 / len(possible_indices)
        return [uniform if not impossible_mask[i] else 0.0 for i in range(n_buckets)]

    normalized = [p / total_prob if not impossible_mask[i] else 0.0 for i, p in enumerate(probs)]
    # Fix any IEEE-754 rounding drift on the highest-probability possible bucket
    drift = 1.0 - sum(normalized)
    if drift != 0.0:
        anchor_idx = max(possible_indices, key=lambda i: normalized[i])
        normalized[anchor_idx] = max(0.0, normalized[anchor_idx] + drift)
    return normalized


@lru_cache(maxsize=16)
def _load_warmstart_bias_models(
    path_str: str, mtime_ns: int
) -> tuple[dict[str, tuple[DailyBiasObservation, ...]], dict[str, tuple[DailyBiasObservation, ...]]]:
    """Parse and cache pre-validated DailyBiasObservation tuples keyed by '{ICAO}_{POL}' and polarity."""
    del mtime_ns
    p = Path(path_str)
    if not p.exists():
        return {}, {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}
    if not isinstance(raw, dict):
        return {}, {}
    by_key: dict[str, tuple[DailyBiasObservation, ...]] = {}
    by_pol: dict[str, list[DailyBiasObservation]] = {}
    for cache_key, items in raw.items():
        if not isinstance(items, list):
            continue
        cache_icao = str(cache_key).split("_", 1)[0].strip().upper()
        parsed: list[DailyBiasObservation] = []
        for raw_item in items:
            obs = DailyBiasObservation.model_validate(raw_item)
            updates: dict[str, Any] = {}
            if obs.observed_at_utc is not None and obs.observed_at_utc.tzinfo is None:
                updates["observed_at_utc"] = obs.observed_at_utc.replace(tzinfo=timezone.utc)
            if obs.station_icao is None and cache_icao:
                updates["station_icao"] = cache_icao
            if updates:
                obs = obs.model_copy(update=updates)
            parsed.append(obs)
        by_key[str(cache_key)] = tuple(parsed)
        pol = str(cache_key).rsplit("_", 1)[-1]
        by_pol.setdefault(pol, []).extend(parsed)
    return by_key, {k: tuple(v) for k, v in by_pol.items()}


DEFAULT_LAYER0_WARMSTART_PARQUET = ".scratch/brain-v463/backfill_90d_48stations.parquet"
LAYER0_WARMSTART_NEW_MODEL_SLOTS: frozenset[str] = frozenset(
    {
        "dwd_aicon_global_native",
        "google_weathernext2_ensemble_mean",
        "dwd_icon_d2_eps_ensemble_mean",
        "ecmwf_aifs025_ensemble_mean",
    }
)


@lru_cache(maxsize=8)
def _load_layer0_warmstart_parquet(
    path_str: str,
    mtime_ns: int,
    nwp_weights_key: tuple[tuple[str, tuple[float, float, float]], ...],
    drop_gfs_by_r5_pol: bool,
) -> tuple[dict[str, tuple[DailyBiasObservation, ...]], dict[str, tuple[DailyBiasObservation, ...]]]:
    """Load strictly read-only Phase 0 backfill Parquet into leak-free DailyBiasObservation tuples."""
    del mtime_ns
    p = Path(path_str)
    if not p.exists():
        return {}, {}
    try:
        import pyarrow.parquet as pq

        tbl = pq.read_table(
            p,
            columns=[
                "station_icao",
                "region3",
                "region5",
                "timezone",
                "local_date",
                "polarity",
                "model",
                "forecast_c",
                "actual_c",
            ],
        )
    except Exception:
        return {}, {}

    nwp_w_map = dict(nwp_weights_key)
    grouped: dict[tuple[str, str, date], dict[str, Any]] = {}
    st_list = tbl.column("station_icao").to_pylist()
    r3_list = tbl.column("region3").to_pylist()
    r5_list = tbl.column("region5").to_pylist()
    tz_list = tbl.column("timezone").to_pylist()
    ld_list = tbl.column("local_date").to_pylist()
    pol_list = tbl.column("polarity").to_pylist()
    mod_list = tbl.column("model").to_pylist()
    fc_list = tbl.column("forecast_c").to_pylist()
    act_list = tbl.column("actual_c").to_pylist()
    del tbl

    for st_raw, r3_raw, r5_raw, tz_raw, ld_raw, pol_raw, mod_raw, fc_raw, act_raw in zip(
        st_list, r3_list, r5_list, tz_list, ld_list, pol_list, mod_list, fc_list, act_list
    ):
        if fc_raw is None or act_raw is None:
            continue
        fc_v = float(fc_raw)
        act_v = float(act_raw)
        if not (math.isfinite(fc_v) and math.isfinite(act_v)):
            continue
        st = str(st_raw).strip().upper()
        pol = str(pol_raw).strip().upper()
        ld = ld_raw if isinstance(ld_raw, date) else date.fromisoformat(str(ld_raw)[:10])
        gkey = (st, pol, ld)
        rec = grouped.get(gkey)
        if rec is None:
            rec = {
                "r3": str(r3_raw).strip().upper(),
                "r5": str(r5_raw).strip().upper(),
                "tz": str(tz_raw).strip() or "UTC",
                "actual_c": act_v,
                "models": {},
            }
            grouped[gkey] = rec
        rec["models"][str(mod_raw)] = fc_v

    # Compute causal daily forecast DTR (old3 HIGHEST - old3 LOWEST) per (station, local_date)
    old3_by_st_day_pol: dict[tuple[str, date, str], float] = {}
    for (st, pol, ld), rec in grouped.items():
        mdict = rec["models"]
        rp_k = f"{rec['r3']}_{pol}"
        w_e, w_g, w_i = nwp_w_map.get(rp_k, DEFAULT_REGIONAL_NWP_WEIGHTS.get(rp_k, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)))
        drop_gfs = False
        if drop_gfs_by_r5_pol:
            r5 = rec["r5"]
            if (r5, pol) in {
                ("US", "HIGHEST"),
                ("US", "LOWEST"),
                ("EU", "LOWEST"),
                ("UK", "HIGHEST"),
                ("ASIA/COASTAL", "LOWEST"),
                ("SOUTH/OTHER", "LOWEST"),
            }:
                drop_gfs = True
        terms: list[tuple[float, float]] = []
        if "ecmwf_ifs025" in mdict:
            terms.append((mdict["ecmwf_ifs025"], w_e))
        if "gfs_seamless" in mdict and not drop_gfs:
            terms.append((mdict["gfs_seamless"], w_g))
        if "icon_seamless" in mdict:
            terms.append((mdict["icon_seamless"], w_i))
        if terms:
            w_s = sum(w for _, w in terms)
            o3 = sum(v * w for v, w in terms) / max(w_s, 1e-9)
            old3_by_st_day_pol[(st, ld, pol)] = o3

    by_key_lists: dict[str, list[DailyBiasObservation]] = {}
    by_pol_lists: dict[str, list[DailyBiasObservation]] = {}
    tz_cache: dict[str, ZoneInfo | timezone] = {}

    for (st, pol, ld), rec in sorted(grouped.items()):
        mdict: dict[str, float] = rec["models"]
        o3 = old3_by_st_day_pol.get((st, ld, pol))
        if o3 is None:
            o3 = sum(mdict.values()) / max(1, len(mdict))
        tz_name = rec["tz"]
        tz_obj = tz_cache.get(tz_name)
        if tz_obj is None:
            try:
                tz_obj = ZoneInfo(tz_name)
            except Exception:
                tz_obj = timezone.utc
            tz_cache[tz_name] = tz_obj
        # Mark observation available strictly at the end of local_date (23:59:59 local -> UTC)
        obs_utc = datetime(ld.year, ld.month, ld.day, 23, 59, 59, tzinfo=tz_obj).astimezone(timezone.utc)
        hi_o3 = old3_by_st_day_pol.get((st, ld, "HIGHEST"))
        lo_o3 = old3_by_st_day_pol.get((st, ld, "LOWEST"))
        dtr_val = max(0.0, hi_o3 - lo_o3) if (hi_o3 is not None and lo_o3 is not None) else None
        shadow_only = {
            k: round(float(v), 4)
            for k, v in mdict.items()
            if k not in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless")
        }
        obs = DailyBiasObservation(
            local_date=ld,
            forecast_extreme_c=round(float(o3), 4),
            observed_extreme_c=float(rec["actual_c"]),
            forecast_std_c=None,
            observed_at_utc=obs_utc,
            is_routine=True,
            raw_forecast_extreme_c=round(float(o3), 4),
            raw_forecast_std_c=None,
            old3_extreme_c=round(float(o3), 4),
            highres_extreme_c=None,
            ai_extreme_c=None,
            shadow_extremes_c=shadow_only or None,
            station_icao=st,
            forecast_dtr_c=round(float(dtr_val), 4) if dtr_val is not None else None,
        )
        ck = f"{st}_{pol}"
        by_key_lists.setdefault(ck, []).append(obs)
        by_pol_lists.setdefault(pol, []).append(obs)

    return (
        {k: tuple(v) for k, v in by_key_lists.items()},
        {k: tuple(v) for k, v in by_pol_lists.items()},
    )


GEE_WN3_SLOT_NAME = "gee_wn3_0p05deg"
GEE_WN3_COLLECTION_0P05DEG = "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg"
DEFAULT_WN3_WARMSTART_PATH = "data/models/gee_wn3_0p05deg_warmstart_2026-12-22.json"


def _is_wn3_0p05deg_collection(raw_collection_id: Any) -> bool:
    if not isinstance(raw_collection_id, str):
        return False
    cid = raw_collection_id.strip()
    return (
        cid == GEE_WN3_COLLECTION_0P05DEG
        or cid.endswith("/weathernext_3_0_0_0p05deg")
        or cid == "weathernext_3_0_0_0p05deg"
    )


def _parse_utc_iso(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=timezone.utc) if raw.tzinfo is None else raw.astimezone(timezone.utc)
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def extract_wn3_gee_extreme_c(
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_timezone: str,
    polarity: Polarity,
    *,
    decision_time_utc: datetime | None = None,
) -> float | None:
    """Extract strictly causal GEE WeatherNext 3 (0.05 deg) daily extreme from ``ensemble.metadata['weathernext3_gee']``."""
    meta = ensemble.metadata or {}
    payload = meta.get("weathernext3_gee")
    if not isinstance(payload, Mapping):
        return None
    if not _is_wn3_0p05deg_collection(payload.get("collection_id")):
        return None

    dec_utc = _parse_utc_iso(decision_time_utc) if decision_time_utc is not None else None

    # 1a. Strictly causal multi-cycle replay path: pick freshest cycle with ingestion_time_utc <= dec_utc
    daily_cycles = payload.get("daily_cycles_c")
    if isinstance(daily_cycles, Mapping):
        cycle_list = daily_cycles.get(local_date.isoformat())
        if isinstance(cycle_list, Sequence) and not isinstance(cycle_list, (str, bytes)):
            key = "tmax_mean_c" if polarity == Polarity.HIGHEST else "tmin_mean_c"
            best_ing: datetime | None = None
            best_val: float | None = None
            for entry in cycle_list:
                if not isinstance(entry, Mapping):
                    continue
                ing_dt = _parse_utc_iso(entry.get("ingestion_time_utc"))
                if dec_utc is not None and (ing_dt is None or ing_dt > dec_utc):
                    continue
                raw_v = entry.get(key)
                if raw_v is None:
                    continue
                try:
                    fv = float(raw_v)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv):
                    continue
                if best_ing is None or (ing_dt is not None and ing_dt >= best_ing):
                    best_ing = ing_dt
                    best_val = fv
            if best_val is not None:
                return best_val

    # 1b. Live path FIRST: hourly_temp_c map from WeatherNextGeeShadowFeed (requires >= 18h + diurnal core)
    hourly = payload.get("hourly_temp_c")
    if isinstance(hourly, Mapping) and hourly:
        ing_dt = _parse_utc_iso(payload.get("ingestion_time_utc"))
        if dec_utc is None or ing_dt is None or ing_dt <= dec_utc:
            try:
                tz = ZoneInfo(station_timezone)
            except Exception:
                tz = timezone.utc
            day_means: list[float] = []
            day_p50: list[float] = []
            mean_hours: set[int] = set()
            p50_hours: set[int] = set()
            for iso_ts, stats_map in hourly.items():
                if not isinstance(stats_map, Mapping):
                    continue
                dt = _parse_utc_iso(iso_ts)
                if dt is None:
                    continue
                local_dt = dt.astimezone(tz)
                if local_dt.date() != local_date:
                    continue
                m_v = stats_map.get("mean", stats_map.get("value"))
                if m_v is not None:
                    try:
                        fm = float(m_v)
                        if math.isfinite(fm):
                            day_means.append(fm)
                            mean_hours.add(local_dt.hour)
                    except (TypeError, ValueError):
                        pass
                p50_v = stats_map.get("p50")
                if p50_v is not None:
                    try:
                        fp = float(p50_v)
                        if math.isfinite(fp):
                            day_p50.append(fp)
                            p50_hours.add(local_dt.hour)
                    except (TypeError, ValueError):
                        pass
            if day_means:
                primary = day_means
                covered_hours = mean_hours
            else:
                primary = day_p50
                covered_hours = p50_hours
            required_core = {13, 14, 15, 16} if polarity == Polarity.HIGHEST else {4, 5, 6, 7}
            if len(covered_hours) >= 18 and required_core.issubset(covered_hours):
                return max(primary) if polarity == Polarity.HIGHEST else min(primary)

    # 2. Fallback path: pre-extracted causal daily_extremes_c keyed by YYYY-MM-DD (preserves day D after 06Z/12Z intraday refresh)
    daily_map = payload.get("daily_extremes_c")
    if isinstance(daily_map, Mapping):
        day_entry = daily_map.get(local_date.isoformat())
        if isinstance(day_entry, Mapping):
            entry_cid = day_entry.get("collection_id") or payload.get("collection_id")
            if not _is_wn3_0p05deg_collection(entry_cid):
                return None
            ing_dt = _parse_utc_iso(day_entry.get("ingestion_time_utc") or payload.get("ingestion_time_utc"))
            if dec_utc is not None and ing_dt is not None and ing_dt > dec_utc:
                return None
            key = "tmax_mean_c" if polarity == Polarity.HIGHEST else "tmin_mean_c"
            raw_v = day_entry.get(key)
            if raw_v is not None:
                try:
                    fv = float(raw_v)
                    if math.isfinite(fv):
                        return fv
                except (TypeError, ValueError):
                    pass
    return None


def extract_wn3_gee_dtr_and_spread_c(
    ensemble: EnsembleSnapshot,
    local_date: date,
    station_timezone: str,
    polarity: Polarity,
    *,
    decision_time_utc: datetime | None = None,
) -> tuple[float | None, float | None]:
    """Extract strictly causal GEE WN3 (0.05 deg) ``(dtr_c, spread_c)`` without extra RPCs.

    - ``dtr_c = tmax_mean_c - tmin_mean_c`` (requires both finite and ``tmax >= tmin``).
    - ``spread_c = p90 - p10`` for *polarity* (requires both finite and ``p90 > p10``).
    Returns ``(None, None)`` or partial ``None`` on missing/non-causal data so callers fall back cleanly.
    """
    meta = ensemble.metadata or {}
    payload = meta.get("weathernext3_gee")
    if not isinstance(payload, Mapping):
        return None, None
    if not _is_wn3_0p05deg_collection(payload.get("collection_id")):
        return None, None

    dec_utc = _parse_utc_iso(decision_time_utc) if decision_time_utc is not None else None
    p10_key = "tmax_p10_c" if polarity == Polarity.HIGHEST else "tmin_p10_c"
    p90_key = "tmax_p90_c" if polarity == Polarity.HIGHEST else "tmin_p90_c"

    def _safe_f(val: Any) -> float | None:
        if val is None:
            return None
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    def _from_summary(entry: Mapping[str, Any]) -> tuple[float | None, float | None]:
        tmax_m = _safe_f(entry.get("tmax_mean_c"))
        tmin_m = _safe_f(entry.get("tmin_mean_c"))
        dtr_v = (tmax_m - tmin_m) if (tmax_m is not None and tmin_m is not None and tmax_m >= tmin_m) else None
        q10 = _safe_f(entry.get(p10_key))
        q90 = _safe_f(entry.get(p90_key))
        sp_v = (q90 - q10) if (q10 is not None and q90 is not None and q90 > q10) else None
        return dtr_v, sp_v

    # 1a. Strictly causal multi-cycle replay path
    daily_cycles = payload.get("daily_cycles_c")
    if isinstance(daily_cycles, Mapping):
        cycle_list = daily_cycles.get(local_date.isoformat())
        if isinstance(cycle_list, Sequence) and not isinstance(cycle_list, (str, bytes)):
            best_ing: datetime | None = None
            best_entry: Mapping[str, Any] | None = None
            for entry in cycle_list:
                if not isinstance(entry, Mapping):
                    continue
                ing_dt = _parse_utc_iso(entry.get("ingestion_time_utc"))
                if dec_utc is not None and (ing_dt is None or ing_dt > dec_utc):
                    continue
                if best_ing is None or (ing_dt is not None and ing_dt >= best_ing):
                    best_ing = ing_dt
                    best_entry = entry
            if best_entry is not None:
                return _from_summary(best_entry)

    # 1b. Live path: hourly_temp_c map (requires >= 18h + both diurnal cores for DTR, polarity core for spread)
    hourly = payload.get("hourly_temp_c")
    if isinstance(hourly, Mapping) and hourly:
        ing_dt = _parse_utc_iso(payload.get("ingestion_time_utc"))
        if dec_utc is None or ing_dt is None or ing_dt <= dec_utc:
            try:
                tz = ZoneInfo(station_timezone)
            except Exception:
                tz = timezone.utc
            day_means: list[float] = []
            day_p10: list[float] = []
            day_p90: list[float] = []
            mean_hours: set[int] = set()
            q_hours: set[int] = set()
            for iso_ts, stats_map in hourly.items():
                if not isinstance(stats_map, Mapping):
                    continue
                dt = _parse_utc_iso(iso_ts)
                if dt is None:
                    continue
                local_dt = dt.astimezone(tz)
                if local_dt.date() != local_date:
                    continue
                fm = _safe_f(stats_map.get("mean", stats_map.get("value")))
                if fm is not None:
                    day_means.append(fm)
                    mean_hours.add(local_dt.hour)
                fp10 = _safe_f(stats_map.get("p10"))
                fp90 = _safe_f(stats_map.get("p90"))
                if fp10 is not None and fp90 is not None:
                    day_p10.append(fp10)
                    day_p90.append(fp90)
                    q_hours.add(local_dt.hour)
            hi_core = {13, 14, 15, 16}
            lo_core = {4, 5, 6, 7}
            dtr_v: float | None = None
            if len(mean_hours) >= 18 and hi_core.issubset(mean_hours) and lo_core.issubset(mean_hours):
                dtr_raw = max(day_means) - min(day_means)
                if dtr_raw >= 0.0:
                    dtr_v = dtr_raw
            req_core = hi_core if polarity == Polarity.HIGHEST else lo_core
            sp_v: float | None = None
            if len(q_hours) >= 18 and req_core.issubset(q_hours):
                ext_p90 = max(day_p90) if polarity == Polarity.HIGHEST else min(day_p90)
                ext_p10 = max(day_p10) if polarity == Polarity.HIGHEST else min(day_p10)
                if ext_p90 > ext_p10:
                    sp_v = ext_p90 - ext_p10
            if dtr_v is not None or sp_v is not None:
                return dtr_v, sp_v

    # 2. Fallback path: pre-extracted causal daily_extremes_c
    daily_map = payload.get("daily_extremes_c")
    if isinstance(daily_map, Mapping):
        day_entry = daily_map.get(local_date.isoformat())
        if isinstance(day_entry, Mapping):
            entry_cid = day_entry.get("collection_id") or payload.get("collection_id")
            if not _is_wn3_0p05deg_collection(entry_cid):
                return None, None
            ing_dt = _parse_utc_iso(day_entry.get("ingestion_time_utc") or payload.get("ingestion_time_utc"))
            if dec_utc is not None and ing_dt is not None and ing_dt > dec_utc:
                return None, None
            return _from_summary(day_entry)

    return None, None


@lru_cache(maxsize=4)
def _load_wn3_warmstart_c2_cache(
    path_str: str,
    mtime_ns: int,
) -> tuple[tuple[str, date, float, float, float, datetime], ...]:
    """Load optional causal LOWEST (icao, local_date, dtr_c, spread_c, err_c, observed_at_utc) rows from WN3 warmstart."""
    del mtime_ns
    p = Path(path_str)
    if not p.exists():
        return ()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return ()
    if not isinstance(raw, Mapping):
        return ()
    rows: list[tuple[str, date, float, float, float, datetime]] = []
    for row in raw.get("observations", ()):
        if not isinstance(row, Mapping):
            continue
        if str(row.get("polarity") or "").strip().upper() != "LOWEST":
            continue
        icao = str(row.get("station_icao") or "").strip().upper()
        ld_s = str(row.get("local_date") or "").strip()
        dtr_r, sp_r, err_r = row.get("dtr_c"), row.get("spread_c"), row.get("err_c")
        if not icao or not ld_s or dtr_r is None or sp_r is None or err_r is None:
            continue
        try:
            ld = date.fromisoformat(ld_s)
            dtr_f, sp_f, err_f = float(dtr_r), float(sp_r), float(err_r)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(dtr_f) and math.isfinite(sp_f) and math.isfinite(err_f)) or dtr_f < 0.0 or sp_f <= 0.0:
            continue
        obs_utc = _parse_utc_iso(row.get("observed_at_utc")) or datetime(
            ld.year, ld.month, ld.day, 23, 59, 59, tzinfo=timezone.utc
        )
        rows.append((icao, ld, dtr_f, sp_f, err_f, obs_utc))
    return tuple(rows)


@lru_cache(maxsize=4)
def _load_wn3_warmstart_cache(
    path_str: str,
    mtime_ns: int,
) -> tuple[
    dict[tuple[str, str], tuple[tuple[date, float, datetime], ...]],
    dict[tuple[str, str], tuple[tuple[date, float, datetime], ...]],
    dict[tuple[str, str], float],
]:
    """Load strictly isolated GEE WN3 warmstart bias errors (observed - wn3_pred).

    Returns ``(by_station_pol, by_region_pol, regional_prior_fallback)`` where each entry
    is a tuple of ``(local_date, err_c, observed_at_utc)``. Never merged into base model slots.
    """
    del mtime_ns
    p = Path(path_str)
    if not p.exists():
        return {}, {}, {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}, {}
    if not isinstance(raw, Mapping):
        return {}, {}, {}

    by_st: dict[tuple[str, str], list[tuple[date, float, datetime]]] = {}
    by_reg: dict[tuple[str, str], list[tuple[date, float, datetime]]] = {}
    for row in raw.get("observations", ()):
        if not isinstance(row, Mapping):
            continue
        icao = str(row.get("station_icao") or "").strip().upper()
        reg = str(row.get("region3") or "").strip().upper()
        pol = str(row.get("polarity") or "").strip().upper()
        ld_s = str(row.get("local_date") or "").strip()
        err_raw = row.get("err_c")
        if not icao or not pol or not ld_s or err_raw is None:
            continue
        try:
            ld = date.fromisoformat(ld_s[:10])
            err_v = float(err_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(err_v):
            continue
        obs_utc = _parse_utc_iso(row.get("observed_at_utc")) or datetime(
            ld.year, ld.month, ld.day, 23, 59, 59, tzinfo=timezone.utc
        )
        by_st.setdefault((icao, pol), []).append((ld, err_v, obs_utc))
        if reg:
            by_reg.setdefault((reg, pol), []).append((ld, err_v, obs_utc))

    priors: dict[tuple[str, str], float] = {}
    raw_priors = raw.get("regional_prior_bias_c")
    if isinstance(raw_priors, Mapping):
        for k, v in raw_priors.items():
            if not isinstance(k, str) or "_" not in k:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                reg_part, pol_part = k.rsplit("_", 1)
                priors[(reg_part.strip().upper(), pol_part.strip().upper())] = fv

    return (
        {k: tuple(sorted(v, key=lambda x: x[0])) for k, v in by_st.items()},
        {k: tuple(sorted(v, key=lambda x: x[0])) for k, v in by_reg.items()},
        priors,
    )


class EnsembleProbabilityEngine:
    """Deep 3-layer calibrated Fair Probability engine.

    Layer 1: Local-date physical extreme extraction from ~120 ensemble trajectories.
    Layer 2: Rolling 30-45 day Station Bias mean offset and dispersion scaling.
    Layer 3: Intraday Routine METAR impossible-bucket zeroing and residual drift conditioning.
    """

    def __init__(
        self,
        smoothing_alpha: float = 0.001,
        bias_window_days: int = 45,
        intraday_decay_hours: float = 6.0,
        obs_noise_c: float = 0.4,
        default_spread_inflation: float = DEFAULT_SPREAD_INFLATION,
        use_censored_max: bool = False,
        mos_anchor_weight: float = 0.30,
        distribution_mode: Literal["histogram", "student_t_cdf"] = "histogram",
        student_t_df: float = 7.0,
        bias_half_life_days: float | None = None,
        scale_half_life_days: float | None = None,
        use_regional_nwp_weights: bool = False,
        regional_nwp_weights: Mapping[str, Sequence[float]] | None = None,
        regional_het_var: Mapping[str, Sequence[float]] | None = None,
        warmstart_bias_path: str | None = None,
        bias_shrinkage_days: float = DEFAULT_BIAS_SHRINKAGE_DAYS,
        use_robust_t_bias: bool = False,
        mos_sigma_shrink_strength: float = 0.0,
        align_warmstart_bias_basis: bool = False,
        use_shadow_phys_ai: bool = False,
        regional_family_weights: Mapping[str, Sequence[float]] | None = None,
        shadow_model_weights: Mapping[str, float] | None = None,
        use_intraday_nowcast: bool = False,
        use_family_variance: bool = False,
        regional_family_het_var: Mapping[str, Sequence[float]] | None = None,
        use_per_family_debias: bool = False,
        use_horizon_sigma_scaling: bool = False,
        horizon_sigma_ref_hours: float = 36.0,
        horizon_sigma_floor: float = 0.70,
        ai_ensemble_spread_weight: float = 0.0,
        use_premarket_minutely_15: bool = False,
        use_v4_1_censored_max: bool = False,
        use_unbiased_intraday_prior: bool = False,
        use_freshest_premarket_bias: bool = False,
        align_cloud_cover_to_day: bool = False,
        use_per_model_debias: bool = False,
        use_diurnal_censored_max: bool = False,
        use_v4_4_calibration: bool = False,
        include_icon_eu_in_eu_highres: bool = False,
        use_horizon_family_weights: bool = False,
        use_lamp_taf_anchors: bool = False,
        max_pre_close_nowcast_weight: float = 1.0,
        use_v4_5_intraday_nowcast: bool = False,
        use_v4_6_aligned_calibration: bool = False,
        use_direct_nwp_override: bool = False,
        use_premarket_d1_boundary: bool = False,
        ai_spread_aifs51_only: bool = False,
        regional_shadow_model_weights: Mapping[str, Mapping[str, float]] | None = None,
        dedupe_nbm_anchor: bool = False,
        skip_legacy_lamp_shift: bool | None = None,
        use_log_opinion_nowcast_blend: bool = False,
        d1_boundary_corr: float = 0.0,
        bucket_temperature_scale: float = 1.0,
        use_shash_cdf: bool = False,
        shash_params_by_polarity: Mapping[str, Sequence[float]] | None = None,
        use_d1_boundary_v2: bool = False,
        use_clean_direct_nwp_slots: bool = False,
        use_direct_nwp_anchor: bool = False,
        bucket_temperature_scale_by_season: Mapping[str, float] | None = None,
        use_tsemos_ar1: bool = False,
        tsemos_ar1_phi_by_segment: Mapping[str, float] | None = None,
        use_nbp_rel_spread: bool = False,
        nbp_rel_spread_alpha: float = 0.35,
        nbp_rel_spread_ref_span_c: float = 2.78,
        use_atmo_residual_lgb: bool = False,
        atmo_residual_weight: float = 0.5,
        atmo_residual_clip_c: float = 1.5,
        enable_asia_mosmix_anchor: bool = False,
        enable_asia_new3_models: bool = False,
        enable_v4_6_3_shadow_models: bool = False,
        enable_phase2_d0_allowlist: bool = False,
        # Phase 1 v4.6.3 opt-in flags (all default False -> bitwise parity with v4.6.2b/c)
        enable_phase0_drop1_cleanup: bool = False,
        enable_asia_aicon_only: bool = False,
        enable_ncep_aigefs025_slot: bool = False,
        enable_layer0_warmstart: bool = False,
        layer0_warmstart_parquet_path: str | None = None,
        us_lowest_lamp_unc_c: float | None = None,
        enable_intl_taf_anchor: bool = False,
        enable_dtr_kalman_bias: bool = False,
        dtr_kalman_min_obs: int = 14,
        dtr_kalman_max_abs_beta: float = 0.15,
        enable_adaweather_online_weights: bool = False,
        adaweather_eta: float = 0.35,
        adaweather_lambda: float = 0.40,
        adaweather_gamma: float = 0.96,
        adaweather_min_obs_days: int = 14,
        # Proposal 5.1: strictly opt-in GEE WeatherNext 3 (0.05 deg) overlay (default False -> 0-diff)
        enable_wn3_gee_overlay: bool = False,
        wn3_gee_weight: float = 0.0,
        wn3_gee_weights: Mapping[str, float] | None = None,
        wn3_gee_bias_half_life_days: float = 8.0,
        wn3_gee_bias_shrinkage_days: float = 4.5,
        wn3_gee_warmstart_path: str | None = None,
        # C2 Zero-RPC center-mu improvements (all strictly opt-in, default False -> bitwise 0-diff)
        enable_post_wn3_ar1: bool = False,
        post_wn3_ar1_phi_by_polarity: Mapping[str, float] | None = None,
        post_wn3_ar1_clip_c: float = 1.5,
        enable_wn3_lowest_dtr_spread_corrector: bool = False,
        wn3_lowest_dtr_spread_lambda_station: float = 30.0,
        wn3_lowest_dtr_spread_lambda_prior: float = 200.0,
        wn3_lowest_dtr_spread_min_global_obs: int = 30,
        wn3_lowest_dtr_spread_clip_c: float = 1.5,
        wn3_c2_dtr_warmstart_path: str | None = None,
        # v5-beta1 strictly opt-in physical safeguards (default False -> bitwise 0-diff)
        enable_wn3_tail_guard: bool = False,
        wn3_tail_guard_tau: float = 0.75,
        wn3_tail_guard_polarities: Sequence[str] | None = None,
        enable_us_midnight_cold_front_anchor_guard: bool = False,
        us_midnight_cold_front_min_excess_c: float = 2.0,
    ) -> None:
        self.smoothing_alpha = smoothing_alpha
        self.bias_window_days = bias_window_days
        self.intraday_decay_hours = intraday_decay_hours
        self.obs_noise_c = obs_noise_c
        self.default_spread_inflation = max(1.0, float(default_spread_inflation))
        self.use_censored_max = use_censored_max
        self.mos_anchor_weight = max(0.0, min(0.6, float(mos_anchor_weight)))
        self.distribution_mode: Literal["histogram", "student_t_cdf"] = (
            "student_t_cdf" if distribution_mode == "student_t_cdf" else "histogram"
        )
        self.student_t_df = max(2.5, float(student_t_df))
        self.bias_half_life_days = float(bias_half_life_days) if bias_half_life_days is not None else None
        self.scale_half_life_days = float(scale_half_life_days) if scale_half_life_days is not None else None
        self.use_regional_nwp_weights = bool(use_regional_nwp_weights)
        self.bias_shrinkage_days = max(0.5, float(bias_shrinkage_days))
        self.use_robust_t_bias = bool(use_robust_t_bias)
        self.mos_sigma_shrink_strength = max(0.0, min(1.0, float(mos_sigma_shrink_strength)))
        self.align_warmstart_bias_basis = bool(align_warmstart_bias_basis)
        self.use_shadow_phys_ai = bool(use_shadow_phys_ai)
        self.use_intraday_nowcast = bool(use_intraday_nowcast)
        self.use_family_variance = bool(use_family_variance)
        self.use_per_family_debias = bool(use_per_family_debias)
        self.use_horizon_sigma_scaling = bool(use_horizon_sigma_scaling)
        self.horizon_sigma_ref_hours = max(1.0, float(horizon_sigma_ref_hours))
        self.horizon_sigma_floor = max(0.40, min(1.0, float(horizon_sigma_floor)))
        self.ai_ensemble_spread_weight = max(0.0, min(0.5, float(ai_ensemble_spread_weight)))
        self.use_premarket_minutely_15 = bool(use_premarket_minutely_15)
        self.use_v4_1_censored_max = bool(use_v4_1_censored_max)
        self.use_unbiased_intraday_prior = bool(use_unbiased_intraday_prior)
        self.use_freshest_premarket_bias = bool(use_freshest_premarket_bias)
        self.align_cloud_cover_to_day = bool(align_cloud_cover_to_day)
        self.use_per_model_debias = bool(use_per_model_debias)
        self.use_diurnal_censored_max = bool(use_diurnal_censored_max)
        self.use_v4_4_calibration = bool(use_v4_4_calibration)
        self.include_icon_eu_in_eu_highres = bool(include_icon_eu_in_eu_highres)
        self.use_horizon_family_weights = bool(use_horizon_family_weights)
        self.use_lamp_taf_anchors = bool(use_lamp_taf_anchors)
        self.max_pre_close_nowcast_weight = max(0.50, min(1.0, float(max_pre_close_nowcast_weight)))
        self.use_v4_5_intraday_nowcast = bool(use_v4_5_intraday_nowcast)
        self.use_v4_6_aligned_calibration = bool(use_v4_6_aligned_calibration)
        self.enable_asia_mosmix_anchor = bool(enable_asia_mosmix_anchor)
        self.enable_asia_new3_models = bool(enable_asia_new3_models)
        self.enable_v4_6_3_shadow_models = bool(enable_v4_6_3_shadow_models)
        self.enable_phase2_d0_allowlist = bool(enable_phase2_d0_allowlist)
        self.enable_phase0_drop1_cleanup = bool(enable_phase0_drop1_cleanup)
        self.enable_asia_aicon_only = bool(enable_asia_aicon_only)
        self.enable_ncep_aigefs025_slot = bool(enable_ncep_aigefs025_slot)
        self.enable_layer0_warmstart = bool(enable_layer0_warmstart)
        self.layer0_warmstart_parquet_path: str | None = (
            str(layer0_warmstart_parquet_path)
            if layer0_warmstart_parquet_path
            else (DEFAULT_LAYER0_WARMSTART_PARQUET if enable_layer0_warmstart else None)
        )
        self.us_lowest_lamp_unc_c: float | None = (
            float(us_lowest_lamp_unc_c) if us_lowest_lamp_unc_c is not None else None
        )
        self.enable_intl_taf_anchor = bool(enable_intl_taf_anchor)
        self.enable_dtr_kalman_bias = bool(enable_dtr_kalman_bias)
        self.dtr_kalman_min_obs = max(5, int(dtr_kalman_min_obs))
        self.dtr_kalman_max_abs_beta = max(0.01, min(0.5, float(dtr_kalman_max_abs_beta)))
        self.enable_adaweather_online_weights = bool(enable_adaweather_online_weights)
        self.adaweather_eta = max(0.01, min(2.0, float(adaweather_eta)))
        self.adaweather_lambda = max(0.0, min(1.0, float(adaweather_lambda)))
        self.adaweather_gamma = max(0.5, min(0.999, float(adaweather_gamma)))
        self.adaweather_min_obs_days = max(5, int(adaweather_min_obs_days))
        self.enable_wn3_gee_overlay = bool(enable_wn3_gee_overlay)
        self.wn3_gee_weight = max(0.0, min(1.0, float(wn3_gee_weight)))
        self.wn3_gee_weights: dict[str, float] | None = (
            {str(k).strip().upper(): max(0.0, min(1.0, float(v))) for k, v in wn3_gee_weights.items()}
            if wn3_gee_weights
            else None
        )
        self.wn3_gee_bias_half_life_days = max(1.0, float(wn3_gee_bias_half_life_days))
        self.wn3_gee_bias_shrinkage_days = max(0.5, float(wn3_gee_bias_shrinkage_days))
        self.wn3_gee_warmstart_path: str | None = (
            str(wn3_gee_warmstart_path)
            if wn3_gee_warmstart_path
            else (DEFAULT_WN3_WARMSTART_PATH if enable_wn3_gee_overlay else None)
        )
        self._cache_lock = threading.Lock()
        self._wn3_bias_cache: dict[tuple[Any, ...], float] = {}
        self._wn3_c2_prior_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list[tuple[float, float, float]]]] | None] = {}
        self._wn3_c2_dtr_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.enable_post_wn3_ar1 = bool(enable_post_wn3_ar1)
        self.post_wn3_ar1_phi_by_polarity: dict[str, float] = (
            {str(k).strip().upper(): max(0.0, min(0.5, float(v))) for k, v in post_wn3_ar1_phi_by_polarity.items()}
            if post_wn3_ar1_phi_by_polarity
            else {"HIGHEST": 0.0, "LOWEST": 0.18}
        )
        self.post_wn3_ar1_clip_c = max(0.1, min(3.0, float(post_wn3_ar1_clip_c)))
        self.enable_wn3_lowest_dtr_spread_corrector = bool(enable_wn3_lowest_dtr_spread_corrector)
        self.wn3_lowest_dtr_spread_lambda_station = max(1.0, float(wn3_lowest_dtr_spread_lambda_station))
        self.wn3_lowest_dtr_spread_lambda_prior = max(1.0, float(wn3_lowest_dtr_spread_lambda_prior))
        self.wn3_lowest_dtr_spread_min_global_obs = max(5, int(wn3_lowest_dtr_spread_min_global_obs))
        self.wn3_lowest_dtr_spread_clip_c = max(0.1, min(3.0, float(wn3_lowest_dtr_spread_clip_c)))
        self.wn3_c2_dtr_warmstart_path: str | None = (
            str(wn3_c2_dtr_warmstart_path) if wn3_c2_dtr_warmstart_path else None
        )
        self.enable_wn3_tail_guard = bool(enable_wn3_tail_guard)
        self.wn3_tail_guard_tau = max(0.25, min(2.0, float(wn3_tail_guard_tau)))
        self.wn3_tail_guard_polarities: frozenset[str] = (
            frozenset(str(p).strip().upper() for p in wn3_tail_guard_polarities if str(p).strip())
            if wn3_tail_guard_polarities is not None
            else frozenset({"HIGHEST"})
        )
        self.enable_us_midnight_cold_front_anchor_guard = bool(enable_us_midnight_cold_front_anchor_guard)
        self.us_midnight_cold_front_min_excess_c = max(0.5, float(us_midnight_cold_front_min_excess_c))
        self.use_direct_nwp_override = bool(use_direct_nwp_override)
        self.use_premarket_d1_boundary = bool(use_premarket_d1_boundary)
        self.ai_spread_aifs51_only = bool(ai_spread_aifs51_only)
        self.dedupe_nbm_anchor = bool(dedupe_nbm_anchor)
        self.skip_legacy_lamp_shift: bool | None = (
            bool(skip_legacy_lamp_shift) if skip_legacy_lamp_shift is not None else None
        )
        self.use_log_opinion_nowcast_blend = bool(use_log_opinion_nowcast_blend)
        self.d1_boundary_corr = max(0.0, min(0.95, float(d1_boundary_corr)))
        self.bucket_temperature_scale = (
            max(0.25, min(3.0, float(bucket_temperature_scale)))
            if bucket_temperature_scale > 0.0
            else 1.0
        )
        self.use_shash_cdf = bool(use_shash_cdf)
        self.use_d1_boundary_v2 = bool(use_d1_boundary_v2)
        self.use_clean_direct_nwp_slots = bool(use_clean_direct_nwp_slots)
        self.use_direct_nwp_anchor = bool(use_direct_nwp_anchor)
        self.use_tsemos_ar1 = bool(use_tsemos_ar1)
        self.tsemos_ar1_phi_by_segment: dict[str, float] | None = (
            {str(k).strip().upper(): float(v) for k, v in tsemos_ar1_phi_by_segment.items()}
            if tsemos_ar1_phi_by_segment
            else None
        )
        self.use_nbp_rel_spread = bool(use_nbp_rel_spread)
        self.nbp_rel_spread_alpha = max(0.0, min(0.8, float(nbp_rel_spread_alpha)))
        self.nbp_rel_spread_ref_span_c = max(0.5, float(nbp_rel_spread_ref_span_c))
        self.use_atmo_residual_lgb = bool(use_atmo_residual_lgb)
        self.atmo_residual_weight = max(0.0, min(1.5, float(atmo_residual_weight)))
        self.atmo_residual_clip_c = max(0.1, min(3.0, float(atmo_residual_clip_c)))
        self.bucket_temperature_scale_by_season: dict[str, float] | None = (
            {
                str(k).strip().upper(): max(0.25, min(3.0, float(v)))
                for k, v in bucket_temperature_scale_by_season.items()
                if float(v) > 0.0
            }
            if bucket_temperature_scale_by_season
            else None
        )
        self.shash_params_by_polarity: dict[str, tuple[float, float, float]] = {}
        if shash_params_by_polarity:
            for pk, vals in shash_params_by_polarity.items():
                if len(vals) >= 2:
                    s_mult = float(vals[2]) if len(vals) >= 3 else 1.0
                    self.shash_params_by_polarity[str(pk).strip().upper()] = (
                        float(vals[0]),
                        max(0.25, float(vals[1])),
                        max(0.4, min(2.0, s_mult)),
                    )
        self.regional_nwp_weights: dict[str, tuple[float, float, float]] = (
            {
                str(k): (float(v[0]), float(v[1]), float(v[2]))
                for k, v in regional_nwp_weights.items()
                if len(v) >= 3
            }
            if regional_nwp_weights is not None
            else dict(DEFAULT_REGIONAL_NWP_WEIGHTS)
        )
        self.regional_family_weights: dict[str, tuple[float, ...]] = (
            {
                str(k): tuple(float(x) for x in v[:4])
                for k, v in regional_family_weights.items()
                if len(v) >= 3
            }
            if regional_family_weights is not None
            else dict(DEFAULT_REGIONAL_FAMILY_WEIGHTS)
        )
        self.shadow_model_weights: dict[str, float] = (
            {str(k): float(v) for k, v in shadow_model_weights.items()}
            if shadow_model_weights is not None
            else dict(DEFAULT_SHADOW_MODEL_WEIGHTS)
        )
        self.regional_shadow_model_weights: dict[str, dict[str, float]] | None = (
            {
                str(rk): {str(mk): float(mv) for mk, mv in mdict.items()}
                for rk, mdict in regional_shadow_model_weights.items()
                if isinstance(mdict, Mapping)
            }
            if regional_shadow_model_weights is not None
            else None
        )
        self.regional_het_var: dict[str, tuple[float, float]] = (
            {
                str(k): (float(v[0]), float(v[1]))
                for k, v in regional_het_var.items()
                if len(v) >= 2
            }
            if regional_het_var is not None
            else dict(DEFAULT_REGIONAL_DEBIASED_HET_VAR)
        )
        self.regional_family_het_var: dict[str, tuple[float, float, float]] = (
            {
                str(k): (float(v[0]), float(v[1]), float(v[2]))
                for k, v in regional_family_het_var.items()
                if len(v) >= 3
            }
            if regional_family_het_var is not None
            else dict(DEFAULT_REGIONAL_FAMILY_HET_VAR)
        )
        self.warmstart_bias_path = str(warmstart_bias_path) if warmstart_bias_path else None
        self._warmstart_prewarmed: bool = False
        self._merged_global_cache: dict[tuple[Any, ...], tuple[Sequence[DailyBiasObservation], tuple[DailyBiasObservation, ...]]] = {}
        self._merged_station_cache: dict[tuple[Any, ...], tuple[Sequence[DailyBiasObservation], tuple[DailyBiasObservation, ...]]] = {}

    @property
    def warmstart_prewarmed(self) -> bool:
        return self._warmstart_prewarmed

    def prewarm_warmstart_caches(self) -> None:
        """Populate @lru_cache warmstart JSON/Parquet tables off the event loop before hot-path evaluation."""
        if self._warmstart_prewarmed:
            return
        if self.warmstart_bias_path:
            p = Path(self.warmstart_bias_path)
            if p.exists():
                try:
                    mtime_ns = p.stat().st_mtime_ns
                except OSError:
                    mtime_ns = -1
                if mtime_ns >= 0:
                    _load_warmstart_bias_models(self.warmstart_bias_path, mtime_ns)
        if self.enable_layer0_warmstart and self.layer0_warmstart_parquet_path:
            lp = Path(self.layer0_warmstart_parquet_path)
            if not lp.is_absolute() and not lp.exists():
                cand_lp = Path(__file__).resolve().parents[4] / lp
                if cand_lp.exists():
                    lp = cand_lp
            if lp.exists():
                try:
                    l_mtime = lp.stat().st_mtime_ns
                except OSError:
                    l_mtime = -1
                if l_mtime >= 0:
                    nwp_key = tuple(sorted((k, tuple(v)) for k, v in self.regional_nwp_weights.items()))
                    _load_layer0_warmstart_parquet(
                        str(lp),
                        l_mtime,
                        nwp_key,
                        self.enable_phase0_drop1_cleanup,
                    )
        if self.wn3_gee_warmstart_path:
            wp = Path(self.wn3_gee_warmstart_path)
            if not wp.is_absolute() and not wp.exists():
                cand_wp = Path(__file__).resolve().parents[4] / wp
                if cand_wp.exists():
                    wp = cand_wp
            if wp.exists():
                try:
                    w_mtime = wp.stat().st_mtime_ns
                except OSError:
                    w_mtime = -1
                if w_mtime >= 0:
                    _load_wn3_warmstart_cache(str(wp), w_mtime)
        if self.wn3_c2_dtr_warmstart_path:
            cp = self._resolve_wn3_c2_dtr_warmstart_path()
            if cp is not None:
                try:
                    c_mtime = cp.stat().st_mtime_ns
                except OSError:
                    c_mtime = -1
                if c_mtime >= 0:
                    _load_wn3_warmstart_c2_cache(str(cp), c_mtime)
        self._warmstart_prewarmed = True

    @classmethod
    def from_model_config(cls, config_json: Mapping[str, Any] | None) -> "EnsembleProbabilityEngine":
        """Construct an EnsembleProbabilityEngine from a ModelVersionRecord.config_json dict."""
        cfg = config_json or {}
        dist_mode_raw = str(cfg.get("distribution_mode", "histogram"))
        dist_mode: Literal["histogram", "student_t_cdf"] = (
            "student_t_cdf" if dist_mode_raw == "student_t_cdf" else "histogram"
        )
        return cls(
            smoothing_alpha=float(cfg.get("smoothing_alpha", 0.001)),
            bias_window_days=int(cfg.get("bias_window_days", cfg.get("bias_days", 45))),
            intraday_decay_hours=float(cfg.get("intraday_decay_hours", 6.0)),
            obs_noise_c=float(cfg.get("obs_noise_c", 0.4)),
            default_spread_inflation=float(cfg.get("default_spread_inflation", DEFAULT_SPREAD_INFLATION)),
            use_censored_max=bool(cfg.get("use_censored_max", False)),
            mos_anchor_weight=float(cfg.get("mos_anchor_weight", 0.30)),
            distribution_mode=dist_mode,
            student_t_df=float(cfg.get("student_t_df", 7.0)),
            bias_half_life_days=(
                float(cfg["bias_half_life_days"]) if cfg.get("bias_half_life_days") is not None else None
            ),
            scale_half_life_days=(
                float(cfg["scale_half_life_days"]) if cfg.get("scale_half_life_days") is not None else None
            ),
            use_regional_nwp_weights=bool(cfg.get("use_regional_nwp_weights", False)),
            regional_nwp_weights=cfg.get("regional_nwp_weights"),
            regional_het_var=cfg.get("regional_het_var"),
            warmstart_bias_path=cfg.get("warmstart_bias_path"),
            bias_shrinkage_days=float(cfg.get("bias_shrinkage_days", DEFAULT_BIAS_SHRINKAGE_DAYS)),
            use_robust_t_bias=bool(cfg.get("use_robust_t_bias", False)),
            mos_sigma_shrink_strength=float(cfg.get("mos_sigma_shrink_strength", 0.0)),
            align_warmstart_bias_basis=bool(cfg.get("align_warmstart_bias_basis", False)),
            use_shadow_phys_ai=bool(cfg.get("use_shadow_phys_ai", False)),
            regional_family_weights=cfg.get("regional_family_weights"),
            shadow_model_weights=cfg.get("shadow_model_weights"),
            use_intraday_nowcast=bool(cfg.get("use_intraday_nowcast", False)),
            use_family_variance=bool(cfg.get("use_family_variance", False)),
            regional_family_het_var=cfg.get("regional_family_het_var"),
            use_per_family_debias=bool(cfg.get("use_per_family_debias", False)),
            use_horizon_sigma_scaling=bool(cfg.get("use_horizon_sigma_scaling", False)),
            horizon_sigma_ref_hours=float(cfg.get("horizon_sigma_ref_hours", 36.0)),
            horizon_sigma_floor=float(cfg.get("horizon_sigma_floor", 0.70)),
            ai_ensemble_spread_weight=float(cfg.get("ai_ensemble_spread_weight", 0.0)),
            use_premarket_minutely_15=bool(cfg.get("use_premarket_minutely_15", False)),
            use_v4_1_censored_max=bool(cfg.get("use_v4_1_censored_max", False)),
            use_unbiased_intraday_prior=bool(cfg.get("use_unbiased_intraday_prior", False)),
            use_freshest_premarket_bias=bool(cfg.get("use_freshest_premarket_bias", False)),
            align_cloud_cover_to_day=bool(cfg.get("align_cloud_cover_to_day", False)),
            use_per_model_debias=bool(cfg.get("use_per_model_debias", False)),
            use_diurnal_censored_max=bool(cfg.get("use_diurnal_censored_max", False)),
            use_v4_4_calibration=bool(cfg.get("use_v4_4_calibration", False)),
            include_icon_eu_in_eu_highres=bool(cfg.get("include_icon_eu_in_eu_highres", False)),
            use_horizon_family_weights=bool(cfg.get("use_horizon_family_weights", False)),
            use_lamp_taf_anchors=bool(cfg.get("use_lamp_taf_anchors", False)),
            max_pre_close_nowcast_weight=float(cfg.get("max_pre_close_nowcast_weight", 1.0)),
            use_v4_5_intraday_nowcast=bool(cfg.get("use_v4_5_intraday_nowcast", False)),
            use_v4_6_aligned_calibration=bool(cfg.get("use_v4_6_aligned_calibration", False)),
            use_direct_nwp_override=bool(cfg.get("use_direct_nwp_override", False)),
            use_premarket_d1_boundary=bool(cfg.get("use_premarket_d1_boundary", False)),
            ai_spread_aifs51_only=bool(cfg.get("ai_spread_aifs51_only", False)),
            regional_shadow_model_weights=cfg.get("regional_shadow_model_weights"),
            dedupe_nbm_anchor=bool(cfg.get("dedupe_nbm_anchor", False)),
            skip_legacy_lamp_shift=(
                bool(cfg["skip_legacy_lamp_shift"])
                if cfg.get("skip_legacy_lamp_shift") is not None
                else None
            ),
            use_log_opinion_nowcast_blend=bool(cfg.get("use_log_opinion_nowcast_blend", False)),
            d1_boundary_corr=float(cfg.get("d1_boundary_corr", 0.0)),
            bucket_temperature_scale=float(cfg.get("bucket_temperature_scale", 1.0)),
            use_shash_cdf=bool(cfg.get("use_shash_cdf", False)),
            shash_params_by_polarity=cfg.get("shash_params_by_polarity"),
            use_d1_boundary_v2=bool(cfg.get("use_d1_boundary_v2", False)),
            use_clean_direct_nwp_slots=bool(cfg.get("use_clean_direct_nwp_slots", False)),
            use_direct_nwp_anchor=bool(cfg.get("use_direct_nwp_anchor", False)),
            bucket_temperature_scale_by_season=cfg.get("bucket_temperature_scale_by_season"),
            use_tsemos_ar1=bool(cfg.get("use_tsemos_ar1", False)),
            tsemos_ar1_phi_by_segment=cfg.get("tsemos_ar1_phi_by_segment"),
            use_nbp_rel_spread=bool(cfg.get("use_nbp_rel_spread", False)),
            nbp_rel_spread_alpha=float(cfg.get("nbp_rel_spread_alpha", 0.35)),
            nbp_rel_spread_ref_span_c=float(cfg.get("nbp_rel_spread_ref_span_c", 2.78)),
            use_atmo_residual_lgb=bool(cfg.get("use_atmo_residual_lgb", False)),
            atmo_residual_weight=float(cfg.get("atmo_residual_weight", 0.5)),
            atmo_residual_clip_c=float(cfg.get("atmo_residual_clip_c", 1.5)),
            enable_asia_mosmix_anchor=bool(cfg.get("enable_asia_mosmix_anchor", False)),
            enable_asia_new3_models=bool(cfg.get("enable_asia_new3_models", False)),
            enable_v4_6_3_shadow_models=bool(cfg.get("enable_v4_6_3_shadow_models", False)),
            enable_phase2_d0_allowlist=bool(cfg.get("enable_phase2_d0_allowlist", False)),
            enable_phase0_drop1_cleanup=bool(cfg.get("enable_phase0_drop1_cleanup", False)),
            enable_asia_aicon_only=bool(cfg.get("enable_asia_aicon_only", False)),
            enable_ncep_aigefs025_slot=bool(cfg.get("enable_ncep_aigefs025_slot", False)),
            enable_layer0_warmstart=bool(cfg.get("enable_layer0_warmstart", False)),
            layer0_warmstart_parquet_path=cfg.get("layer0_warmstart_parquet_path"),
            us_lowest_lamp_unc_c=(
                float(cfg["us_lowest_lamp_unc_c"]) if cfg.get("us_lowest_lamp_unc_c") is not None else None
            ),
            enable_intl_taf_anchor=bool(cfg.get("enable_intl_taf_anchor", False)),
            enable_dtr_kalman_bias=bool(cfg.get("enable_dtr_kalman_bias", False)),
            dtr_kalman_min_obs=int(cfg.get("dtr_kalman_min_obs", 14)),
            dtr_kalman_max_abs_beta=float(cfg.get("dtr_kalman_max_abs_beta", 0.15)),
            enable_adaweather_online_weights=bool(cfg.get("enable_adaweather_online_weights", False)),
            adaweather_eta=float(cfg.get("adaweather_eta", 0.35)),
            adaweather_lambda=float(cfg.get("adaweather_lambda", 0.40)),
            adaweather_gamma=float(cfg.get("adaweather_gamma", 0.96)),
            adaweather_min_obs_days=int(cfg.get("adaweather_min_obs_days", 14)),
            enable_wn3_gee_overlay=bool(cfg.get("enable_wn3_gee_overlay", False)),
            wn3_gee_weight=float(cfg.get("wn3_gee_weight", 0.0)),
            wn3_gee_weights=cfg.get("wn3_gee_weights"),
            wn3_gee_bias_half_life_days=float(cfg.get("wn3_gee_bias_half_life_days", 8.0)),
            wn3_gee_bias_shrinkage_days=float(cfg.get("wn3_gee_bias_shrinkage_days", 4.5)),
            wn3_gee_warmstart_path=cfg.get("wn3_gee_warmstart_path"),
            enable_post_wn3_ar1=bool(cfg.get("enable_post_wn3_ar1", False)),
            post_wn3_ar1_phi_by_polarity=cfg.get("post_wn3_ar1_phi_by_polarity"),
            post_wn3_ar1_clip_c=float(cfg.get("post_wn3_ar1_clip_c", 1.5)),
            enable_wn3_lowest_dtr_spread_corrector=bool(
                cfg.get("enable_wn3_lowest_dtr_spread_corrector", False)
            ),
            wn3_lowest_dtr_spread_lambda_station=float(
                cfg.get("wn3_lowest_dtr_spread_lambda_station", 30.0)
            ),
            wn3_lowest_dtr_spread_lambda_prior=float(
                cfg.get("wn3_lowest_dtr_spread_lambda_prior", 200.0)
            ),
            wn3_lowest_dtr_spread_min_global_obs=int(
                cfg.get("wn3_lowest_dtr_spread_min_global_obs", 30)
            ),
            wn3_lowest_dtr_spread_clip_c=float(cfg.get("wn3_lowest_dtr_spread_clip_c", 1.5)),
            wn3_c2_dtr_warmstart_path=cfg.get("wn3_c2_dtr_warmstart_path"),
            enable_wn3_tail_guard=bool(cfg.get("enable_wn3_tail_guard", False)),
            wn3_tail_guard_tau=float(cfg.get("wn3_tail_guard_tau", 0.75)),
            wn3_tail_guard_polarities=cfg.get("wn3_tail_guard_polarities"),
            enable_us_midnight_cold_front_anchor_guard=bool(
                cfg.get("enable_us_midnight_cold_front_anchor_guard", False)
            ),
            us_midnight_cold_front_min_excess_c=float(
                cfg.get("us_midnight_cold_front_min_excess_c", 2.0)
            ),
        )

    def _wn3_gee_weight_for(self, station: Station, polarity: Polarity) -> float:
        """Resolve opt-in GEE WN3 blend weight (0.0 -> strict bitwise 0-diff no-op)."""
        if not self.enable_wn3_gee_overlay:
            return 0.0
        if self.wn3_gee_weights:
            reg = region_of_station(station)
            pol = polarity.value.upper()
            rp_key = f"{reg}_{pol}"
            if rp_key in self.wn3_gee_weights:
                return self.wn3_gee_weights[rp_key]
            if pol in self.wn3_gee_weights:
                return self.wn3_gee_weights[pol]
            if "DEFAULT" in self.wn3_gee_weights:
                return self.wn3_gee_weights["DEFAULT"]
        return self.wn3_gee_weight

    def _resolve_wn3_warmstart_path(self) -> Path | None:
        if not self.wn3_gee_warmstart_path:
            return None
        wp = Path(self.wn3_gee_warmstart_path)
        if not wp.is_absolute() and not wp.exists():
            cand = Path(__file__).resolve().parents[4] / wp
            if cand.exists():
                wp = cand
        return wp if wp.exists() else None

    def _resolve_wn3_c2_dtr_warmstart_path(self) -> Path | None:
        raw_path = self.wn3_c2_dtr_warmstart_path or self.wn3_gee_warmstart_path
        if not raw_path:
            return None
        wp = Path(raw_path)
        if not wp.is_absolute() and not wp.exists():
            cand = Path(__file__).resolve().parents[4] / wp
            if cand.exists():
                wp = cand
        return wp if wp.exists() else None

    def _compute_post_wn3_ar1_shift_c(
        self,
        *,
        station: Station,
        polarity: Polarity,
        event_local_date: date,
        decision_time: datetime,
        recent_bias_obs: Sequence[DailyBiasObservation],
        base_bias_c: float,
        wn3_bias_c: float,
        wn3_weight: float,
        strict_temporal: bool = False,
    ) -> float:
        """Strictly causal d-1 AR(1) residual shift applied AFTER the WN3 center blend."""
        if not self.enable_post_wn3_ar1 or wn3_weight <= 0.0:
            return 0.0
        pol = polarity.value.upper()
        phi = self.post_wn3_ar1_phi_by_polarity.get(pol, 0.0)
        if phi <= 0.0:
            return 0.0

        dec_utc = (
            decision_time
            if decision_time.tzinfo is not None
            else decision_time.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)
        prev_day = event_local_date - timedelta(days=1)

        prev_obs: DailyBiasObservation | None = None
        for obs in recent_bias_obs:
            if not obs.is_routine or obs.local_date != prev_day:
                continue
            if obs.observed_at_utc is not None:
                obs_u = (
                    obs.observed_at_utc
                    if obs.observed_at_utc.tzinfo is not None
                    else obs.observed_at_utc.replace(tzinfo=timezone.utc)
                ).astimezone(timezone.utc)
                if strict_temporal and obs_u >= dec_utc:
                    continue
                if obs_u >= dec_utc:
                    continue
            prev_obs = obs

        # Also check warmstart for d-1 WN3 residual if live obs didn't carry the WN3 slot
        wn3_err_prev: float | None = None
        if prev_obs is not None:
            sm = prev_obs.shadow_extremes_c
            if isinstance(sm, Mapping) and GEE_WN3_SLOT_NAME in sm:
                try:
                    wn3_p = float(sm[GEE_WN3_SLOT_NAME])
                    if math.isfinite(wn3_p):
                        wn3_err_prev = (prev_obs.observed_extreme_c - wn3_p) - wn3_bias_c
                except (TypeError, ValueError):
                    wn3_err_prev = None
        if wn3_err_prev is None and self.enable_wn3_gee_overlay:
            wp = self._resolve_wn3_warmstart_path()
            if wp is not None:
                try:
                    mtime_ns = wp.stat().st_mtime_ns
                except OSError:
                    mtime_ns = -1
                if mtime_ns >= 0:
                    by_st, _, _ = _load_wn3_warmstart_cache(str(wp), mtime_ns)
                    for ld, err_v, obs_u in by_st.get((station.icao.strip().upper(), pol), ()):
                        if ld == prev_day and obs_u < dec_utc:
                            wn3_err_prev = err_v - wn3_bias_c
                            break

        base_err_prev: float | None = None
        if prev_obs is not None:
            base_err_prev = prev_obs.observed_extreme_c - (prev_obs.forecast_extreme_c + base_bias_c)

        if base_err_prev is not None and wn3_err_prev is not None and wn3_weight > 0.0:
            e_prev = (1.0 - wn3_weight) * base_err_prev + wn3_weight * wn3_err_prev
        elif base_err_prev is not None:
            e_prev = base_err_prev
        elif wn3_err_prev is not None and wn3_weight > 0.0:
            e_prev = wn3_err_prev
        else:
            return 0.0

        clip = self.post_wn3_ar1_clip_c
        return float(max(-clip, min(clip, phi * e_prev)))

    def _compute_wn3_lowest_dtr_spread_shift_c(
        self,
        *,
        station: Station,
        polarity: Polarity,
        event_local_date: date,
        decision_time: datetime,
        ensemble: EnsembleSnapshot,
        recent_bias_obs: Sequence[DailyBiasObservation],
        global_bias_obs: Sequence[DailyBiasObservation],
        wn3_weight: float,
    ) -> float:
        """Strictly causal Hierarchical Empirical-Bayes Ridge on WN3 (DTR, spread) for LOWEST ONLY.

        Clean 0-diff fallback (returns 0.0) whenever DTR or spread is missing/NaN or causal history < min_global_obs.
        """
        if not self.enable_wn3_lowest_dtr_spread_corrector or polarity != Polarity.LOWEST or wn3_weight <= 0.0:
            return 0.0

        cur_dtr, cur_sp = extract_wn3_gee_dtr_and_spread_c(
            ensemble,
            event_local_date,
            station.timezone,
            polarity,
            decision_time_utc=decision_time,
        )
        if cur_dtr is None or cur_sp is None or not (math.isfinite(cur_dtr) and math.isfinite(cur_sp)):
            return 0.0

        dec_utc = (
            decision_time
            if decision_time.tzinfo is not None
            else decision_time.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)
        icao = station.icao.strip().upper()
        cache_key = (
            icao,
            event_local_date,
            dec_utc.date(),
            dec_utc.hour,
            id(recent_bias_obs),
            len(recent_bias_obs),
            id(global_bias_obs),
            len(global_bias_obs),
            round(wn3_weight, 4),
            self.wn3_c2_dtr_warmstart_path or self.wn3_gee_warmstart_path,
        )
        with self._cache_lock:
            cached_fit = self._wn3_c2_dtr_cache.get(cache_key)

        if cached_fit is None:
            prior_key = (
                event_local_date,
                dec_utc.date(),
                dec_utc.hour,
                id(global_bias_obs),
                len(global_bias_obs),
                round(wn3_weight, 4),
                self.wn3_c2_dtr_warmstart_path or self.wn3_gee_warmstart_path,
            )
            with self._cache_lock:
                has_prior = prior_key in self._wn3_c2_prior_cache
                prior_bundle = self._wn3_c2_prior_cache.get(prior_key)

            if not has_prior:
                # Build global causal pool ONCE per (event_local_date, dec_hour, global_bias_obs) -> 48x faster!
                obs_map: dict[tuple[str, date], tuple[float, float, float]] = {}

                wp = self._resolve_wn3_c2_dtr_warmstart_path()
                if wp is not None:
                    try:
                        mtime_ns = wp.stat().st_mtime_ns
                    except OSError:
                        mtime_ns = -1
                    if mtime_ns >= 0:
                        for ws_icao, ws_ld, ws_dtr, ws_sp, ws_err, ws_obs_u in _load_wn3_warmstart_c2_cache(
                            str(wp), mtime_ns
                        ):
                            age = (event_local_date - ws_ld).days
                            if 1 <= age <= self.bias_window_days and ws_obs_u < dec_utc:
                                obs_map[(ws_icao, ws_ld)] = (ws_dtr, ws_sp, ws_err)

                for obs in global_bias_obs:
                    if not obs.is_routine:
                        continue
                    if obs.wn3_dtr_c is None or obs.wn3_spread_c is None:
                        continue
                    age = (event_local_date - obs.local_date).days
                    if age < 1 or age > self.bias_window_days:
                        continue
                    if obs.observed_at_utc is not None:
                        obs_u = (
                            obs.observed_at_utc
                            if obs.observed_at_utc.tzinfo is not None
                            else obs.observed_at_utc.replace(tzinfo=timezone.utc)
                        ).astimezone(timezone.utc)
                        if obs_u >= dec_utc:
                            continue
                    st_k = (obs.station_icao or "").strip().upper()
                    if not st_k:
                        continue
                    sm = obs.shadow_extremes_c
                    wn3_p = sm.get(GEE_WN3_SLOT_NAME) if isinstance(sm, Mapping) else None
                    if wn3_p is not None and math.isfinite(float(wn3_p)) and wn3_weight > 0.0:
                        raw_pred = (1.0 - wn3_weight) * obs.forecast_extreme_c + wn3_weight * float(wn3_p)
                    else:
                        raw_pred = obs.forecast_extreme_c
                    err_v = obs.observed_extreme_c - raw_pred
                    if math.isfinite(err_v) and math.isfinite(obs.wn3_dtr_c) and math.isfinite(obs.wn3_spread_c):
                        obs_map[(st_k, obs.local_date)] = (float(obs.wn3_dtr_c), float(obs.wn3_spread_c), float(err_v))

                if len(obs_map) < self.wn3_lowest_dtr_spread_min_global_obs:
                    prior_bundle = None
                else:
                    by_st_rows: dict[str, list[tuple[float, float, float]]] = {}
                    for (st_k, _), row_v in obs_map.items():
                        by_st_rows.setdefault(st_k, []).append(row_v)
                    gx_list: list[tuple[float, float]] = []
                    gy_list: list[float] = []
                    centered_by_st: dict[str, list[tuple[float, float, float]]] = {}
                    for st_k, rlist in by_st_rows.items():
                        mean_e = sum(r_item[2] for r_item in rlist) / len(rlist)
                        c_rows: list[tuple[float, float, float]] = []
                        for dtr_v, sp_v, ev in rlist:
                            ec = ev - mean_e
                            gx_list.append((dtr_v, sp_v))
                            gy_list.append(ec)
                            c_rows.append((dtr_v, sp_v, ec))
                        centered_by_st[st_k] = c_rows

                    GX = np.asarray(gx_list, dtype=float)
                    Gy = np.asarray(gy_list, dtype=float)
                    g_mean = np.mean(GX, axis=0)
                    g_std_raw = np.std(GX, axis=0)
                    g_std = np.where(g_std_raw < 1e-6, 1.0, g_std_raw)
                    GXs = np.column_stack([(GX - g_mean) / g_std, np.ones(len(GX), dtype=float)])
                    lam_p = self.wn3_lowest_dtr_spread_lambda_prior
                    reg_p = lam_p * np.eye(3, dtype=float)
                    reg_p[2, 2] = lam_p * 0.5
                    try:
                        w_prior = np.linalg.solve(GXs.T @ GXs + reg_p, GXs.T @ Gy)
                        prior_bundle = (g_mean, g_std, w_prior, centered_by_st)
                    except np.linalg.LinAlgError:
                        prior_bundle = None

                with self._cache_lock:
                    if len(self._wn3_c2_prior_cache) > 256:
                        self._wn3_c2_prior_cache.clear()
                    self._wn3_c2_prior_cache[prior_key] = prior_bundle

            if prior_bundle is None:
                return 0.0

            g_mean, g_std, w_prior, centered_by_st = prior_bundle
            st_rows = centered_by_st.get(icao)
            if not st_rows and recent_bias_obs:
                # Handle unit-test / direct call where recent_bias_obs wasn't duplicated into global_bias_obs
                local_tmp: list[tuple[float, float, float]] = []
                for obs in recent_bias_obs:
                    if not obs.is_routine or obs.wn3_dtr_c is None or obs.wn3_spread_c is None:
                        continue
                    age = (event_local_date - obs.local_date).days
                    if age < 1 or age > self.bias_window_days:
                        continue
                    if obs.observed_at_utc is not None:
                        obs_u = (
                            obs.observed_at_utc
                            if obs.observed_at_utc.tzinfo is not None
                            else obs.observed_at_utc.replace(tzinfo=timezone.utc)
                        ).astimezone(timezone.utc)
                        if obs_u >= dec_utc:
                            continue
                    sm = obs.shadow_extremes_c
                    wn3_p = sm.get(GEE_WN3_SLOT_NAME) if isinstance(sm, Mapping) else None
                    raw_pred = (
                        (1.0 - wn3_weight) * obs.forecast_extreme_c + wn3_weight * float(wn3_p)
                        if (wn3_p is not None and math.isfinite(float(wn3_p)) and wn3_weight > 0.0)
                        else obs.forecast_extreme_c
                    )
                    err_v = obs.observed_extreme_c - raw_pred
                    if math.isfinite(err_v):
                        local_tmp.append((float(obs.wn3_dtr_c), float(obs.wn3_spread_c), float(err_v)))
                if local_tmp:
                    m_e = sum(r_item[2] for r_item in local_tmp) / len(local_tmp)
                    st_rows = [(d_v, s_v, ev - m_e) for d_v, s_v, ev in local_tmp]

            if st_rows:
                SX = np.asarray([(r_item[0], r_item[1]) for r_item in st_rows], dtype=float)
                Sy = np.asarray([r_item[2] for r_item in st_rows], dtype=float)
                SXs = np.column_stack([(SX - g_mean) / g_std, np.ones(len(SX), dtype=float)])
                lam_s = self.wn3_lowest_dtr_spread_lambda_station
                try:
                    w_st = np.linalg.solve(
                        SXs.T @ SXs + lam_s * np.eye(3, dtype=float),
                        SXs.T @ Sy + lam_s * w_prior,
                    )
                except np.linalg.LinAlgError:
                    w_st = w_prior
            else:
                w_st = w_prior

            cached_fit = (g_mean, g_std, w_st)
            with self._cache_lock:
                if len(self._wn3_c2_dtr_cache) > 4096:
                    self._wn3_c2_dtr_cache.clear()
                self._wn3_c2_dtr_cache[cache_key] = cached_fit

        g_mean, g_std, w_st = cached_fit
        x_cur = np.array([(cur_dtr - g_mean[0]) / g_std[0], (cur_sp - g_mean[1]) / g_std[1], 1.0], dtype=float)
        shift = float(x_cur @ w_st)
        if not math.isfinite(shift):
            return 0.0
        clip = self.wn3_lowest_dtr_spread_clip_c
        return float(max(-clip, min(clip, shift)))

    def _compute_wn3_gee_bias_c(
        self,
        *,
        station: Station,
        polarity: Polarity,
        event_local_date: date,
        decision_time: datetime,
        recent_bias_obs: Sequence[DailyBiasObservation],
        global_bias_obs: Sequence[DailyBiasObservation],
    ) -> float:
        """Causal EWMA bias for isolated ``gee_wn3_0p05deg`` slot (warmstart + live, never touches base slots)."""
        dec_utc = (
            decision_time
            if decision_time.tzinfo is not None
            else decision_time.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)
        icao = station.icao.strip().upper()
        reg = region_of_station(station)
        pol = polarity.value.upper()

        # O(1) memoization per (station, pol, event_local_date, dec_utc_hour, recent/global identity)
        cache_key = (
            icao,
            pol,
            event_local_date,
            dec_utc.date(),
            dec_utc.hour,
            id(recent_bias_obs),
            len(recent_bias_obs),
            id(global_bias_obs),
            len(global_bias_obs),
            self.wn3_gee_warmstart_path,
        )
        with self._cache_lock:
            cached_b = self._wn3_bias_cache.get(cache_key)
        if cached_b is not None:
            return cached_b

        # 1. Load isolated WN3 warmstart cache (if present on disk)
        ws_st: tuple[tuple[date, float, datetime], ...] = ()
        ws_reg: tuple[tuple[date, float, datetime], ...] = ()
        ws_priors: dict[tuple[str, str], float] = {}
        if self.wn3_gee_warmstart_path:
            wp = Path(self.wn3_gee_warmstart_path)
            if not wp.is_absolute() and not wp.exists():
                cand = Path(__file__).resolve().parents[4] / wp
                if cand.exists():
                    wp = cand
            if wp.exists():
                try:
                    mtime_ns = wp.stat().st_mtime_ns
                except OSError:
                    mtime_ns = -1
                if mtime_ns >= 0:
                    by_st, by_reg, ws_priors = _load_wn3_warmstart_cache(str(wp), mtime_ns)
                    ws_st = by_st.get((icao, pol), ())
                    ws_reg = by_reg.get((reg, pol), ())

        # 2. Collect strictly causal station errors (live overrides warmstart per local_date)
        st_err_by_date: dict[date, float] = {}
        for ld, err_v, obs_utc in ws_st:
            age = (event_local_date - ld).days
            if 1 <= age <= self.bias_window_days and obs_utc < dec_utc:
                st_err_by_date[ld] = err_v
        for obs in recent_bias_obs:
            sm = obs.shadow_extremes_c
            if not isinstance(sm, Mapping) or GEE_WN3_SLOT_NAME not in sm:
                continue
            age = (event_local_date - obs.local_date).days
            if not (1 <= age <= self.bias_window_days):
                continue
            if obs.observed_at_utc is not None:
                ou = _parse_utc_iso(obs.observed_at_utc)
                if ou is not None and ou >= dec_utc:
                    continue
            raw_v = sm.get(GEE_WN3_SLOT_NAME)
            if raw_v is not None and math.isfinite(float(raw_v)):
                st_err_by_date[obs.local_date] = float(obs.observed_extreme_c) - float(raw_v)

        # 3. Compute causal regional prior bias (fallback to static regional prior if <5 obs)
        reg_vals: list[float] = [
            err_v
            for ld, err_v, obs_utc in ws_reg
            if 1 <= (event_local_date - ld).days <= self.bias_window_days and obs_utc < dec_utc
        ]
        for obs in global_bias_obs:
            sm = obs.shadow_extremes_c
            if not isinstance(sm, Mapping) or GEE_WN3_SLOT_NAME not in sm:
                continue
            age = (event_local_date - obs.local_date).days
            if not (1 <= age <= self.bias_window_days):
                continue
            if obs.observed_at_utc is not None:
                ou = _parse_utc_iso(obs.observed_at_utc)
                if ou is not None and ou >= dec_utc:
                    continue
            raw_v = sm.get(GEE_WN3_SLOT_NAME)
            if raw_v is not None and math.isfinite(float(raw_v)):
                reg_vals.append(float(obs.observed_extreme_c) - float(raw_v))

        if len(reg_vals) >= 5:
            reg_vals.sort()
            prior_bias = reg_vals[len(reg_vals) // 2]
        else:
            prior_bias = ws_priors.get((reg, pol), 0.0)

        if not st_err_by_date:
            res_b = prior_bias
        else:
            hl = self.wn3_gee_bias_half_life_days
            shrk = self.wn3_gee_bias_shrinkage_days
            s_errs: list[float] = []
            s_w: list[float] = []
            for ld, err_v in st_err_by_date.items():
                age = (event_local_date - ld).days
                s_errs.append(err_v)
                s_w.append(0.5 ** ((age - 1) / hl))
            w_sum = sum(s_w)
            if self.use_robust_t_bias and len(s_errs) >= 3:
                raw_b = solve_weighted_t_mle_location(s_errs, s_w, nu=self.student_t_df)
            else:
                raw_b = sum(w * e for w, e in zip(s_w, s_errs)) / max(w_sum, 1e-9)
            n_eff = (w_sum * w_sum) / max(sum(w * w for w in s_w), 1e-9)
            res_b = (n_eff * raw_b + shrk * prior_bias) / (n_eff + shrk)

        with self._cache_lock:
            if len(self._wn3_bias_cache) >= 4096:
                self._wn3_bias_cache.clear()
            self._wn3_bias_cache[cache_key] = res_b
        return res_b

    def _excluded_shadow_models(
        self,
        station_region: str,
        *,
        station: Station | None = None,
        polarity: Polarity | None = None,
    ) -> frozenset[str] | None:
        excluded: set[str] = set()
        if not (self.enable_asia_new3_models and station_region == "ASIA_OTHER"):
            excluded.update(ASIA_ONLY_NEW3_MODELS)
        if self.enable_asia_aicon_only and station_region == "ASIA_OTHER":
            excluded.discard("dwd_aicon_global_native")
        if self.enable_phase2_d0_allowlist:
            excluded.discard("dwd_aicon_global_native")
            if station is not None and polarity is not None:
                excluded.update(phase2_d0_excluded_models_for(station, polarity))
            else:
                excluded.update(V4_6_3_COLLECT_ONLY_MODELS)
        elif self.enable_v4_6_3_shadow_models:
            excluded.discard("dwd_aicon_global_native")
            excluded.update(V4_6_3_COLLECT_ONLY_MODELS)
        else:
            excluded.update(V4_6_3_OPT_IN_SHADOW_MODELS)
        if self.enable_phase0_drop1_cleanup and station is not None and polarity is not None:
            drop_shadows, _ = phase0_drop1_models_for(station, polarity)
            excluded.update(drop_shadows)
        return frozenset(excluded) if excluded else None

    def _drop_gfs_mu_only(self, station: Station, polarity: Polarity) -> bool:
        if not self.enable_phase0_drop1_cleanup:
            return False
        _, drop_gfs = phase0_drop1_models_for(station, polarity)
        return drop_gfs

    def _drop_nbm_when_dnwp_present(self, station: Station, polarity: Polarity) -> bool:
        return bool(
            self.enable_phase0_drop1_cleanup
            and region5_of_station(station) == "US"
            and polarity == Polarity.HIGHEST
        )

    def _model_weights_for_pool(self, rp_key: str) -> Mapping[str, float]:
        if self.regional_shadow_model_weights is not None and rp_key in self.regional_shadow_model_weights:
            weights: Mapping[str, float] = self.regional_shadow_model_weights[rp_key]
        else:
            weights = self.shadow_model_weights
        merged: dict[str, float] | None = None
        if self.enable_asia_new3_models and rp_key.startswith("ASIA_OTHER_"):
            merged = dict(weights)
            for model_name in ASIA_ONLY_NEW3_MODELS:
                if model_name not in merged and model_name in DEFAULT_SHADOW_MODEL_WEIGHTS:
                    merged[model_name] = DEFAULT_SHADOW_MODEL_WEIGHTS[model_name]
        if self.enable_asia_aicon_only and rp_key.startswith("ASIA_OTHER_"):
            if merged is None:
                merged = dict(weights)
            if "dwd_aicon_global_native" not in merged:
                merged["dwd_aicon_global_native"] = DEFAULT_SHADOW_MODEL_WEIGHTS["dwd_aicon_global_native"]
        if self.enable_ncep_aigefs025_slot:
            if merged is None:
                merged = dict(weights)
            if "ncep_aigefs025" not in merged:
                merged["ncep_aigefs025"] = DEFAULT_SHADOW_MODEL_WEIGHTS["ncep_aigefs025"]
        if self.enable_v4_6_3_shadow_models or self.enable_phase2_d0_allowlist:
            if merged is None:
                merged = dict(weights)
            for model_name in ("dwd_aicon_global_native", *V4_6_3_AI_SHADOW_MODELS, *V4_6_3_HIGHRES_SHADOW_MODELS):
                if model_name not in merged and model_name in DEFAULT_SHADOW_MODEL_WEIGHTS:
                    merged[model_name] = DEFAULT_SHADOW_MODEL_WEIGHTS[model_name]
        return merged if merged is not None else weights

    def _merge_warmstart_bias(
        self,
        *,
        station_icao: str,
        polarity: Polarity,
        recent_bias_obs: Sequence[DailyBiasObservation],
        global_bias_obs: Sequence[DailyBiasObservation],
        decision_time: datetime | None = None,
    ) -> tuple[Sequence[DailyBiasObservation], Sequence[DailyBiasObservation]]:
        """Merge strictly pre-OOS warm-start DailyBiasObservations with live history (live takes precedence)."""
        # Identity-safe caches for station and global bias merges (avoid repeated stat/model_copy on 60k+ replay keys)
        dec_utc_g = (
            (
                decision_time
                if decision_time.tzinfo is not None
                else decision_time.replace(tzinfo=timezone.utc)
            ).astimezone(timezone.utc)
            if decision_time is not None
            else None
        )
        ws_day_key = (
            (dec_utc_g.date(), dec_utc_g.hour == 23 and dec_utc_g.minute == 59 and dec_utc_g.second >= 59)
            if (self.enable_layer0_warmstart and dec_utc_g is not None)
            else None
        )
        icao_u = station_icao.strip().upper()
        s_cache_key = (
            icao_u,
            polarity.value,
            id(recent_bias_obs),
            len(recent_bias_obs),
            ws_day_key,
        )
        with self._cache_lock:
            cached_s = self._merged_station_cache.get(s_cache_key)
        reuse_merged_station = cached_s is not None and cached_s[0] is recent_bias_obs
        live_station_out: tuple[DailyBiasObservation, ...] | None = cached_s[1] if reuse_merged_station else None

        g_cache_key = (
            id(global_bias_obs),
            len(global_bias_obs),
            polarity.value,
            ws_day_key,
        )
        with self._cache_lock:
            cached_g = self._merged_global_cache.get(g_cache_key)
        reuse_merged_global = cached_g is not None and cached_g[0] is global_bias_obs
        merged_global_out: tuple[DailyBiasObservation, ...] | None = cached_g[1] if reuse_merged_global else None

        if reuse_merged_station and reuse_merged_global:
            assert live_station_out is not None and merged_global_out is not None
            return live_station_out, merged_global_out

        live_station: list[DailyBiasObservation] = [] if reuse_merged_station else list(recent_bias_obs)
        merged_global: list[DailyBiasObservation] = [] if reuse_merged_global else list(global_bias_obs)

        if self.warmstart_bias_path:
            p = Path(self.warmstart_bias_path)
            if p.exists():
                try:
                    mtime_ns = p.stat().st_mtime_ns
                except OSError:
                    mtime_ns = -1
                if mtime_ns >= 0:
                    by_key, by_pol = _load_warmstart_bias_models(self.warmstart_bias_path, mtime_ns)
                    if by_key:
                        if not reuse_merged_station:
                            key = f"{icao_u}_{polarity.value}"
                            live_dates = {o.local_date for o in live_station}
                            for obs in by_key.get(key, ()):
                                if obs.local_date not in live_dates:
                                    live_station.append(obs)
                                    live_dates.add(obs.local_date)

                        if not reuse_merged_global:
                            seen_global_keys: set[tuple[str, date]] = {
                                (o.station_icao.strip().upper(), o.local_date)
                                for o in merged_global
                                if o.station_icao
                            }
                            for obs in by_pol.get(polarity.value, ()):
                                if obs.station_icao:
                                    gk = (obs.station_icao.strip().upper(), obs.local_date)
                                    if gk in seen_global_keys:
                                        continue
                                    seen_global_keys.add(gk)
                                merged_global.append(obs)

        if self.enable_layer0_warmstart and self.layer0_warmstart_parquet_path:
            lp = Path(self.layer0_warmstart_parquet_path)
            if not lp.is_absolute() and not lp.exists():
                cand_lp = Path(__file__).resolve().parents[4] / lp
                if cand_lp.exists():
                    lp = cand_lp
            if lp.exists():
                try:
                    l_mtime = lp.stat().st_mtime_ns
                except OSError:
                    l_mtime = -1
                if l_mtime >= 0:
                    nwp_key = tuple(sorted((k, tuple(v)) for k, v in self.regional_nwp_weights.items()))
                    l_by_key, l_by_pol = _load_layer0_warmstart_parquet(
                        str(lp),
                        l_mtime,
                        nwp_key,
                        self.enable_phase0_drop1_cleanup,
                    )
                    if l_by_key:
                        allow_new_slot_backfill = bool(
                            self.enable_v4_6_3_shadow_models
                            or self.enable_asia_aicon_only
                            or self.enable_phase2_d0_allowlist
                        )
                        # Strictly warm-start ONLY the 4 new 2026 slots on existing dates across ALL 48 stations
                        # (including <14d NEW-15): NEVER append previous-runs-api dates or touch legacy v4.6.2b slots.
                        if allow_new_slot_backfill:
                            if not reuse_merged_station:
                                st_key = f"{icao_u}_{polarity.value.upper()}"
                                live_by_date = {o.local_date: idx for idx, o in enumerate(live_station)}
                                for w_obs in l_by_key.get(st_key, ()):
                                    if dec_utc_g is not None and w_obs.observed_at_utc is not None and w_obs.observed_at_utc >= dec_utc_g:
                                        continue
                                    existing_idx = live_by_date.get(w_obs.local_date)
                                    if existing_idx is None or not w_obs.shadow_extremes_c:
                                        continue
                                    cur = live_station[existing_idx]
                                    cur_sm = dict(cur.shadow_extremes_c or {})
                                    added_any = False
                                    for mk, mv in w_obs.shadow_extremes_c.items():
                                        if mk in cur_sm or mk not in LAYER0_WARMSTART_NEW_MODEL_SLOTS:
                                            continue
                                        cur_sm[mk] = mv
                                        added_any = True
                                    if added_any:
                                        live_station[existing_idx] = cur.model_copy(update={"shadow_extremes_c": cur_sm})

                            if not reuse_merged_global:
                                g_idx_by_key: dict[tuple[str, date], int] = {
                                    (o.station_icao.strip().upper(), o.local_date): idx
                                    for idx, o in enumerate(merged_global)
                                    if o.station_icao
                                }
                                for w_obs in l_by_pol.get(polarity.value.upper(), ()):
                                    if not w_obs.station_icao or not w_obs.shadow_extremes_c:
                                        continue
                                    if dec_utc_g is not None and w_obs.observed_at_utc is not None and w_obs.observed_at_utc >= dec_utc_g:
                                        continue
                                    gk = (w_obs.station_icao.strip().upper(), w_obs.local_date)
                                    g_idx = g_idx_by_key.get(gk)
                                    if g_idx is None:
                                        continue
                                    cur_g = merged_global[g_idx]
                                    cur_sm = dict(cur_g.shadow_extremes_c or {})
                                    added_any = False
                                    for mk, mv in w_obs.shadow_extremes_c.items():
                                        if mk in cur_sm or mk not in LAYER0_WARMSTART_NEW_MODEL_SLOTS:
                                            continue
                                        cur_sm[mk] = mv
                                        added_any = True
                                    if added_any:
                                        merged_global[g_idx] = cur_g.model_copy(update={"shadow_extremes_c": cur_sm})

        if live_station_out is None:
            live_station_out = tuple(live_station)
            with self._cache_lock:
                if len(self._merged_station_cache) >= 512:
                    self._merged_station_cache.clear()
                self._merged_station_cache[s_cache_key] = (recent_bias_obs, live_station_out)

        if merged_global_out is None:
            merged_global_out = tuple(merged_global)
            with self._cache_lock:
                if len(self._merged_global_cache) >= 32:
                    self._merged_global_cache.clear()
                self._merged_global_cache[g_cache_key] = (global_bias_obs, merged_global_out)

        return live_station_out, merged_global_out

    def _compute_global_prior(
        self,
        global_bias_obs: Sequence[DailyBiasObservation],
        event_local_date: date,
        decision_time: datetime,
        strict_temporal: bool,
    ) -> tuple[float, float]:
        """Compute leak-free cross-station hierarchical prior (prior_bias_c, prior_scale)."""
        valid: list[DailyBiasObservation] = []
        for obs in global_bias_obs:
            if not obs.is_routine:
                continue
            age_days = (event_local_date - obs.local_date).days
            if age_days <= 0 or age_days > self.bias_window_days:
                continue
            if obs.observed_at_utc is not None:
                try:
                    assert_before_decision(obs.observed_at_utc, decision_time, label="global_bias_observation")
                except TemporalIntegrityError:
                    if strict_temporal:
                        raise
                    continue
            valid.append(obs)

        n_g = len(valid)
        if n_g < 5:
            return 0.0, self.default_spread_inflation

        # Robust median cross-station prior bias (immune to single-station storm outliers like -6.9C)
        sorted_errors = sorted(
            obs.observed_extreme_c - obs.forecast_extreme_c
            for obs in valid
        )
        mid = n_g // 2
        median_global_bias = (
            sorted_errors[mid]
            if n_g % 2 == 1
            else 0.5 * (sorted_errors[mid - 1] + sorted_errors[mid])
        )
        prior_bias_c = (n_g / (n_g + 10.0)) * median_global_bias

        # Empirical 80% coverage scale across all stations after removing global bias
        z_scores: list[float] = []
        for obs in valid:
            if obs.forecast_std_c is not None and obs.forecast_std_c > 1e-6:
                err = (obs.observed_extreme_c - obs.forecast_extreme_c) - prior_bias_c
                z_scores.append(abs(err) / obs.forecast_std_c)
        if len(z_scores) < 5:
            return prior_bias_c, self.default_spread_inflation

        z_scores.sort()
        q80_pos = 0.80 * (len(z_scores) - 1)
        lo_idx = int(math.floor(q80_pos))
        hi_idx = min(len(z_scores) - 1, lo_idx + 1)
        frac = q80_pos - lo_idx
        q80_z = z_scores[lo_idx] + frac * (z_scores[hi_idx] - z_scores[lo_idx])
        raw_global_scale = max(1.0, min(2.8, q80_z / Z_P90))
        prior_scale = (n_g * raw_global_scale + 15.0 * self.default_spread_inflation) / (n_g + 15.0)
        return prior_bias_c, max(1.0, min(2.8, prior_scale))

    def _compute_station_bias(
        self,
        recent_bias_obs: Sequence[DailyBiasObservation],
        event_local_date: date,
        decision_time: datetime,
        raw_extremes_c: Sequence[float],
        strict_temporal: bool,
        global_bias_obs: Sequence[DailyBiasObservation] = (),
    ) -> tuple[float, float]:
        """Compute hierarchical rolling EMOS Station Bias (mean offset bias_c, P10-P90 calibrated scale)."""
        prior_bias_c, prior_scale = (
            self._compute_global_prior(
                global_bias_obs,
                event_local_date=event_local_date,
                decision_time=decision_time,
                strict_temporal=strict_temporal,
            )
            if global_bias_obs
            else (0.0, self.default_spread_inflation)
        )

        valid: list[DailyBiasObservation] = []
        for obs in recent_bias_obs:
            if not obs.is_routine:
                continue
            age_days = (event_local_date - obs.local_date).days
            if age_days <= 0 or age_days > self.bias_window_days:
                continue
            if obs.observed_at_utc is not None:
                try:
                    assert_before_decision(obs.observed_at_utc, decision_time, label="bias_observation")
                except TemporalIntegrityError:
                    if strict_temporal:
                        raise
                    continue
            valid.append(obs)

        if not valid:
            return prior_bias_c, prior_scale

        n = len(valid)
        errors = [obs.observed_extreme_c - obs.forecast_extreme_c for obs in valid]
        raw_bias_c = sum(errors) / n
        # Hierarchical Empirical Bayes shrinkage toward cross-station global prior
        bias_c = (n * raw_bias_c + DEFAULT_BIAS_SHRINKAGE_DAYS * prior_bias_c) / (
            n + DEFAULT_BIAS_SHRINKAGE_DAYS
        )

        if n < 2:
            return bias_c, prior_scale

        # Bessel-corrected residual std for unbiased small-sample dispersion estimation
        residuals = [e - raw_bias_c for e in errors]
        err_std = math.sqrt(sum(r * r for r in residuals) / max(1, n - 1))
        hist_stds = [
            obs.forecast_std_c
            for obs in valid
            if obs.forecast_std_c is not None and obs.forecast_std_c > 1e-6
        ]
        if hist_stds:
            ref_std = sum(hist_stds) / len(hist_stds)
        elif raw_extremes_c:
            raw_mean = sum(raw_extremes_c) / len(raw_extremes_c)
            ref_std = math.sqrt(sum((x - raw_mean) ** 2 for x in raw_extremes_c) / len(raw_extremes_c))
        else:
            ref_std = 0.0

        if ref_std <= 1e-6:
            return bias_c, prior_scale

        scale_var = err_std / ref_std
        scale_cov = scale_var
        if n >= 5:
            # Target ~80% empirical coverage for the P10-P90 interval (|z| <= Z_P90)
            z_scores = sorted(
                abs(r)
                / (
                    obs.forecast_std_c
                    if obs.forecast_std_c is not None and obs.forecast_std_c > 1e-6
                    else ref_std
                )
                for r, obs in zip(residuals, valid)
            )
            q80_pos = 0.80 * (len(z_scores) - 1)
            lo_idx = int(math.floor(q80_pos))
            hi_idx = min(len(z_scores) - 1, lo_idx + 1)
            frac = q80_pos - lo_idx
            q80_z = z_scores[lo_idx] + frac * (z_scores[hi_idx] - z_scores[lo_idx])
            scale_cov = q80_z / Z_P90

        raw_scale = max(scale_var, scale_cov)
        shrunk_scale = (
            n * raw_scale + DEFAULT_SCALE_SHRINKAGE_DAYS * prior_scale
        ) / (n + DEFAULT_SCALE_SHRINKAGE_DAYS)
        min_scale = 1.0 if n < 10 else 0.85
        scale = max(min_scale, min(3.0, shrunk_scale))
        return bias_c, scale

    compute_station_bias = _compute_station_bias

    def _filter_valid_intraday_metars(
        self,
        intraday_metars: Sequence[MetarObservation],
        station_icao: str,
        local_date: date,
        station_tz: ZoneInfo,
        decision_time: datetime,
        strict_temporal: bool,
    ) -> list[MetarObservation]:
        valid: list[MetarObservation] = []
        target_icao = station_icao.strip().upper()
        for obs in intraday_metars:
            if not obs.is_routine or obs.raw_report.strip().upper().startswith("SPECI"):
                continue
            if obs.station_icao.strip().upper() != target_icao:
                continue
            try:
                assert_before_decision(obs.observed_at_utc, decision_time, label="intraday_metar")
            except TemporalIntegrityError:
                if strict_temporal:
                    raise
                continue
            obs_utc = (
                obs.observed_at_utc
                if obs.observed_at_utc.tzinfo
                else obs.observed_at_utc.replace(tzinfo=timezone.utc)
            ).astimezone(timezone.utc)
            if obs_utc.astimezone(station_tz).date() != local_date:
                continue
            valid.append(obs)
        valid.sort(key=lambda o: o.observed_at_utc)
        return valid

    @staticmethod
    def obs_settlement_temp_c(obs: MetarObservation, remark_tenths_enabled: bool) -> float:
        if remark_tenths_enabled and obs.has_remark_tenths and obs.remark_tenths_c is not None:
            return float(obs.remark_tenths_c)
        return float(obs.whole_temp_c)

    @staticmethod
    def compute_impossible_mask(
        buckets: Sequence[Bucket],
        polarity: Polarity,
        realized_extreme_unit: float,
    ) -> list[bool]:
        mask: list[bool] = []
        for bucket in buckets:
            _, _, is_integer = bucket_effective_bounds(bucket)
            threshold = float(round_half_away(realized_extreme_unit)) if is_integer else realized_extreme_unit
            if polarity == Polarity.HIGHEST:
                impossible = bucket.upper_bound is not None and bucket.upper_bound < threshold
            else:
                impossible = bucket.lower_bound is not None and bucket.lower_bound > threshold
            mask.append(impossible)
        return mask

    _obs_settlement_temp_c = obs_settlement_temp_c
    _compute_impossible_mask = compute_impossible_mask

    @staticmethod
    def _ensemble_stats_at_time(
        day_timestamps: Sequence[datetime],
        bias_trajectories: Sequence[Sequence[float]],
        target_utc: datetime,
    ) -> tuple[float, float]:
        """Linearly interpolate bias-adjusted ensemble P50 (median) and variance at target_utc."""
        target = (
            target_utc if target_utc.tzinfo else target_utc.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)
        n_hours = len(day_timestamps)
        n_members = len(bias_trajectories)

        if target <= day_timestamps[0]:
            vals = [bias_trajectories[m][0] for m in range(n_members)]
        elif target >= day_timestamps[-1]:
            vals = [bias_trajectories[m][-1] for m in range(n_members)]
        else:
            hi = next(i for i in range(1, n_hours) if day_timestamps[i] >= target)
            lo = hi - 1
            span = (day_timestamps[hi] - day_timestamps[lo]).total_seconds()
            alpha = (target - day_timestamps[lo]).total_seconds() / span if span > 0 else 0.0
            vals = [
                bias_trajectories[m][lo] + alpha * (bias_trajectories[m][hi] - bias_trajectories[m][lo])
                for m in range(n_members)
            ]

        sorted_vals = sorted(vals)
        mid = n_members // 2
        if n_members % 2 == 1:
            p50_val = sorted_vals[mid]
        else:
            p50_val = 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])
        mean_val = sum(vals) / n_members
        var_val = sum((v - mean_val) ** 2 for v in vals) / n_members
        return p50_val, var_val

    def compute_intraday_shifted_trajectories(
        self,
        day_timestamps: Sequence[datetime],
        bias_trajectories: Sequence[Sequence[float]],
        latest_obs_utc: datetime,
        latest_temp_c: float,
    ) -> tuple[list[list[float]], float, float]:
        """Apply decaying Intraday Residual Shift ``alpha * (METAR_now - Model_P50(now))``.

        Returns ``(shifted_trajectories, residual_c, alpha)`` where hours at or after
        ``latest_obs_utc`` are shifted by ``alpha * residual_c * exp(-dt / decay_hours)``.
        """
        obs_utc = (
            latest_obs_utc if latest_obs_utc.tzinfo else latest_obs_utc.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)
        model_p50_c, ens_var_c = self._ensemble_stats_at_time(
            day_timestamps,
            bias_trajectories,
            obs_utc,
        )
        residual_c = latest_temp_c - model_p50_c
        prior_var = max(ens_var_c, 0.25)
        alpha = prior_var / (prior_var + self.obs_noise_c ** 2)

        shifts: list[float] = []
        for ts in day_timestamps:
            ts_utc = (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
            if ts_utc < obs_utc:
                shifts.append(0.0)
            else:
                dt_hours = (ts_utc - obs_utc).total_seconds() / 3600.0
                shifts.append(alpha * residual_c * math.exp(-dt_hours / self.intraday_decay_hours))

        shifted = [
            [traj[idx] + shifts[idx] for idx in range(len(day_timestamps))]
            for traj in bias_trajectories
        ]
        return shifted, residual_c, alpha

    def _compute_external_mos_anchor_shift(
        self,
        *,
        ensemble: EnsembleSnapshot,
        polarity: Polarity,
        emos_mean_c: float,
        emos_std_c: float | None = None,
    ) -> float:
        """Blend bounded external $0 MOS anchors (MOSMIX/NBM/NWS) weighted by inverse variance (E_TTT)."""
        shift_c, _ = compute_external_mos_posterior(
            ensemble=ensemble,
            polarity=polarity,
            emos_mean_c=emos_mean_c,
            emos_std_c=emos_std_c,
            mos_anchor_weight=self.mos_anchor_weight,
            sigma_shrink_strength=0.0,
        )
        return shift_c

    def calibrate_day_trajectories(
        self,
        day_trajectories: Sequence[Sequence[float]],
        *,
        bias_c: float,
        scale: float,
    ) -> list[list[float]]:
        """Apply Layer 2 Station Bias offset and EMOS spread scaling to hourly member trajectories."""
        n_members = len(day_trajectories)
        if n_members == 0:
            return []
        n_hours = len(day_trajectories[0])
        hourly_means = [
            sum(day_trajectories[m][h] for m in range(n_members)) / n_members
            for h in range(n_hours)
        ]
        return [
            [
                hourly_means[h] + bias_c + scale * (day_trajectories[m][h] - hourly_means[h])
                for h in range(n_hours)
            ]
            for m in range(n_members)
        ]

    def _apply_intraday_layer(
        self,
        station: Station,
        event: WeatherEvent,
        day_timestamps: Sequence[datetime],
        bias_trajectories: Sequence[Sequence[float]],
        bias_extremes_c: Sequence[float],
        intraday_metars: Sequence[MetarObservation],
        station_tz: ZoneInfo,
        decision_time: datetime,
        strict_temporal: bool,
        *,
        ensemble: EnsembleSnapshot | None = None,
        layer2: PremarketLayer2State | None = None,
    ) -> tuple[list[float], list[bool]]:
        valid_obs = self._filter_valid_intraday_metars(
            intraday_metars=intraday_metars,
            station_icao=station.icao,
            local_date=event.local_date,
            station_tz=station_tz,
            decision_time=decision_time,
            strict_temporal=strict_temporal,
        )
        if not valid_obs:
            no_impossible = [False] * len(event.buckets)
            probs = map_extremes_c_to_probabilities(
                bias_extremes_c,
                event.buckets,
                no_impossible,
                remark_tenths_enabled=event.remark_tenths_enabled,
                smoothing_alpha=self.smoothing_alpha,
            )
            return probs, no_impossible

        obs_temps_c = [
            self.obs_settlement_temp_c(obs, event.remark_tenths_enabled)
            for obs in valid_obs
        ]
        realized_extreme_c = (
            max(obs_temps_c) if event.polarity == Polarity.HIGHEST else min(obs_temps_c)
        )
        realized_extreme_unit = to_event_unit(realized_extreme_c, event.unit)
        impossible_mask = self.compute_impossible_mask(
            event.buckets,
            event.polarity,
            realized_extreme_unit,
        )

        latest_obs = valid_obs[-1]
        latest_obs_utc = (
            latest_obs.observed_at_utc
            if latest_obs.observed_at_utc.tzinfo
            else latest_obs.observed_at_utc.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)

        if self.use_intraday_nowcast and day_timestamps and bias_trajectories and ensemble is not None:
            rp_key = region_polarity_key(station, event.polarity)
            fam_w_full = self.regional_family_weights.get(rp_key, (0.5, 0.25, 0.25))
            fam_w = (fam_w_full[0], fam_w_full[1] + (fam_w_full[3] if len(fam_w_full) >= 4 else 0.0), fam_w_full[2])
            if self.use_unbiased_intraday_prior and layer2 is not None:
                eff_old3_bias = (
                    layer2.old3_bias_c if layer2.old3_bias_c is not None else layer2.bias_c
                )
                curve_bias = eff_old3_bias
                hr_curve_bias = layer2.hr_bias_c if layer2.hr_bias_c is not None else layer2.bias_c
                ai_curve_bias = layer2.ai_bias_c if layer2.ai_bias_c is not None else layer2.bias_c
                mos_curve_bias = layer2.mos_bias_c if layer2.mos_bias_c is not None else 0.0
                if self.use_v4_6_aligned_calibration and layer2.debiased_old3_c is not None:
                    old3_anchor_remove_c = layer2.mu_c - layer2.debiased_old3_c
                else:
                    old3_anchor_remove_c = (layer2.mu_c - layer2.raw_mean_c) - eff_old3_bias
                post_blend_shift_c = layer2.post_blend_shift_c
            else:
                curve_bias = (layer2.mu_c - layer2.raw_mean_c) if layer2 is not None else 0.0
                hr_curve_bias = None
                ai_curve_bias = None
                mos_curve_bias = None
                old3_anchor_remove_c = 0.0
                post_blend_shift_c = 0.0
            prior_curve = build_intraday_prior_curve(
                station=station,
                polarity=event.polarity,
                local_date_iso=event.local_date.isoformat(),
                day_timestamps=day_timestamps,
                bias_trajectories=bias_trajectories,
                ensemble=ensemble,
                decision_time=decision_time,
                bias_c=curve_bias,
                family_weights=fam_w_full if self.use_v4_4_calibration else fam_w,
                model_weights=self._model_weights_for_pool(rp_key),
                apply_minutely_15=(not self.use_premarket_minutely_15) and (not self.use_per_model_debias),
                hr_bias_c=hr_curve_bias,
                ai_bias_c=ai_curve_bias,
                mos_bias_c=mos_curve_bias,
                per_model_biases_c=layer2.model_biases_c if (self.use_v4_4_calibration and layer2 is not None) else None,
                use_clean_shadow_pools=self.use_v4_4_calibration,
                include_icon_eu_in_highres=(
                    self.include_icon_eu_in_eu_highres and region_of_station(station) == "EU"
                ),
                old3_anchor_remove_c=old3_anchor_remove_c,
                post_blend_shift_c=post_blend_shift_c,
                blend_ai_hourly_std_weight=0.50 if self.use_v4_5_intraday_nowcast else 0.0,
                skip_legacy_lamp_shift=(
                    self.skip_legacy_lamp_shift
                    if self.skip_legacy_lamp_shift is not None
                    else (self.use_v4_5_intraday_nowcast and self.use_lamp_taf_anchors)
                ),
                use_v4_6_aligned_calibration=self.use_v4_6_aligned_calibration,
                exclude_models=self._excluded_shadow_models(
                    region_of_station(station), station=station, polarity=event.polarity
                ),
                enable_v4_6_3_shadow_models=(
                    self.enable_v4_6_3_shadow_models or self.enable_phase2_d0_allowlist
                ),
                replace_icon_d2_with_d2_eps=self.enable_phase2_d0_allowlist,
                enable_ncep_aigefs025_slot=self.enable_ncep_aigefs025_slot,
            )
            nowcast_feats = extract_intraday_metar_features(
                valid_obs=valid_obs,
                obs_temps_c=obs_temps_c,
                day_timestamps=day_timestamps,
                prior_mean_curve_c=prior_curve.mean_curve_c,
                station_tz=station_tz,
                polarity=event.polarity,
                ensemble=ensemble,
                align_cloud_cover_to_day=self.align_cloud_cover_to_day,
                slope_residual_scale=0.35 if self.use_v4_5_intraday_nowcast else 1.0,
                base_trend_decay_hours=1.8 if self.use_v4_5_intraday_nowcast else 2.5,
            )
            adj_mean, adj_std = adjust_future_prior_curves(
                day_timestamps=day_timestamps,
                prior_mean_curve_c=prior_curve.mean_curve_c,
                prior_std_curve_c=prior_curve.std_curve_c,
                latest_obs_utc=latest_obs_utc,
                features=nowcast_feats,
            )
            obs_points = [
                (
                    (
                        obs.observed_at_utc
                        if obs.observed_at_utc.tzinfo
                        else obs.observed_at_utc.replace(tzinfo=timezone.utc)
                    ).astimezone(timezone.utc),
                    temp_c,
                )
                for obs, temp_c in zip(valid_obs, obs_temps_c)
            ]
            if self.use_v4_1_censored_max:
                has_rmk_tenths = event.remark_tenths_enabled and any(o.has_remark_tenths for o in valid_obs)
                cm_obs_noise = 0.15 if has_rmk_tenths else 0.35
                cm_n_sims = 1000
                cm_future_noise_scale = 0.5
                if len(obs_points) >= 2:
                    spacings = [
                        (obs_points[i][0] - obs_points[i - 1][0]).total_seconds() / 60.0
                        for i in range(1, len(obs_points))
                        if obs_points[i][0] > obs_points[i - 1][0]
                    ]
                    step_min = 30 if (spacings and float(np.median(spacings)) <= 40.0) else 60
                else:
                    step_min = 60 if station.country.strip().upper() in {"US", "CA"} else 30
                cm_res = simulate_censored_extreme(
                    day_timestamps=day_timestamps,
                    prior_mean_curve_c=adj_mean,
                    prior_std_curve_c=adj_std,
                    obs_points=obs_points,
                    polarity=event.polarity,
                    seed_key=f"{event.event_id}:{latest_obs_utc.isoformat()}",
                    n_simulations=cm_n_sims,
                    obs_noise_c=cm_obs_noise,
                    include_future_obs_noise=True,
                    student_t_df=self.student_t_df,
                    future_step_minutes=step_min,
                    future_obs_noise_scale=cm_future_noise_scale,
                    diurnal_decoupling=self.use_diurnal_censored_max,
                )
            else:
                cm_res = simulate_censored_extreme(
                    day_timestamps=day_timestamps,
                    prior_mean_curve_c=adj_mean,
                    prior_std_curve_c=adj_std,
                    obs_points=obs_points,
                    polarity=event.polarity,
                    seed_key=f"{event.event_id}:{latest_obs_utc.isoformat()}",
                    obs_noise_c=min(self.obs_noise_c, 0.35),
                )
            nowcast_probs = map_extremes_c_to_probabilities(
                cm_res.simulated_extremes_c,
                event.buckets,
                impossible_mask,
                remark_tenths_enabled=event.remark_tenths_enabled,
                smoothing_alpha=self.smoothing_alpha,
            )
            if self.distribution_mode == "student_t_cdf" and layer2 is not None:
                eff_pre_close_cap = self.max_pre_close_nowcast_weight
                if self.use_v4_5_intraday_nowcast:
                    post_peak_cushion_c = (
                        realized_extreme_c - obs_temps_c[-1]
                        if event.polarity == Polarity.HIGHEST
                        else obs_temps_c[-1] - realized_extreme_c
                    )
                    if cm_res.lock_probability >= 0.98 and post_peak_cushion_c >= 1.0:
                        eff_pre_close_cap = max(eff_pre_close_cap, 0.995)
                w_nowcast = compute_kalman_nowcast_weight(
                    prior_std_curve_c=adj_std,
                    simulated_extremes_c=cm_res.simulated_extremes_c,
                    lock_probability=cm_res.lock_probability,
                    obs_count=len(valid_obs),
                    day_timestamps=day_timestamps,
                    prior_mean_curve_c=adj_mean,
                    latest_obs_utc=latest_obs_utc,
                    polarity=event.polarity,
                    soft_early_ramp=self.use_v4_1_censored_max,
                    max_pre_close_weight=eff_pre_close_cap,
                )
                blended_probs = blend_prior_and_nowcast_probs(
                    prior_probs=layer2.bias_probs,
                    nowcast_probs=nowcast_probs,
                    impossible_mask=impossible_mask,
                    nowcast_weight=w_nowcast,
                    use_log_opinion_pool=self.use_log_opinion_nowcast_blend,
                )
                return blended_probs, impossible_mask
            return nowcast_probs, impossible_mask

        if self.use_censored_max and day_timestamps and bias_trajectories:
            n_members = len(bias_trajectories)
            n_hours = len(day_timestamps)
            prior_mean_curve_c: list[float] = []
            prior_std_curve_c: list[float] = []
            for h in range(n_hours):
                col = [bias_trajectories[m][h] for m in range(n_members)]
                col_mean = sum(col) / n_members
                col_var = sum((v - col_mean) ** 2 for v in col) / n_members
                prior_mean_curve_c.append(col_mean)
                prior_std_curve_c.append(math.sqrt(col_var))

            obs_points = [
                (
                    (
                        obs.observed_at_utc
                        if obs.observed_at_utc.tzinfo
                        else obs.observed_at_utc.replace(tzinfo=timezone.utc)
                    ).astimezone(timezone.utc),
                    temp_c,
                )
                for obs, temp_c in zip(valid_obs, obs_temps_c)
            ]
            cm_res = simulate_censored_extreme(
                day_timestamps=day_timestamps,
                prior_mean_curve_c=prior_mean_curve_c,
                prior_std_curve_c=prior_std_curve_c,
                obs_points=obs_points,
                polarity=event.polarity,
                seed_key=f"{event.event_id}:{latest_obs_utc.isoformat()}",
                obs_noise_c=min(self.obs_noise_c, 0.35),
            )
            intraday_extremes_c = cm_res.simulated_extremes_c
        else:
            latest_temp_c = obs_temps_c[-1]
            shifted_trajectories, _, _ = self.compute_intraday_shifted_trajectories(
                day_timestamps,
                bias_trajectories,
                latest_obs_utc,
                latest_temp_c,
            )

            future_indices = [
                idx for idx, ts in enumerate(day_timestamps) if ts > latest_obs_utc
            ]

            intraday_extremes_c = []
            for shifted_traj in shifted_trajectories:
                future_vals = [shifted_traj[idx] for idx in future_indices]
                if event.polarity == Polarity.HIGHEST:
                    intraday_extremes_c.append(max([realized_extreme_c, *future_vals]))
                else:
                    intraday_extremes_c.append(min([realized_extreme_c, *future_vals]))

        intraday_probs = map_extremes_c_to_probabilities(
            intraday_extremes_c,
            event.buckets,
            impossible_mask,
            remark_tenths_enabled=event.remark_tenths_enabled,
            smoothing_alpha=self.smoothing_alpha,
        )
        return intraday_probs, impossible_mask

    def evaluate_premarket_layer2(
        self,
        *,
        station: Station,
        event: WeatherEvent,
        ensemble: EnsembleSnapshot,
        day_indices: Sequence[int],
        day_trajectories: Sequence[Sequence[float]],
        raw_extremes_c: Sequence[float],
        decision_time: datetime,
        recent_bias_obs: Sequence[DailyBiasObservation] = (),
        global_bias_obs: Sequence[DailyBiasObservation] = (),
        strict_temporal: bool = False,
    ) -> PremarketLayer2State:
        """Compute Layer 2 calibrated distribution state shared across inference and walk-forward audits."""
        eff_recent_bias, eff_global_bias = self._merge_warmstart_bias(
            station_icao=station.icao,
            polarity=event.polarity,
            recent_bias_obs=recent_bias_obs,
            global_bias_obs=global_bias_obs,
            decision_time=decision_time,
        )
        no_impossible = [False] * len(event.buckets)
        raw_mean_c = sum(raw_extremes_c) / len(raw_extremes_c)
        raw_std_c = math.sqrt(
            sum((x - raw_mean_c) ** 2 for x in raw_extremes_c) / max(1, len(raw_extremes_c))
        )

        if self.distribution_mode == "student_t_cdf":
            rp_key = region_polarity_key(station, event.polarity)
            station_region = region_of_station(station)
            extra_hr: tuple[str, ...] = (
                ("icon_eu",) if (self.include_icon_eu_in_eu_highres and station_region == "EU") else ()
            )
            mean_curve: list[float] = []
            hours_to_peak: float | None = None
            hours_to_close: float | None = None
            peak_utc: datetime | None = None
            if day_trajectories and day_indices:
                n_h = len(day_indices)
                mean_curve = [
                    sum(traj[h] for traj in day_trajectories) / len(day_trajectories)
                    for h in range(n_h)
                ]
                ext_pos = (
                    int(np.argmax(mean_curve))
                    if event.polarity == Polarity.HIGHEST
                    else int(np.argmin(mean_curve))
                )
                raw_peak_ts = ensemble.hourly_timestamps_utc[day_indices[ext_pos]]
                peak_utc = (
                    raw_peak_ts if raw_peak_ts.tzinfo else raw_peak_ts.replace(tzinfo=timezone.utc)
                ).astimezone(timezone.utc)
                hours_to_peak = max(0.0, (peak_utc - decision_time).total_seconds() / 3600.0)
                raw_end_ts = ensemble.hourly_timestamps_utc[day_indices[-1]]
                end_day_utc = (
                    raw_end_ts if raw_end_ts.tzinfo else raw_end_ts.replace(tzinfo=timezone.utc)
                ).astimezone(timezone.utc)
                hours_to_close = max(0.0, (end_day_utc - decision_time).total_seconds() / 3600.0)

            nwp_w = self.regional_nwp_weights.get(rp_key, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
            weighted_active = self.use_regional_nwp_weights and has_weighted_nwp_means(
                ensemble, day_indices, event.polarity
            )
            shadow_active = False
            exclude_shadow_models = self._excluded_shadow_models(
                station_region, station=station, polarity=event.polarity
            )
            drop_gfs_mu = self._drop_gfs_mu_only(station, event.polarity)
            drop_nbm_if_dnwp = self._drop_nbm_when_dnwp_present(station, event.polarity)
            if self.use_shadow_phys_ai:
                fam_w_full = self.regional_family_weights.get(rp_key, (0.5, 0.25, 0.25))
                fam_w = (fam_w_full[0], fam_w_full[1], fam_w_full[2])
                w_mean_c, im_var_c, raw_mean_c, shadow_active = compute_phys_ai_mean_and_var(
                    ensemble=ensemble,
                    local_date=event.local_date,
                    station_timezone=station.timezone,
                    day_indices=day_indices,
                    polarity=event.polarity,
                    raw_extremes_c=raw_extremes_c,
                    nwp_weights=nwp_w if self.use_regional_nwp_weights else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                    family_weights=fam_w,
                    model_weights=self._model_weights_for_pool(rp_key),
                    extra_highres_models=extra_hr,
                    use_v4_6_aligned_calibration=self.use_v4_6_aligned_calibration,
                    use_direct_nwp_override=self.use_direct_nwp_override,
                    exclude_models=exclude_shadow_models,
                    enable_v4_6_3_shadow_models=(self.enable_v4_6_3_shadow_models or self.enable_phase2_d0_allowlist),
                    drop_gfs_mu_only=drop_gfs_mu,
                    enable_ncep_aigefs025_slot=self.enable_ncep_aigefs025_slot,
                    drop_nbm_when_dnwp_present=drop_nbm_if_dnwp,
                    replace_icon_d2_with_d2_eps=self.enable_phase2_d0_allowlist,
                    blend_aifs_ens_with_single=self.enable_phase2_d0_allowlist,
                )
            elif self.use_regional_nwp_weights:
                w_mean_c, im_var_c, raw_mean_c = compute_weighted_nwp_mean_and_var(
                    ensemble=ensemble,
                    day_indices=day_indices,
                    polarity=event.polarity,
                    raw_extremes_c=raw_extremes_c,
                    weights=nwp_w,
                    drop_gfs_mu_only=drop_gfs_mu,
                )
            else:
                w_mean_c = raw_mean_c
                im_var_c = raw_std_c * raw_std_c

            if self.use_shadow_phys_ai:
                basis_aligned = (not self.align_warmstart_bias_basis) or (
                    shadow_active and ((not self.use_regional_nwp_weights) or weighted_active)
                )
            else:
                basis_aligned = (
                    (not self.align_warmstart_bias_basis)
                    or (not self.use_regional_nwp_weights)
                    or weighted_active
                )
            obs_field: Literal["forecast_extreme_c", "raw_forecast_extreme_c"] = (
                "forecast_extreme_c" if basis_aligned else "raw_forecast_extreme_c"
            )
            bias_hl = self.bias_half_life_days if self.bias_half_life_days is not None else 14.0
            scale_hl = self.scale_half_life_days if self.scale_half_life_days is not None else 21.0
            fam_var: float | None = None
            per_family_mu_c: float | None = None
            per_family_bias_c: float | None = None
            old3_bias_c: float | None = None
            debiased_old3_val: float | None = None
            hr_bias_c: float | None = None
            ai_bias_c: float | None = None
            mos_bias_c: float | None = None
            model_biases_c: dict[str, float] | None = None
            mos_shadow_used = False
            if self.use_shadow_phys_ai and shadow_active and (
                self.use_family_variance or self.use_per_family_debias or self.use_per_model_debias
            ):
                eff_nwp_w = nwp_w if self.use_regional_nwp_weights else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                pool_model_w: Mapping[str, float] = self._model_weights_for_pool(rp_key)
                mu_old3_f, mu_hr_f, mu_ai_f, _, _ = extract_phys_ai_family_means(
                    ensemble=ensemble,
                    local_date=event.local_date,
                    station_timezone=station.timezone,
                    day_indices=day_indices,
                    polarity=event.polarity,
                    raw_extremes_c=raw_extremes_c,
                    nwp_weights=eff_nwp_w,
                    model_weights=pool_model_w,
                    extra_highres_models=extra_hr,
                    use_v4_6_aligned_calibration=self.use_v4_6_aligned_calibration,
                    use_direct_nwp_override=self.use_direct_nwp_override,
                    exclude_models=exclude_shadow_models,
                    enable_v4_6_3_shadow_models=(self.enable_v4_6_3_shadow_models or self.enable_phase2_d0_allowlist),
                    drop_gfs_mu_only=drop_gfs_mu,
                    enable_ncep_aigefs025_slot=self.enable_ncep_aigefs025_slot,
                    drop_nbm_when_dnwp_present=drop_nbm_if_dnwp,
                    replace_icon_d2_with_d2_eps=self.enable_phase2_d0_allowlist,
                    blend_aifs_ens_with_single=self.enable_phase2_d0_allowlist,
                )
                if self.use_per_model_debias:
                    fam_w_pm: Sequence[float] = self.regional_family_weights.get(rp_key, (0.5, 0.25, 0.25))
                    shadow_ext_map = extract_shadow_model_extremes_c(
                        ensemble=ensemble,
                        local_date=event.local_date,
                        station_timezone=station.timezone,
                        polarity=event.polarity,
                        use_v4_6_aligned_calibration=self.use_v4_6_aligned_calibration,
                        use_direct_nwp_override=self.use_direct_nwp_override,
                        use_clean_direct_nwp_slots=self.use_clean_direct_nwp_slots,
                        exclude_models=exclude_shadow_models,
                        enable_ncep_aigefs025_slot=self.enable_ncep_aigefs025_slot,
                        drop_nbm_when_dnwp_present=drop_nbm_if_dnwp,
                        replace_icon_d2_with_d2_eps=self.enable_phase2_d0_allowlist,
                        blend_aifs_ens_with_single=self.enable_phase2_d0_allowlist,
                    )
                    if self.enable_adaweather_online_weights and len(shadow_ext_map) >= 2:
                        from weather_quant.discovery.stations import STATION_CATALOG

                        same_reg_icaos = frozenset(
                            st_c.icao.strip().upper()
                            for st_c in STATION_CATALOG.values()
                            if region_of_station(st_c) == station_region
                        )
                        ada_w = dict(pool_model_w)
                        ada_hr_cands = [
                            m for m in (*CONVECTIVE_HIGHRES_MODELS, *CLEAN_DNWP_HIGHRES_MODELS, *extra_hr)
                            if m in shadow_ext_map
                        ]
                        ada_ai_cands = [
                            m for m in (
                                "ecmwf_aifs025_single",
                                "ncep_aigfs025",
                                "dwd_aicon_global_native",
                                "ncep_aigefs025",
                                *V4_6_3_AI_SHADOW_MODELS,
                                *CLEAN_DNWP_AI_MODELS,
                            )
                            if m in shadow_ext_map
                        ]
                        ada_mos_cands = [
                            m for m in (*MOS_SHADOW_MODELS, *CLEAN_DNWP_MOS_MODELS)
                            if m in shadow_ext_map
                        ]
                        for cands_pool in (ada_hr_cands, ada_ai_cands, ada_mos_cands):
                            if len(cands_pool) >= 2:
                                ada_w = compute_adaweather_model_weights(
                                    base_weights=ada_w,
                                    candidate_models=cands_pool,
                                    global_bias_obs=eff_global_bias,
                                    event_local_date=event.local_date,
                                    decision_time=decision_time,
                                    same_region_icaos=same_reg_icaos,
                                    window_days=self.bias_window_days,
                                    gamma=self.adaweather_gamma,
                                    eta=self.adaweather_eta,
                                    blend_lambda=self.adaweather_lambda,
                                    min_obs_days=self.adaweather_min_obs_days,
                                    bias_half_life_days=bias_hl,
                                    bias_shrinkage_days=self.bias_shrinkage_days,
                                    strict_temporal=strict_temporal,
                                )
                        pool_model_w = ada_w
                    if self.use_horizon_family_weights:
                        has_mos_shadow = any(m in shadow_ext_map for m in MOS_SHADOW_MODELS) or (
                            self.use_clean_direct_nwp_slots
                            and any(k in CLEAN_DNWP_MOS_MODELS for k in shadow_ext_map)
                        )
                        fam_w_pm = compute_horizon_adjusted_family_weights(
                            fam_w_pm, hours_to_peak, has_mos=has_mos_shadow
                        )
                    pm_res = compute_debiased_per_model_details(
                        mu_old3=mu_old3_f,
                        shadow_extremes=shadow_ext_map,
                        family_weights=fam_w_pm,
                        model_weights=pool_model_w,
                        recent_bias_obs=eff_recent_bias,
                        global_bias_obs=eff_global_bias,
                        event_local_date=event.local_date,
                        decision_time=decision_time,
                        window_days=self.bias_window_days,
                        half_life_days=bias_hl,
                        shrinkage_days=self.bias_shrinkage_days,
                        strict_temporal=strict_temporal,
                        use_robust_t_location=self.use_robust_t_bias,
                        location_nu=self.student_t_df,
                        extra_highres_models=extra_hr,
                        skip_synoptic_fallback=self.use_v4_6_aligned_calibration,
                        use_clean_direct_nwp_slots=self.use_clean_direct_nwp_slots,
                        enable_v4_6_3_shadow_models=(self.enable_v4_6_3_shadow_models or self.enable_phase2_d0_allowlist),
                        enable_ncep_aigefs025_slot=self.enable_ncep_aigefs025_slot,
                    )
                    per_family_mu_c = pm_res.debiased_mean_c
                    per_family_bias_c = pm_res.effective_bias_c
                    old3_bias_c = pm_res.old3_bias_c
                    debiased_old3_val = pm_res.debiased_old3_c
                    hr_bias_c = pm_res.hr_bias_c
                    ai_bias_c = pm_res.ai_bias_c
                    mos_bias_c = pm_res.mos_bias_c
                    model_biases_c = pm_res.model_biases_c
                    mos_shadow_used = pm_res.debiased_mos_c is not None
                    if self.use_family_variance:
                        fam_var = pm_res.fam_var
                elif self.use_per_family_debias:
                    fam_w_3 = self.regional_family_weights.get(rp_key, (0.5, 0.25, 0.25))
                    fam_w = (fam_w_3[0], fam_w_3[1], fam_w_3[2])
                    (
                        per_family_mu_c,
                        computed_fam_var,
                        per_family_bias_c,
                        old3_bias_c,
                        hr_bias_c,
                        ai_bias_c,
                    ) = compute_debiased_family_details(
                        mu_old3=mu_old3_f,
                        mu_hr=mu_hr_f,
                        mu_ai=mu_ai_f,
                        family_weights=fam_w,
                        recent_bias_obs=eff_recent_bias,
                        global_bias_obs=eff_global_bias,
                        event_local_date=event.local_date,
                        decision_time=decision_time,
                        window_days=self.bias_window_days,
                        half_life_days=bias_hl,
                        shrinkage_days=self.bias_shrinkage_days,
                        strict_temporal=strict_temporal,
                        use_robust_t_location=self.use_robust_t_bias,
                        location_nu=self.student_t_df,
                    )
                    if self.use_family_variance:
                        fam_var = computed_fam_var
                elif self.use_family_variance:
                    fam_var = compute_debiased_family_var(
                        mu_old3=mu_old3_f,
                        mu_hr=mu_hr_f,
                        mu_ai=mu_ai_f,
                        recent_bias_obs=eff_recent_bias,
                        global_bias_obs=eff_global_bias,
                        event_local_date=event.local_date,
                        decision_time=decision_time,
                        window_days=self.bias_window_days,
                        half_life_days=bias_hl,
                        shrinkage_days=self.bias_shrinkage_days,
                        strict_temporal=strict_temporal,
                    )

            if fam_var is not None:
                c0_f, c1_f, c2_f = self.regional_family_het_var.get(
                    rp_key, DEFAULT_REGIONAL_FAMILY_HET_VAR.get(rp_key, (0.85, 0.20, 1.25))
                )
                het_std_c = max(0.35, math.sqrt(max(0.05, c0_f + c1_f * im_var_c + c2_f * fam_var)))
            else:
                c0, c1 = self.regional_het_var.get(rp_key, (1.0, 0.2))
                het_std_c = max(0.35, math.sqrt(max(0.05, c0 + c1 * im_var_c)))

            if per_family_mu_c is not None and per_family_bias_c is not None:
                bias_c = per_family_bias_c
                base_mu_c = per_family_mu_c
            else:
                bias_c = compute_ewma_station_bias(
                    recent_bias_obs=eff_recent_bias,
                    global_bias_obs=eff_global_bias,
                    event_local_date=event.local_date,
                    decision_time=decision_time,
                    window_days=self.bias_window_days,
                    half_life_days=bias_hl,
                    shrinkage_days=self.bias_shrinkage_days,
                    strict_temporal=strict_temporal,
                    use_robust_t_location=self.use_robust_t_bias,
                    location_nu=self.student_t_df,
                    obs_field=obs_field,
                )
                base_mu_c = w_mean_c + bias_c

            premarket_m15_delta_c = 0.0
            if self.use_premarket_minutely_15 and shadow_active:
                premarket_m15_delta_c = extract_minutely_15_peak_delta_c(
                    ensemble,
                    event.local_date,
                    station.timezone,
                    event.polarity,
                    exclude_models=exclude_shadow_models,
                )
                base_mu_c += premarket_m15_delta_c

            sigma_mult = compute_ewma_t_mle_scale(
                recent_bias_obs=eff_recent_bias,
                global_bias_obs=eff_global_bias,
                station_bias_c=bias_c,
                het_std_fallback_c=het_std_c,
                event_local_date=event.local_date,
                decision_time=decision_time,
                nu=self.student_t_df,
                window_days=self.bias_window_days,
                half_life_days=scale_hl,
                strict_temporal=strict_temporal,
                obs_field=obs_field,
            )
            horizon_mult = 1.0
            if self.use_horizon_sigma_scaling and hours_to_peak is not None:
                horizon_mult = compute_horizon_sigma_multiplier(
                    hours_to_peak,
                    ref_hours=self.horizon_sigma_ref_hours,
                    floor_mult=self.horizon_sigma_floor,
                )
            sigma_prior_c = max(0.35, het_std_c * sigma_mult * horizon_mult)
            if self.ai_ensemble_spread_weight > 0.0:
                ai_std = extract_ai_ensemble_daily_std_c(
                    ensemble,
                    event.local_date,
                    event.polarity,
                    aifs51_only=self.ai_spread_aifs51_only,
                )
                if ai_std is not None:
                    ai_cal_var = 0.16 + (1.10 * ai_std) ** 2
                    w_ai_var = self.ai_ensemble_spread_weight
                    sigma_prior_c = max(
                        0.35,
                        math.sqrt((1.0 - w_ai_var) * (sigma_prior_c ** 2) + w_ai_var * ai_cal_var),
                    )
            taf_bias_c = 0.0
            if self.enable_intl_taf_anchor:
                taf_slot = extract_taf_shadow_slot_c(ensemble, event.local_date, event.polarity)
                if taf_slot is not None:
                    taf_bias_c = compute_shadow_slot_ewma_bias(
                        model_name=taf_slot[0],
                        recent_bias_obs=eff_recent_bias,
                        global_bias_obs=eff_global_bias,
                        event_local_date=event.local_date,
                        decision_time=decision_time,
                        window_days=self.bias_window_days,
                        half_life_days=bias_hl,
                        shrinkage_days=self.bias_shrinkage_days,
                        strict_temporal=strict_temporal,
                        use_robust_t_location=self.use_robust_t_bias,
                        location_nu=self.student_t_df,
                    )
            skip_us_daytime_anchors = False
            if (
                self.enable_us_midnight_cold_front_anchor_guard
                and station_region == "US"
                and event.polarity == Polarity.HIGHEST
                and peak_utc is not None
                and mean_curve
                and day_indices
            ):
                try:
                    cf_tz: timezone | ZoneInfo = ZoneInfo(station.timezone)
                except Exception:
                    cf_tz = timezone.utc
                if peak_utc.astimezone(cf_tz).hour < 6:
                    daytime_vals: list[float] = []
                    for pos, idx_h in enumerate(day_indices):
                        raw_h_ts = ensemble.hourly_timestamps_utc[idx_h]
                        h_u = (
                            raw_h_ts if raw_h_ts.tzinfo else raw_h_ts.replace(tzinfo=timezone.utc)
                        ).astimezone(timezone.utc)
                        if 9 <= h_u.astimezone(cf_tz).hour <= 18:
                            daytime_vals.append(mean_curve[pos])
                    if daytime_vals and (max(mean_curve) - max(daytime_vals)) >= self.us_midnight_cold_front_min_excess_c:
                        skip_us_daytime_anchors = True
            anchor_shift_c, sigma_scale = compute_external_mos_posterior(
                ensemble=ensemble,
                polarity=event.polarity,
                emos_mean_c=base_mu_c,
                emos_std_c=sigma_prior_c,
                mos_anchor_weight=self.mos_anchor_weight,
                sigma_shrink_strength=self.mos_sigma_shrink_strength,
                skip_nbm_anchor=mos_shadow_used,
                local_date=event.local_date if (self.use_v4_4_calibration or self.use_direct_nwp_anchor) else None,
                use_lamp_taf_anchors=self.use_lamp_taf_anchors,
                hours_to_close=hours_to_close,
                region=station_region,
                use_v4_6_aligned_calibration=self.use_v4_6_aligned_calibration,
                enable_asia_mosmix_anchor=self.enable_asia_mosmix_anchor,
                dedupe_nbm_anchor=self.dedupe_nbm_anchor,
                use_direct_nwp_anchor=self.use_direct_nwp_anchor,
                station_timezone=station.timezone,
                enable_intl_taf_anchor=self.enable_intl_taf_anchor,
                taf_bias_c=taf_bias_c,
                us_lowest_lamp_unc_c=self.us_lowest_lamp_unc_c,
                skip_us_daytime_anchors=skip_us_daytime_anchors,
            )
            dtr_kalman_shift_c = 0.0
            if self.enable_dtr_kalman_bias:
                dtr_fcst_c = extract_forecast_dtr_c(day_trajectories)
                dtr_kalman_shift_c = compute_dtr_kalman_adjustment_c(
                    dtr_fcst_c=dtr_fcst_c,
                    recent_bias_obs=eff_recent_bias,
                    event_local_date=event.local_date,
                    decision_time=decision_time,
                    window_days=self.bias_window_days,
                    min_obs=self.dtr_kalman_min_obs,
                    max_abs_beta=self.dtr_kalman_max_abs_beta,
                    strict_temporal=strict_temporal,
                )
            wn3_w = (
                self._wn3_gee_weight_for(station, event.polarity)
                if self.enable_wn3_gee_overlay
                else 0.0
            )
            wn3_val_c: float | None = None
            if self.enable_wn3_gee_overlay and wn3_w > 0.0:
                wn3_val_c = extract_wn3_gee_extreme_c(
                    ensemble,
                    event.local_date,
                    station.timezone,
                    event.polarity,
                    decision_time_utc=decision_time,
                )
            post_wn3_ar1_active = (
                self.enable_post_wn3_ar1
                and wn3_val_c is not None
                and wn3_w > 0.0
                and self.post_wn3_ar1_phi_by_polarity.get(event.polarity.value.upper(), 0.0) > 0.0
            )
            ar1_shift_c = 0.0
            if self.use_tsemos_ar1 and not post_wn3_ar1_active:
                ar1_seg_key = (
                    "LOWEST"
                    if event.polarity == Polarity.LOWEST
                    else (
                        "US_HIGHEST"
                        if station_region == "US"
                        else ("EU_HIGHEST" if station_region == "EU" else "OTHER_INTL_HIGHEST")
                    )
                )
                ar1_shift_c = compute_tsemos_ar1_shift_c(
                    recent_bias_obs=eff_recent_bias,
                    station_bias_c=bias_c,
                    event_local_date=event.local_date,
                    decision_time=decision_time,
                    segment_key=ar1_seg_key,
                    phi_by_segment=self.tsemos_ar1_phi_by_segment,
                    strict_temporal=strict_temporal,
                )
            nbp_rel_scale = (
                compute_nbp_relative_spread_scale(
                    ensemble=ensemble,
                    polarity=event.polarity,
                    region=station_region,
                    local_date=event.local_date,
                    alpha=self.nbp_rel_spread_alpha,
                    ref_span_c=self.nbp_rel_spread_ref_span_c,
                )
                if self.use_nbp_rel_spread
                else 1.0
            )
            atmo_lgb_shift_c = (
                compute_atmo_residual_lgb_shift_c(
                    station=station,
                    local_date=event.local_date,
                    polarity=event.polarity,
                    ensemble=ensemble,
                    base_mu_c=base_mu_c,
                    raw_std_c=raw_std_c,
                    peak_utc=peak_utc,
                    recent_bias_obs=eff_recent_bias,
                    station_bias_c=bias_c,
                    decision_time=decision_time,
                    weight=self.atmo_residual_weight,
                    clip_c=self.atmo_residual_clip_c,
                )
                if self.use_atmo_residual_lgb
                else 0.0
            )
            mu_c = base_mu_c + anchor_shift_c + ar1_shift_c + atmo_lgb_shift_c + dtr_kalman_shift_c
            wn3_delta_c = 0.0
            wn3_w_applied = 0.0
            wn3_bias_applied_c = 0.0
            if wn3_val_c is not None and wn3_w > 0.0:
                wn3_bias_c = self._compute_wn3_gee_bias_c(
                    station=station,
                    polarity=event.polarity,
                    event_local_date=event.local_date,
                    decision_time=decision_time,
                    recent_bias_obs=recent_bias_obs,
                    global_bias_obs=global_bias_obs,
                )
                mu_before_wn3 = mu_c
                mu_c = (1.0 - wn3_w) * mu_c + wn3_w * (wn3_val_c + wn3_bias_c)
                wn3_delta_c = mu_c - mu_before_wn3
                wn3_w_applied = wn3_w
                wn3_bias_applied_c = wn3_bias_c
            post_wn3_ar1_shift_c = (
                self._compute_post_wn3_ar1_shift_c(
                    station=station,
                    polarity=event.polarity,
                    event_local_date=event.local_date,
                    decision_time=decision_time,
                    recent_bias_obs=eff_recent_bias,
                    base_bias_c=bias_c,
                    wn3_bias_c=wn3_bias_applied_c,
                    wn3_weight=wn3_w_applied,
                    strict_temporal=strict_temporal,
                )
                if post_wn3_ar1_active
                else 0.0
            )
            wn3_dtr_spread_shift_c = self._compute_wn3_lowest_dtr_spread_shift_c(
                station=station,
                polarity=event.polarity,
                event_local_date=event.local_date,
                decision_time=decision_time,
                ensemble=ensemble,
                recent_bias_obs=recent_bias_obs,
                global_bias_obs=global_bias_obs,
                wn3_weight=wn3_w_applied,
            )
            mu_c = mu_c + post_wn3_ar1_shift_c + wn3_dtr_spread_shift_c
            sigma_c = max(0.35, sigma_prior_c * sigma_scale * nbp_rel_scale)
            if (
                self.enable_wn3_tail_guard
                and wn3_w_applied > 0.0
                and event.polarity.value.upper() in self.wn3_tail_guard_polarities
            ):
                _, wn3_guard_spread_c = extract_wn3_gee_dtr_and_spread_c(
                    ensemble,
                    event.local_date,
                    station.timezone,
                    event.polarity,
                    decision_time_utc=decision_time,
                )
                if (
                    wn3_guard_spread_c is not None
                    and math.isfinite(wn3_guard_spread_c)
                    and wn3_guard_spread_c > 0.0
                ):
                    wn3_guard_sigma_c = self.wn3_tail_guard_tau * (wn3_guard_spread_c / 2.5631031310892007)
                    if wn3_guard_sigma_c > sigma_c:
                        sigma_c = wn3_guard_sigma_c

            bounds_c = [
                bucket_effective_bounds_c(b, remark_tenths_enabled=event.remark_tenths_enabled)
                for b in event.buckets
            ]
            if self.use_shash_cdf:
                pol_key = event.polarity.value.upper()
                sh_skew, sh_tail, sh_scale_mult = self.shash_params_by_polarity.get(
                    pol_key, (0.0, 0.85, 1.0)
                )
                bias_probs = map_shash_cdf_to_probabilities(
                    mu_c=mu_c,
                    sigma_c=sigma_c * sh_scale_mult,
                    skew=sh_skew,
                    tail=sh_tail,
                    bounds_c=bounds_c,
                    impossible_mask=no_impossible,
                )
            else:
                bias_probs = map_student_t_cdf_to_probabilities(
                    mu_c=mu_c,
                    sigma_c=sigma_c,
                    nu=self.student_t_df,
                    bounds_c=bounds_c,
                    impossible_mask=no_impossible,
                )
            traj_scale = max(0.5, min(3.0, sigma_c / max(raw_std_c, 0.35)))
            bias_trajectories = self.calibrate_day_trajectories(
                day_trajectories,
                bias_c=(mu_c - raw_mean_c),
                scale=traj_scale,
            )
            bias_extremes_c = [
                max(traj) if event.polarity == Polarity.HIGHEST else min(traj)
                for traj in bias_trajectories
            ]
            nu = self.student_t_df
            scale_t = sigma_c * math.sqrt((nu - 2.0) / nu) if nu > 2.0 else sigma_c
            t_q90 = float(stats.t.ppf(0.90, nu))
            return PremarketLayer2State(
                raw_mean_c=raw_mean_c,
                raw_std_c=raw_std_c,
                forecast_ref_c=w_mean_c,
                forecast_ref_std_c=het_std_c,
                bias_c=bias_c,
                scale=sigma_mult,
                mu_c=mu_c,
                sigma_c=sigma_c,
                p10_c=mu_c - scale_t * t_q90,
                p50_c=mu_c,
                p90_c=mu_c + scale_t * t_q90,
                student_t_nu=nu,
                student_t_scale=scale_t,
                bias_probs=bias_probs,
                bias_trajectories=bias_trajectories,
                bias_extremes_c=bias_extremes_c,
                old3_bias_c=old3_bias_c,
                debiased_old3_c=debiased_old3_val,
                hr_bias_c=hr_bias_c,
                ai_bias_c=ai_bias_c,
                mos_bias_c=mos_bias_c,
                model_biases_c=model_biases_c,
                post_blend_shift_c=(
                    premarket_m15_delta_c
                    + anchor_shift_c
                    + dtr_kalman_shift_c
                    + (wn3_delta_c if self.enable_wn3_gee_overlay else 0.0)
                    + post_wn3_ar1_shift_c
                    + wn3_dtr_spread_shift_c
                ),
            )

        bias_c, scale = self._compute_station_bias(
            recent_bias_obs=eff_recent_bias,
            event_local_date=event.local_date,
            decision_time=decision_time,
            raw_extremes_c=raw_extremes_c,
            strict_temporal=strict_temporal,
            global_bias_obs=eff_global_bias,
        )
        anchor_shift_c = self._compute_external_mos_anchor_shift(
            ensemble=ensemble,
            polarity=event.polarity,
            emos_mean_c=raw_mean_c + bias_c,
            emos_std_c=max(0.35, raw_std_c * scale),
        )
        bias_trajectories = self.calibrate_day_trajectories(
            day_trajectories,
            bias_c=bias_c + anchor_shift_c,
            scale=scale,
        )
        bias_extremes_c = [
            max(traj) if event.polarity == Polarity.HIGHEST else min(traj)
            for traj in bias_trajectories
        ]
        bias_probs = map_extremes_c_to_probabilities(
            bias_extremes_c,
            event.buckets,
            no_impossible,
            remark_tenths_enabled=event.remark_tenths_enabled,
            smoothing_alpha=self.smoothing_alpha,
        )
        cal_arr = np.asarray(bias_extremes_c, dtype=np.float64)
        p10_c, p50_c, p90_c = (float(v) for v in np.percentile(cal_arr, (10, 50, 90)))
        return PremarketLayer2State(
            raw_mean_c=raw_mean_c,
            raw_std_c=raw_std_c,
            forecast_ref_c=raw_mean_c,
            forecast_ref_std_c=raw_std_c,
            bias_c=bias_c,
            scale=scale,
            mu_c=raw_mean_c + bias_c + anchor_shift_c,
            sigma_c=max(0.35, raw_std_c * scale),
            p10_c=p10_c,
            p50_c=p50_c,
            p90_c=p90_c,
            student_t_nu=None,
            student_t_scale=None,
            bias_probs=bias_probs,
            bias_trajectories=bias_trajectories,
            bias_extremes_c=bias_extremes_c,
        )

    def _apply_premarket_d1_boundary(
        self,
        *,
        station: Station,
        event: WeatherEvent,
        ensemble: EnsembleSnapshot,
        layer2: PremarketLayer2State,
        intraday_metars: Sequence[MetarObservation],
        station_tz: ZoneInfo,
        decision_time: datetime,
        max_pre_hours: float = 6.0,
        max_obs_age_hours: float = 3.5,
    ) -> list[float]:
        """Condition Premarket Student-t CDF on a fresh strictly-causal D-1 evening Routine METAR.

        Uses exact independent-extreme boundary math:
        - ``HIGHEST``: ``P(max(T_day, T_00) <= x) = F_day(x) * F_00(x)``
        - ``LOWEST``:  ``P(min(T_day, T_00) <= x) = 1 - (1 - F_day(x)) * (1 - F_00(x))``
        where ``T_00 ~ Normal(T_obs(D-1) + diurnal_step, sigma_00)`` is the midnight boundary temperature.
        """
        day_start_utc = datetime(
            event.local_date.year,
            event.local_date.month,
            event.local_date.day,
            0,
            0,
            tzinfo=station_tz,
        ).astimezone(timezone.utc)
        icao_up = station.icao.strip().upper()
        prev_cands: list[tuple[datetime, float, MetarObservation]] = []
        for m in intraday_metars:
            if not m.is_routine or m.raw_report.strip().upper().startswith("SPECI"):
                continue
            if m.station_icao.strip().upper() != icao_up:
                continue
            obs_u = (
                m.observed_at_utc
                if m.observed_at_utc.tzinfo is not None
                else m.observed_at_utc.replace(tzinfo=timezone.utc)
            ).astimezone(timezone.utc)
            if obs_u >= decision_time:
                continue
            hrs_before_mid = (day_start_utc - obs_u).total_seconds() / 3600.0
            age_h = (decision_time - obs_u).total_seconds() / 3600.0
            if 0.0 < hrs_before_mid <= max_pre_hours and age_h <= max_obs_age_hours:
                prev_cands.append((obs_u, hrs_before_mid, m))

        if not prev_cands:
            return list(layer2.bias_probs)

        obs_u, hrs_before_mid, m_prev = max(prev_cands, key=lambda x: x[0])
        t_obs = self.obs_settlement_temp_c(m_prev, event.remark_tenths_enabled)

        ts_list = [
            (ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
            for ts in ensemble.hourly_timestamps_utc
        ]

        def _ens_mean_at(target_u: datetime) -> float | None:
            if not ts_list:
                return None
            best_i = min(range(len(ts_list)), key=lambda i: abs((ts_list[i] - target_u).total_seconds()))
            if abs((ts_list[best_i] - target_u).total_seconds()) > 5400.0:
                return None
            vals = [float(tr[best_i]) for tr in ensemble.member_temps_c if len(tr) > best_i]
            return (sum(vals) / len(vals)) if vals else None

        f_obs_raw = _ens_mean_at(obs_u)
        f_mid_raw = _ens_mean_at(day_start_utc)
        # Bug fix #1 (use_d1_boundary_v2): METAR spike-guard (|ΔT| >= 5°C vs ensemble, e.g. SAEZ 28°C glitch)
        if self.use_d1_boundary_v2 and f_obs_raw is not None and abs(t_obs - f_obs_raw) >= 5.0:
            return list(layer2.bias_probs)

        diurnal_step = (
            max(-3.0, min(3.0, f_mid_raw - f_obs_raw))
            if (f_mid_raw is not None and f_obs_raw is not None)
            else 0.0
        )
        mu_00 = t_obs + diurnal_step
        if self.use_d1_boundary_v2:
            # Bug fix #2: heavy-tailed Student-t(df=4.5) midnight boundary with wider floor >= 0.65°C
            sig_00 = max(0.65, 0.55 * math.sqrt(max(0.25, hrs_before_mid)))
            nu_00 = 4.5
            scale_00 = sig_00 * math.sqrt((nu_00 - 2.0) / nu_00)
        else:
            sig_00 = max(0.35, 0.45 * math.sqrt(max(0.25, hrs_before_mid)))
            nu_00 = None
            scale_00 = sig_00

        mu_day = layer2.mu_c
        nu = layer2.student_t_nu
        scale_t = max(1e-6, layer2.student_t_scale)
        bounds_c = [
            bucket_effective_bounds_c(b, remark_tenths_enabled=event.remark_tenths_enabled)
            for b in event.buckets
        ]

        # Bug fix #3: preserve SHASH CDF when use_shash_cdf=True instead of overwriting with Student-t
        use_shash_day = self.use_d1_boundary_v2 and self.use_shash_cdf
        if use_shash_day:
            pol_key = event.polarity.value.upper()
            sh_skew, sh_tail, sh_scale_mult = self.shash_params_by_polarity.get(
                pol_key, (0.0, 0.85, 1.0)
            )
            sh_eff_scale = max(0.20, float(layer2.sigma_c) * sh_scale_mult)
            sh_eff_tail = max(0.25, float(sh_tail))
            sh_eff_skew = float(sh_skew)
        else:
            sh_eff_scale = 1.0
            sh_eff_tail = 1.0
            sh_eff_skew = 0.0

        rho = self.d1_boundary_corr

        def _cdf(x: float) -> float:
            if not math.isfinite(x):
                return 0.0 if x < 0.0 else 1.0
            if use_shash_day:
                z_sh = math.sinh(sh_eff_tail * math.asinh((x - mu_day) / sh_eff_scale) - sh_eff_skew)
                f_day = float(stats.norm.cdf(z_sh))
            else:
                f_day = float(stats.t.cdf((x - mu_day) / scale_t, df=nu))
            if nu_00 is not None:
                f_00 = float(stats.t.cdf((x - mu_00) / scale_00, df=nu_00))
            else:
                f_00 = float(stats.norm.cdf((x - mu_00) / sig_00))
            if event.polarity == Polarity.HIGHEST:
                f_ind = f_day * f_00
                if rho <= 0.0:
                    return f_ind
                return (1.0 - rho) * f_ind + rho * min(f_day, f_00)
            f_ind = 1.0 - (1.0 - f_day) * (1.0 - f_00)
            if rho <= 0.0:
                return f_ind
            return (1.0 - rho) * f_ind + rho * max(f_day, f_00)

        prob_floor = 1e-6 if rho > 0.0 else 1e-4
        probs = [max(prob_floor, _cdf(hi) - _cdf(lo)) for lo, hi, _ in bounds_c]
        total = sum(probs)
        if total <= 0.0:
            return list(layer2.bias_probs)
        return [p / total for p in probs]

    def compute_probabilities(
        self,
        station: Station,
        event: WeatherEvent,
        ensemble: EnsembleSnapshot,
        recent_bias_obs: Sequence[DailyBiasObservation] = (),
        intraday_metars: Sequence[MetarObservation] = (),
        clock: Clock | None = None,
        model_version: str = DEFAULT_MODEL_VERSION,
        strict_temporal: bool = False,
        global_bias_obs: Sequence[DailyBiasObservation] = (),
    ) -> EventProbabilitySnapshot:
        """Compute normalized 3-layer Bucket Fair Probabilities strictly prior to decision_time."""
        active_clock: Clock = clock or SystemClock()
        decision_time = active_clock.now()
        if decision_time.tzinfo is None:
            decision_time = decision_time.replace(tzinfo=timezone.utc)
        else:
            decision_time = decision_time.astimezone(timezone.utc)

        station_tz = ZoneInfo(station.timezone)
        day_indices = [
            idx
            for idx, ts in enumerate(ensemble.hourly_timestamps_utc)
            if (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(station_tz).date()
            == event.local_date
        ]
        if not day_indices:
            raise ValueError(
                f"EnsembleSnapshot {ensemble.event_id} has no hourly timestamps in local_date "
                f"{event.local_date.isoformat()} for timezone {station.timezone}."
            )

        day_timestamps = [
            (
                ensemble.hourly_timestamps_utc[idx]
                if ensemble.hourly_timestamps_utc[idx].tzinfo
                else ensemble.hourly_timestamps_utc[idx].replace(tzinfo=timezone.utc)
            ).astimezone(timezone.utc)
            for idx in day_indices
        ]
        day_trajectories = [
            [float(traj[idx]) for idx in day_indices]
            for traj in ensemble.member_temps_c
            if len(traj) > max(day_indices)
        ]
        if not day_trajectories:
            raise ValueError(f"EnsembleSnapshot {ensemble.event_id} contains zero valid member trajectories.")

        # Layer 1: Raw physical ensemble daily extremes
        raw_extremes_c = [
            max(traj) if event.polarity == Polarity.HIGHEST else min(traj)
            for traj in day_trajectories
        ]
        no_impossible = [False] * len(event.buckets)
        raw_probs = map_extremes_c_to_probabilities(
            raw_extremes_c,
            event.buckets,
            no_impossible,
            remark_tenths_enabled=event.remark_tenths_enabled,
            smoothing_alpha=self.smoothing_alpha,
        )

        # Layer 2: Hierarchical rolling Station Bias mean offset, dispersion scaling & external $0 MOS anchor
        layer2 = self.evaluate_premarket_layer2(
            station=station,
            event=event,
            ensemble=ensemble,
            day_indices=day_indices,
            day_trajectories=day_trajectories,
            raw_extremes_c=raw_extremes_c,
            decision_time=decision_time,
            recent_bias_obs=recent_bias_obs,
            global_bias_obs=global_bias_obs,
            strict_temporal=strict_temporal,
        )
        bias_probs = layer2.bias_probs
        bias_trajectories = layer2.bias_trajectories
        bias_extremes_c = layer2.bias_extremes_c

        # Layer 3: Intraday Routine METAR conditioning (preserve exact Student-t CDF on Premarket)
        if self.distribution_mode == "student_t_cdf":
            valid_intraday = self._filter_valid_intraday_metars(
                intraday_metars=intraday_metars,
                station_icao=station.icao,
                local_date=event.local_date,
                station_tz=station_tz,
                decision_time=decision_time,
                strict_temporal=strict_temporal,
            )
            if not valid_intraday:
                if self.use_premarket_d1_boundary and intraday_metars:
                    intraday_probs = self._apply_premarket_d1_boundary(
                        station=station,
                        event=event,
                        ensemble=ensemble,
                        layer2=layer2,
                        intraday_metars=intraday_metars,
                        station_tz=station_tz,
                        decision_time=decision_time,
                    )
                else:
                    intraday_probs = list(bias_probs)
                impossible_mask = no_impossible
            else:
                intraday_probs, impossible_mask = self._apply_intraday_layer(
                    station=station,
                    event=event,
                    day_timestamps=day_timestamps,
                    bias_trajectories=bias_trajectories,
                    bias_extremes_c=bias_extremes_c,
                    intraday_metars=valid_intraday,
                    station_tz=station_tz,
                    decision_time=decision_time,
                    strict_temporal=strict_temporal,
                    ensemble=ensemble,
                    layer2=layer2,
                )
        else:
            intraday_probs, impossible_mask = self._apply_intraday_layer(
                station=station,
                event=event,
                day_timestamps=day_timestamps,
                bias_trajectories=bias_trajectories,
                bias_extremes_c=bias_extremes_c,
                intraday_metars=intraday_metars,
                station_tz=station_tz,
                decision_time=decision_time,
                strict_temporal=strict_temporal,
                ensemble=ensemble,
                layer2=layer2,
            )

        eff_temp_scale = self.bucket_temperature_scale
        if self.bucket_temperature_scale_by_season:
            m_num = event.local_date.month
            season_key = (
                "DJF"
                if m_num in (12, 1, 2)
                else ("MAM" if m_num in (3, 4, 5) else ("JJA" if m_num in (6, 7, 8) else "SON"))
            )
            eff_temp_scale = self.bucket_temperature_scale_by_season.get(season_key, eff_temp_scale)
        if abs(eff_temp_scale - 1.0) > 1e-6:
            intraday_probs = apply_bucket_temperature_scale(
                intraday_probs,
                impossible_mask,
                eff_temp_scale,
            )

        bucket_records = [
            BucketFairProbability(
                event_id=event.event_id,
                bucket_id=bucket.bucket_id,
                label=bucket.label,
                fair_probability=intraday_probs[i],
                raw_ensemble_probability=raw_probs[i],
                bias_adjusted_probability=bias_probs[i],
                intraday_adjusted_probability=intraday_probs[i],
                is_impossible=impossible_mask[i],
                model_version=model_version,
            )
            for i, bucket in enumerate(event.buckets)
        ]

        return EventProbabilitySnapshot(
            event_id=event.event_id,
            station_icao=station.icao,
            model_version=model_version,
            computed_at_utc=decision_time,
            buckets=bucket_records,
            probability_sum=sum(b.fair_probability for b in bucket_records),
        )


async def _ensure_model_version_exists(db: Database, model_version: str, now_utc: datetime) -> None:
    """Ensure model_version row exists so tagged predictions satisfy FK constraint."""
    await db.conn.execute(
        """
        INSERT OR IGNORE INTO model_versions (
            model_version, model_type, description, feature_schema_hash,
            config_json, is_active, created_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            model_version,
            "ensemble_3layer",
            f"Registered model version {model_version}",
            "baseline-v1",
            json.dumps({}),
            0,
            now_utc.isoformat(),
        ),
    )


async def save_event_probability_snapshot(
    db: Database,
    snapshot: EventProbabilitySnapshot,
) -> None:
    """Persist all Bucket Fair Probability estimates in SQLite tagged with model_version."""
    await _ensure_model_version_exists(db, snapshot.model_version, snapshot.computed_at_utc)
    computed_iso = snapshot.computed_at_utc.isoformat()
    for bucket in snapshot.buckets:
        prediction_id = f"{snapshot.event_id}:{snapshot.model_version}:{computed_iso}:{bucket.bucket_id}"
        await db.conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, event_id, station_icao, bucket_id, fair_probability,
                raw_ensemble_probability, bias_adjusted_probability,
                intraday_adjusted_probability, is_impossible, model_version, computed_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(prediction_id) DO UPDATE SET
                fair_probability = excluded.fair_probability,
                raw_ensemble_probability = excluded.raw_ensemble_probability,
                bias_adjusted_probability = excluded.bias_adjusted_probability,
                intraday_adjusted_probability = excluded.intraday_adjusted_probability,
                is_impossible = excluded.is_impossible
            """,
            (
                prediction_id,
                snapshot.event_id,
                snapshot.station_icao,
                bucket.bucket_id,
                bucket.fair_probability,
                bucket.raw_ensemble_probability,
                bucket.bias_adjusted_probability,
                bucket.intraday_adjusted_probability,
                int(bucket.is_impossible),
                snapshot.model_version,
                computed_iso,
            ),
        )
    await db.conn.commit()


async def _load_bucket_metadata(db: Database) -> dict[tuple[str, str], tuple[str, int]]:
    """Map (event_id, bucket_id) -> (label, outcome_index) from weather_events table."""
    mapping: dict[tuple[str, str], tuple[str, int]] = {}
    for event in await db.list_weather_events(active_only=False):
        for bucket in event.buckets:
            mapping[(event.event_id, bucket.bucket_id)] = (bucket.label, bucket.outcome_index)
    return mapping


async def _load_bucket_metadata_for_event(
    db: Database,
    event_id: str,
) -> dict[tuple[str, str], tuple[str, int]]:
    """Map (event_id, bucket_id) -> (label, outcome_index) for a single Weather Event."""
    get_ev = getattr(db, "get_weather_event", None)
    if callable(get_ev):
        event = await get_ev(event_id, active_only=False)
        if event is None:
            return {}
        return {
            (event.event_id, bucket.bucket_id): (bucket.label, bucket.outcome_index)
            for bucket in event.buckets
        }
    return await _load_bucket_metadata(db)


def _rows_to_snapshot(
    rows: Sequence[Any],
    bucket_meta: dict[tuple[str, str], tuple[str, int]],
) -> EventProbabilitySnapshot:
    first = rows[0]
    event_id = str(first["event_id"])
    station_icao = str(first["station_icao"])
    model_version = str(first["model_version"])
    computed_at = datetime.fromisoformat(str(first["computed_at_utc"]))

    ordered_rows = sorted(
        rows,
        key=lambda r: bucket_meta.get((event_id, str(r["bucket_id"])), ("", 0))[1],
    )
    buckets = [
        BucketFairProbability(
            event_id=event_id,
            bucket_id=str(row["bucket_id"]),
            label=bucket_meta.get((event_id, str(row["bucket_id"])), (str(row["bucket_id"]), 0))[0],
            fair_probability=float(row["fair_probability"]),
            raw_ensemble_probability=(
                float(row["raw_ensemble_probability"])
                if row["raw_ensemble_probability"] is not None
                else None
            ),
            bias_adjusted_probability=(
                float(row["bias_adjusted_probability"])
                if row["bias_adjusted_probability"] is not None
                else None
            ),
            intraday_adjusted_probability=(
                float(row["intraday_adjusted_probability"])
                if row["intraday_adjusted_probability"] is not None
                else None
            ),
            is_impossible=bool(row["is_impossible"]),
            model_version=model_version,
        )
        for row in ordered_rows
    ]
    return EventProbabilitySnapshot(
        event_id=event_id,
        station_icao=station_icao,
        model_version=model_version,
        computed_at_utc=computed_at,
        buckets=buckets,
        probability_sum=sum(b.fair_probability for b in buckets),
    )


async def get_latest_event_probability_snapshot(
    db: Database,
    event_id: str,
    model_version: str | None = None,
) -> EventProbabilitySnapshot | None:
    """Fetch the latest persisted EventProbabilitySnapshot for an event."""
    if model_version is None:
        active = await db.get_active_model_version()
        target_version = active.model_version
    else:
        target_version = model_version

    async with db.conn.execute(
        """
        SELECT MAX(computed_at_utc) AS latest_ts
        FROM predictions
        WHERE event_id = ? AND model_version = ?
        """,
        (event_id, target_version),
    ) as cursor:
        latest_row = await cursor.fetchone()
    if latest_row is None or latest_row["latest_ts"] is None:
        return None

    latest_ts = str(latest_row["latest_ts"])
    async with db.conn.execute(
        """
        SELECT * FROM predictions
        WHERE event_id = ? AND model_version = ? AND computed_at_utc = ?
        """,
        (event_id, target_version, latest_ts),
    ) as cursor:
        rows = await cursor.fetchall()
    if not rows:
        return None

    bucket_meta = await _load_bucket_metadata_for_event(db, event_id)
    return _rows_to_snapshot(rows, bucket_meta)


async def list_latest_event_probability_snapshots(
    db: Database,
    model_version: str | None = None,
    *,
    event_ids: Sequence[str] | set[str] | None = None,
    bucket_meta: dict[tuple[str, str], tuple[str, int]] | None = None,
) -> list[EventProbabilitySnapshot]:
    """Fetch the latest persisted EventProbabilitySnapshot for every (or selected) predicted event."""
    if model_version is None:
        active = await db.get_active_model_version()
        target_version = active.model_version
    else:
        target_version = model_version

    if event_ids is not None:
        id_list = sorted({str(eid) for eid in event_ids if eid})
        if not id_list:
            return []
        rows: list[Any] = []
        chunk_size = 400
        for idx in range(0, len(id_list), chunk_size):
            chunk = id_list[idx : idx + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            sql = f"""
                SELECT p.*
                FROM predictions p
                INNER JOIN (
                    SELECT event_id, MAX(computed_at_utc) AS latest_ts
                    FROM predictions
                    WHERE model_version = ? AND event_id IN ({placeholders})
                    GROUP BY event_id
                ) latest
                ON p.event_id = latest.event_id AND p.computed_at_utc = latest.latest_ts
                WHERE p.model_version = ?
                ORDER BY p.event_id
            """
            params = (target_version, *chunk, target_version)
            async with db.conn.execute(sql, params) as cursor:
                rows.extend(await cursor.fetchall())
    else:
        async with db.conn.execute(
            """
            SELECT p.*
            FROM predictions p
            INNER JOIN (
                SELECT event_id, MAX(computed_at_utc) AS latest_ts
                FROM predictions
                WHERE model_version = ?
                GROUP BY event_id
            ) latest
            ON p.event_id = latest.event_id AND p.computed_at_utc = latest.latest_ts
            WHERE p.model_version = ?
            ORDER BY p.event_id
            """,
            (target_version, target_version),
        ) as cursor:
            rows = list(await cursor.fetchall())
    if not rows:
        return []

    grouped: dict[str, list[Any]] = {}
    for row in rows:
        grouped.setdefault(str(row["event_id"]), []).append(row)

    resolved_meta = bucket_meta if bucket_meta is not None else await _load_bucket_metadata(db)
    return [_rows_to_snapshot(group, resolved_meta) for group in grouped.values()]


async def list_station_routine_metars(
    db: Database,
    station_icao: str,
) -> list[MetarObservation]:
    """Load persisted Routine METAR observations for a Station ordered chronologically."""
    async with db.conn.execute(
        """
        SELECT * FROM metar_observations
        WHERE station_icao = ? AND is_routine = 1
        ORDER BY observed_at_utc ASC
        """,
        (station_icao.strip().upper(),),
    ) as cursor:
        rows = await cursor.fetchall()
    return [db._row_to_metar(row) for row in rows]


def build_daily_bias_observations_from_history(
    *,
    station: Station,
    polarity: Polarity,
    remark_tenths_enabled: bool,
    ensembles: Sequence[EnsembleSnapshot],
    metars: Sequence[MetarObservation],
    before_local_date: date,
    window_days: int = 45,
    decision_time_utc: datetime | None = None,
    use_regional_nwp_weights: bool = False,
    regional_nwp_weights: Mapping[str, Sequence[float]] | None = None,
    use_shadow_phys_ai: bool = False,
    regional_family_weights: Mapping[str, Sequence[float]] | None = None,
    shadow_model_weights: Mapping[str, float] | None = None,
    use_family_variance: bool = False,
    regional_het_var: Mapping[str, Sequence[float]] | None = None,
    regional_family_het_var: Mapping[str, Sequence[float]] | None = None,
    select_freshest_premarket: bool = False,
    enable_phase0_drop1_cleanup: bool = False,
    enable_ncep_aigefs025_slot: bool = False,
    include_taf_shadow_slot: bool = False,
    include_wn3_gee_slot: bool = False,
) -> list[DailyBiasObservation]:
    """Build leak-free historical DailyBiasObservation pairs strictly prior to *before_local_date*.

    When *decision_time_utc* is provided, also excludes the in-progress current local day
    so partial-day Routine METAR observations (e.g. morning readings before the afternoon peak)
    never corrupt Station Bias for tomorrow's Weather Event.
    """
    tz = ZoneInfo(station.timezone)
    target_icao = station.icao.strip().upper()
    decision_utc: datetime | None = None
    current_local_date: date | None = None
    if decision_time_utc is not None:
        decision_utc = (
            decision_time_utc
            if decision_time_utc.tzinfo
            else decision_time_utc.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)
        current_local_date = decision_utc.astimezone(tz).date()

    metars_by_day: dict[date, list[MetarObservation]] = {}
    for obs in metars:
        if not obs.is_routine or obs.raw_report.strip().upper().startswith("SPECI"):
            continue
        if obs.station_icao.strip().upper() != target_icao:
            continue
        obs_utc = (
            obs.observed_at_utc
            if obs.observed_at_utc.tzinfo
            else obs.observed_at_utc.replace(tzinfo=timezone.utc)
        ).astimezone(timezone.utc)
        if decision_utc is not None and obs_utc >= decision_utc:
            continue
        obs_day = obs_utc.astimezone(tz).date()
        if current_local_date is not None and obs_day >= current_local_date:
            continue
        age = (before_local_date - obs_day).days
        if age <= 0 or age > window_days:
            continue
        metars_by_day.setdefault(obs_day, []).append(obs)

    if not metars_by_day:
        return []

    # Pick either the freshest strict pre-day snapshot (<= local 02:00) or legacy earliest snapshot
    station_candidates = [
        (snap.ingested_at_utc, snap.hourly_timestamps_utc, snap)
        for snap in ensembles
        if snap.station_icao.strip().upper() == target_icao
        and snap.hourly_timestamps_utc
        and snap.member_temps_c
    ]
    ens_by_day: dict[date, EnsembleSnapshot] = select_bias_candidates_by_local_date(
        station_candidates,
        station_tz=tz,
        select_freshest_premarket=select_freshest_premarket,
        target_dates=set(metars_by_day),
        decision_time_utc=decision_utc,
    )

    out: list[DailyBiasObservation] = []
    for d in sorted(ens_by_day):
        snap = ens_by_day[d]
        day_metars = metars_by_day[d]
        if len(day_metars) < 6:
            # Require sufficient hourly Routine METAR coverage before trusting the daily extreme
            continue
        day_indices = [
            idx
            for idx, ts in enumerate(snap.hourly_timestamps_utc)
            if (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(tz).date() == d
        ]
        if not day_indices:
            continue
        extremes = [
            (
                max(float(traj[i]) for i in day_indices)
                if polarity == Polarity.HIGHEST
                else min(float(traj[i]) for i in day_indices)
            )
            for traj in snap.member_temps_c
            if len(traj) > max(day_indices)
        ]
        if not extremes:
            continue
        raw_mean = sum(extremes) / len(extremes)
        raw_std = math.sqrt(sum((x - raw_mean) ** 2 for x in extremes) / len(extremes))
        f_mean = raw_mean
        raw_basis_c = raw_mean
        obs_old3_c: float | None = None
        obs_hr_c: float | None = None
        obs_ai_c: float | None = None
        obs_shadow_ext: dict[str, float] | None = None
        obs_im_var: float | None = None
        obs_rp_key = region_polarity_key(station, polarity)
        obs_drop_gfs = (
            phase0_drop1_models_for(station, polarity)[1] if enable_phase0_drop1_cleanup else False
        )
        day_trajs_hist = [
            [float(traj[i]) for i in day_indices]
            for traj in snap.member_temps_c
            if len(traj) > max(day_indices)
        ]
        obs_dtr_c = extract_forecast_dtr_c(day_trajs_hist)
        obs_wn3_dtr_c: float | None = None
        obs_wn3_spread_c: float | None = None
        if use_shadow_phys_ai:
            w_seq = (regional_nwp_weights or {}).get(obs_rp_key) or DEFAULT_REGIONAL_NWP_WEIGHTS.get(
                obs_rp_key, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            )
            weights_3 = (
                (float(w_seq[0]), float(w_seq[1]), float(w_seq[2]))
                if use_regional_nwp_weights
                else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            )
            f_seq = (regional_family_weights or {}).get(obs_rp_key) or DEFAULT_REGIONAL_FAMILY_WEIGHTS.get(
                obs_rp_key, (0.5, 0.25, 0.25)
            )
            fam_3 = (float(f_seq[0]), float(f_seq[1]), float(f_seq[2]))
            m_weights = shadow_model_weights if shadow_model_weights is not None else DEFAULT_SHADOW_MODEL_WEIGHTS
            f_mean, _, _, _ = compute_phys_ai_mean_and_var(
                ensemble=snap,
                local_date=d,
                station_timezone=station.timezone,
                day_indices=day_indices,
                polarity=polarity,
                raw_extremes_c=extremes,
                nwp_weights=weights_3,
                family_weights=fam_3,
                model_weights=m_weights,
                exclude_models=ASIA_ONLY_NEW3_MODELS,
                drop_gfs_mu_only=obs_drop_gfs,
                enable_ncep_aigefs025_slot=enable_ncep_aigefs025_slot,
            )
            obs_old3_c, obs_hr_c, obs_ai_c, obs_im_var, _ = extract_phys_ai_family_means(
                ensemble=snap,
                local_date=d,
                station_timezone=station.timezone,
                day_indices=day_indices,
                polarity=polarity,
                raw_extremes_c=extremes,
                nwp_weights=weights_3,
                model_weights=m_weights,
                exclude_models=ASIA_ONLY_NEW3_MODELS,
                drop_gfs_mu_only=obs_drop_gfs,
                enable_ncep_aigefs025_slot=enable_ncep_aigefs025_slot,
            )
            sh_map = extract_shadow_model_extremes_c(
                ensemble=snap,
                local_date=d,
                station_timezone=station.timezone,
                polarity=polarity,
                use_v4_6_aligned_calibration=enable_ncep_aigefs025_slot,
                use_clean_direct_nwp_slots=True,
                enable_ncep_aigefs025_slot=enable_ncep_aigefs025_slot,
            )
            if include_taf_shadow_slot:
                taf_slot_h = extract_taf_shadow_slot_c(snap, d, polarity)
                if taf_slot_h is not None:
                    sh_map[taf_slot_h[0]] = taf_slot_h[1]
            if include_wn3_gee_slot:
                local_02_utc = (
                    datetime(d.year, d.month, d.day, 0, 0, tzinfo=tz).astimezone(timezone.utc)
                    + timedelta(hours=2)
                )
                wn3_cutoff_utc = (
                    min(local_02_utc, decision_utc) if decision_utc is not None else local_02_utc
                )
                wn3_slot_v = extract_wn3_gee_extreme_c(
                    snap,
                    d,
                    station.timezone,
                    polarity,
                    decision_time_utc=wn3_cutoff_utc,
                )
                if wn3_slot_v is not None:
                    sh_map[GEE_WN3_SLOT_NAME] = wn3_slot_v
                obs_wn3_dtr_c, obs_wn3_spread_c = extract_wn3_gee_dtr_and_spread_c(
                    snap,
                    d,
                    station.timezone,
                    polarity,
                    decision_time_utc=wn3_cutoff_utc,
                )
            obs_shadow_ext = {k: round(float(v), 4) for k, v in sh_map.items()} if sh_map else None
            raw_basis_c = obs_old3_c
        elif use_regional_nwp_weights:
            w_seq = (regional_nwp_weights or {}).get(obs_rp_key) or DEFAULT_REGIONAL_NWP_WEIGHTS.get(
                obs_rp_key, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            )
            weights_3 = (float(w_seq[0]), float(w_seq[1]), float(w_seq[2]))
            w_mean, obs_im_var, _ = compute_weighted_nwp_mean_and_var(
                ensemble=snap,
                day_indices=day_indices,
                polarity=polarity,
                raw_extremes_c=extremes,
                weights=weights_3,
                drop_gfs_mu_only=obs_drop_gfs,
            )
            f_mean = w_mean
        obs_temps = [
            EnsembleProbabilityEngine.obs_settlement_temp_c(m, remark_tenths_enabled)
            for m in day_metars
        ]
        obs_ext = max(obs_temps) if polarity == Polarity.HIGHEST else min(obs_temps)
        last_obs_utc = max(
            (
                m.observed_at_utc
                if m.observed_at_utc.tzinfo
                else m.observed_at_utc.replace(tzinfo=timezone.utc)
            ).astimezone(timezone.utc)
            for m in day_metars
        )
        obs_std_c: float | None = raw_std if raw_std > 1e-6 else None
        raw_obs_std_c: float | None = obs_std_c
        if obs_im_var is not None:
            het_seq = (regional_het_var or {}).get(
                obs_rp_key, DEFAULT_REGIONAL_DEBIASED_HET_VAR.get(obs_rp_key, (1.0, 0.2))
            )
            c0, c1 = float(het_seq[0]), float(het_seq[1])
            raw_obs_std_c = round(max(0.35, math.sqrt(max(0.05, c0 + c1 * obs_im_var))), 4)
            fam_var_hist: float | None = None
            if (
                use_shadow_phys_ai
                and use_family_variance
                and obs_old3_c is not None
                and (obs_hr_c is not None or obs_ai_c is not None)
            ):
                fam_var_hist = compute_debiased_family_var(
                    mu_old3=obs_old3_c,
                    mu_hr=obs_hr_c,
                    mu_ai=obs_ai_c,
                    recent_bias_obs=out,
                    global_bias_obs=(),
                    event_local_date=d,
                    decision_time=last_obs_utc,
                    window_days=window_days,
                    strict_temporal=False,
                )
            if fam_var_hist is not None:
                f_het_seq = (regional_family_het_var or {}).get(
                    obs_rp_key, DEFAULT_REGIONAL_FAMILY_HET_VAR.get(obs_rp_key, (0.85, 0.20, 1.25))
                )
                c0_f, c1_f, c2_f = float(f_het_seq[0]), float(f_het_seq[1]), float(f_het_seq[2])
                obs_std_c = round(max(0.35, math.sqrt(max(0.05, c0_f + c1_f * obs_im_var + c2_f * fam_var_hist))), 4)
            else:
                obs_std_c = raw_obs_std_c
        out.append(
            DailyBiasObservation(
                local_date=d,
                forecast_extreme_c=f_mean,
                observed_extreme_c=obs_ext,
                forecast_std_c=obs_std_c,
                observed_at_utc=last_obs_utc,
                is_routine=True,
                raw_forecast_extreme_c=raw_basis_c,
                raw_forecast_std_c=raw_obs_std_c,
                old3_extreme_c=obs_old3_c,
                highres_extreme_c=obs_hr_c,
                ai_extreme_c=obs_ai_c,
                shadow_extremes_c=obs_shadow_ext,
                station_icao=target_icao,
                forecast_dtr_c=round(float(obs_dtr_c), 4) if obs_dtr_c is not None else None,
                wn3_dtr_c=round(float(obs_wn3_dtr_c), 4) if obs_wn3_dtr_c is not None else None,
                wn3_spread_c=round(float(obs_wn3_spread_c), 4) if obs_wn3_spread_c is not None else None,
            )
        )
    return out


