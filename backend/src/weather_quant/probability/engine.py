"""Deep 3-layer Ensemble Probability Engine: Physical Ensemble + Station Bias + Intraday METAR."""

from __future__ import annotations

import json
import math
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
    CLEAN_DNWP_MOS_MODELS,
    PATCH_C_EXTRA_HR_MODELS,
    DEFAULT_REGIONAL_DEBIASED_HET_VAR,
    DEFAULT_REGIONAL_FAMILY_HET_VAR,
    DEFAULT_REGIONAL_FAMILY_WEIGHTS,
    DEFAULT_REGIONAL_NWP_WEIGHTS,
    DEFAULT_SHADOW_MODEL_WEIGHTS,
    MOS_SHADOW_MODELS,
    apply_bucket_temperature_scale,
    compute_debiased_family_details,
    compute_debiased_family_var,
    compute_debiased_per_model_details,
    compute_ewma_station_bias,
    compute_ewma_t_mle_scale,
    compute_external_mos_posterior,
    compute_horizon_adjusted_family_weights,
    compute_horizon_sigma_multiplier,
    compute_nbp_relative_spread_scale,
    compute_phys_ai_mean_and_var,
    compute_tsemos_ar1_shift_c,
    compute_weighted_nwp_mean_and_var,
    extract_ai_ensemble_daily_std_c,
    extract_minutely_15_peak_delta_c,
    extract_phys_ai_family_means,
    extract_shadow_model_extremes_c,
    has_weighted_nwp_means,
    map_shash_cdf_to_probabilities,
    map_student_t_cdf_to_probabilities,
    region_of_station,
    region_polarity_key,
)

if TYPE_CHECKING:
    from weather_quant.storage.database import Database

DEFAULT_MODEL_VERSION = "ensemble-3layer-v1"
DEFAULT_SPREAD_INFLATION = 1.50
DEFAULT_BIAS_SHRINKAGE_DAYS = 6.0
DEFAULT_SCALE_SHRINKAGE_DAYS = 6.0
Z_P90 = 1.2815515655446004
MIN_FULL_LOCAL_DAY_HOURS = 23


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
        shadow_std_scale_weight: float = 0.0,
        shadow_std_scale_ref_c: float = 0.95,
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
        self.shadow_std_scale_weight = max(0.0, min(1.0, float(shadow_std_scale_weight)))
        self.shadow_std_scale_ref_c = max(0.20, min(3.0, float(shadow_std_scale_ref_c)))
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
            shadow_std_scale_weight=float(cfg.get("shadow_std_scale_weight", 0.0)),
            shadow_std_scale_ref_c=float(cfg.get("shadow_std_scale_ref_c", 0.95)),
        )

    def _model_weights_for_pool(self, rp_key: str) -> Mapping[str, float]:
        if self.regional_shadow_model_weights is not None and rp_key in self.regional_shadow_model_weights:
            weights: Mapping[str, float] = self.regional_shadow_model_weights[rp_key]
        else:
            weights = self.shadow_model_weights
        if self.enable_asia_new3_models:
            extra_keys: frozenset[str] = (
                ASIA_ONLY_NEW3_MODELS
                if rp_key.startswith("ASIA_OTHER_")
                else (PATCH_C_EXTRA_HR_MODELS if rp_key.startswith("EU_") else frozenset())
            )
            if extra_keys:
                merged = dict(weights)
                for model_name in extra_keys:
                    if model_name not in merged and model_name in DEFAULT_SHADOW_MODEL_WEIGHTS:
                        merged[model_name] = DEFAULT_SHADOW_MODEL_WEIGHTS[model_name]
                return merged
        return weights

    def _merge_warmstart_bias(
        self,
        *,
        station_icao: str,
        polarity: Polarity,
        recent_bias_obs: Sequence[DailyBiasObservation],
        global_bias_obs: Sequence[DailyBiasObservation],
    ) -> tuple[list[DailyBiasObservation], list[DailyBiasObservation]]:
        """Merge strictly pre-OOS warm-start DailyBiasObservations with live history (live takes precedence)."""
        if not self.warmstart_bias_path:
            return list(recent_bias_obs), list(global_bias_obs)
        p = Path(self.warmstart_bias_path)
        if not p.exists():
            return list(recent_bias_obs), list(global_bias_obs)
        try:
            mtime_ns = p.stat().st_mtime_ns
        except OSError:
            return list(recent_bias_obs), list(global_bias_obs)
        by_key, by_pol = _load_warmstart_bias_models(self.warmstart_bias_path, mtime_ns)
        if not by_key:
            return list(recent_bias_obs), list(global_bias_obs)

        key = f"{station_icao.strip().upper()}_{polarity.value}"
        live_station = list(recent_bias_obs)
        live_dates = {o.local_date for o in live_station}
        for obs in by_key.get(key, ()):
            if obs.local_date not in live_dates:
                live_station.append(obs)
                live_dates.add(obs.local_date)

        merged_global = list(global_bias_obs)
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
        return live_station, merged_global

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
            if not self.enable_asia_new3_models:
                exclude_shadow_models: frozenset[str] | None = ASIA_ONLY_NEW3_MODELS | PATCH_C_EXTRA_HR_MODELS
            elif station_region == "ASIA_OTHER":
                exclude_shadow_models = PATCH_C_EXTRA_HR_MODELS
            else:
                exclude_shadow_models = ASIA_ONLY_NEW3_MODELS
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
                    model_weights=self.shadow_model_weights,
                    extra_highres_models=extra_hr,
                    use_v4_6_aligned_calibration=self.use_v4_6_aligned_calibration,
                    use_direct_nwp_override=self.use_direct_nwp_override,
                    exclude_models=exclude_shadow_models,
                )
            elif self.use_regional_nwp_weights:
                w_mean_c, im_var_c, raw_mean_c = compute_weighted_nwp_mean_and_var(
                    ensemble=ensemble,
                    day_indices=day_indices,
                    polarity=event.polarity,
                    raw_extremes_c=raw_extremes_c,
                    weights=nwp_w,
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
                pool_model_w = self._model_weights_for_pool(rp_key)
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
                    )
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
            )
            ar1_shift_c = 0.0
            if self.use_tsemos_ar1:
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
            mu_c = base_mu_c + anchor_shift_c + ar1_shift_c + atmo_lgb_shift_c
            sigma_c = max(0.35, sigma_prior_c * sigma_scale * nbp_rel_scale)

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
                post_blend_shift_c=premarket_m15_delta_c + anchor_shift_c,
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
        if self.shadow_std_scale_weight > 0.0:
            st_reg = region_of_station(station)
            if not self.enable_asia_new3_models:
                excl_sc: frozenset[str] = ASIA_ONLY_NEW3_MODELS | PATCH_C_EXTRA_HR_MODELS
            elif st_reg == "ASIA_OTHER":
                excl_sc = PATCH_C_EXTRA_HR_MODELS
            else:
                excl_sc = ASIA_ONLY_NEW3_MODELS
            sh_ext_scale = extract_shadow_model_extremes_c(
                ensemble=ensemble,
                local_date=event.local_date,
                station_timezone=station.timezone,
                polarity=event.polarity,
                use_v4_6_aligned_calibration=self.use_v4_6_aligned_calibration,
                use_direct_nwp_override=self.use_direct_nwp_override,
                use_clean_direct_nwp_slots=self.use_clean_direct_nwp_slots,
                exclude_models=excl_sc,
            )
            if len(sh_ext_scale) >= 3:
                sh_vals = list(sh_ext_scale.values())
                sh_mean = sum(sh_vals) / len(sh_vals)
                sh_std = math.sqrt(sum((v - sh_mean) ** 2 for v in sh_vals) / (len(sh_vals) - 1))
                dyn_mult = max(
                    0.85,
                    min(1.35, 1.0 + self.shadow_std_scale_weight * (sh_std - self.shadow_std_scale_ref_c)),
                )
                eff_temp_scale *= dyn_mult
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

    bucket_meta = await _load_bucket_metadata(db)
    return _rows_to_snapshot(rows, bucket_meta)


async def list_latest_event_probability_snapshots(
    db: Database,
    model_version: str | None = None,
) -> list[EventProbabilitySnapshot]:
    """Fetch the latest persisted EventProbabilitySnapshot for every predicted event."""
    if model_version is None:
        active = await db.get_active_model_version()
        target_version = active.model_version
    else:
        target_version = model_version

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
        rows = await cursor.fetchall()
    if not rows:
        return []

    grouped: dict[str, list[Any]] = {}
    for row in rows:
        grouped.setdefault(str(row["event_id"]), []).append(row)

    bucket_meta = await _load_bucket_metadata(db)
    return [_rows_to_snapshot(group, bucket_meta) for group in grouped.values()]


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
    ens_by_day: dict[date, EnsembleSnapshot] = {}
    sorted_ens = sorted(
        (e for e in ensembles if e.station_icao.strip().upper() == target_icao),
        key=lambda e: (
            e.ingested_at_utc
            if e.ingested_at_utc.tzinfo
            else e.ingested_at_utc.replace(tzinfo=timezone.utc)
        ),
    )
    if select_freshest_premarket:
        day_cutoffs = {
            d: datetime(d.year, d.month, d.day, 0, 0, tzinfo=tz).astimezone(timezone.utc) + timedelta(hours=2)
            for d in metars_by_day
        }
        remaining = set(metars_by_day)
        for snap in reversed(sorted_ens):
            if not remaining:
                break
            if not snap.hourly_timestamps_utc or not snap.member_temps_c:
                continue
            s_ingested = (
                snap.ingested_at_utc
                if snap.ingested_at_utc.tzinfo
                else snap.ingested_at_utc.replace(tzinfo=timezone.utc)
            ).astimezone(timezone.utc)
            if decision_utc is not None and s_ingested >= decision_utc:
                continue
            day_counts: dict[date, int] = {}
            for ts in snap.hourly_timestamps_utc:
                d_ts = (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(tz).date()
                day_counts[d_ts] = day_counts.get(d_ts, 0) + 1
            covered_days = {
                d_ts for d_ts, cnt in day_counts.items() if cnt >= MIN_FULL_LOCAL_DAY_HOURS
            }
            for d in covered_days:
                if d in remaining and s_ingested <= day_cutoffs[d]:
                    ens_by_day[d] = snap
                    remaining.remove(d)
    else:
        for snap in sorted_ens:
            if not snap.hourly_timestamps_utc or not snap.member_temps_c:
                continue
            day_counts = {}
            for ts in snap.hourly_timestamps_utc:
                d_ts = (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).astimezone(tz).date()
                day_counts[d_ts] = day_counts.get(d_ts, 0) + 1
            covered_days = {
                d_ts for d_ts, cnt in day_counts.items() if cnt >= MIN_FULL_LOCAL_DAY_HOURS
            }
            for d in covered_days:
                if d in metars_by_day and d not in ens_by_day:
                    ens_by_day[d] = snap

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
            )
            sh_map = extract_shadow_model_extremes_c(
                ensemble=snap,
                local_date=d,
                station_timezone=station.timezone,
                polarity=polarity,
                use_clean_direct_nwp_slots=True,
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
            )
        )
    return out


