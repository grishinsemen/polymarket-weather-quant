"""Tests for Stage 5 Autonomous Intraday Nowcast (dT/dt, cloud/wind, HRRR 15m/LAMP, Kalman transition)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import TemporalIntegrityError, VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    Polarity,
    WeatherEvent,
)
from weather_quant.probability.calibration import build_synthetic_degree_buckets
from weather_quant.probability.engine import DailyBiasObservation, EnsembleProbabilityEngine
from weather_quant.probability.intraday_nowcast import (
    build_intraday_prior_curve,
    compute_kalman_nowcast_weight,
    extract_intraday_metar_features,
)
from weather_quant.probability.student_t_emos import compute_debiased_family_var


def _make_hourly_ensemble(
    *,
    station_icao: str,
    t0: datetime,
    base_curve: list[float],
    metadata: dict | None = None,
) -> EnsembleSnapshot:
    trajs = [
        [val + (m - 10) * 0.08 for val in base_curve]
        for m in range(21)
    ]
    return EnsembleSnapshot(
        event_id=f"evt-{station_icao}",
        station_icao=station_icao,
        fetched_at_utc=t0 - timedelta(hours=2),
        ingested_at_utc=t0 - timedelta(hours=2),
        hourly_timestamps_utc=[t0 + timedelta(hours=h) for h in range(len(base_curve))],
        member_temps_c=trajs,
        model_names=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        metadata=metadata or {},
    )


def _make_metar(
    *,
    station_icao: str,
    observed_at_utc: datetime,
    temp_c: float,
    cloud_cover_oktas: int | None = 2,
    wind_dir_deg: int | None = 220,
    wind_speed_kt: int | None = 8,
) -> MetarObservation:
    return MetarObservation(
        station_icao=station_icao,
        raw_report=f"METAR {station_icao} 261253Z AUTO",
        observed_at_utc=observed_at_utc,
        ingested_at_utc=observed_at_utc + timedelta(minutes=2),
        temp_c=temp_c,
        whole_temp_c=round(temp_c),
        remark_tenths_c=temp_c,
        has_remark_tenths=True,
        cloud_cover_oktas=cloud_cover_oktas,
        wind_dir_deg=wind_dir_deg,
        wind_speed_kt=wind_speed_kt,
        is_routine=True,
    )


def _make_event(station_icao: str, t0: datetime, center_c: int) -> WeatherEvent:
    station = get_station(station_icao)
    assert station is not None
    event_id = f"evt-{station_icao}-{t0.date().isoformat()}"
    buckets = build_synthetic_degree_buckets(center_c, event_id=event_id, half_width=5)
    return WeatherEvent(
        event_id=event_id,
        slug=event_id.lower(),
        title=f"{station_icao} Test",
        url="https://polymarket.com",
        station=station,
        local_date=t0.astimezone(ZoneInfo(station.timezone)).date(),
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="C",
        buckets=buckets,
        fees_enabled=True,
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=t0 - timedelta(hours=6),
    )


def test_intraday_nowcast_dt_dt_cloud_and_wind_shift_features() -> None:
    """Rapid heating boosts slope_residual; overcast dampens upside; wind shift widens uncertainty."""
    station = get_station("EGLC")
    assert station is not None
    t0 = datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc)
    curve = [8.0 + 6.0 * max(0.0, 1.0 - abs(h - 14) / 7.0) for h in range(24)]
    ens = _make_hourly_ensemble(station_icao="EGLC", t0=t0, base_curve=curve)
    timestamps = ens.hourly_timestamps_utc

    # Case 1: Rapid clear-sky warming (+2.0C/hr excess over prior) with steady wind
    fast_obs = [
        _make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=8), temp_c=8.5, cloud_cover_oktas=1, wind_dir_deg=210, wind_speed_kt=7),
        _make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=10), temp_c=11.0, cloud_cover_oktas=1, wind_dir_deg=215, wind_speed_kt=8),
        _make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=11), temp_c=13.5, cloud_cover_oktas=1, wind_dir_deg=215, wind_speed_kt=8),
    ]
    feats_fast = extract_intraday_metar_features(
        valid_obs=fast_obs,
        obs_temps_c=[o.temp_c for o in fast_obs],
        day_timestamps=timestamps,
        prior_mean_curve_c=curve,
        station_tz=ZoneInfo(station.timezone),
        polarity=Polarity.HIGHEST,
        ensemble=ens,
    )
    assert feats_fast.slope_1h_c_per_h == pytest.approx(2.5)
    assert feats_fast.slope_3h_c_per_h == pytest.approx((13.5 - 8.5) / 3.0)
    assert feats_fast.slope_residual_c_per_h > 0.5
    assert feats_fast.cloud_radiation_adj_c > 0.0
    assert feats_fast.sigma_inflation_factor == pytest.approx(1.0)

    # Case 2: Overcast + 90-deg sea-breeze wind shift inflates sigma and shortens trend decay
    shift_obs = [
        _make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=9), temp_c=10.0, cloud_cover_oktas=7, wind_dir_deg=220, wind_speed_kt=6),
        _make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=11), temp_c=11.2, cloud_cover_oktas=8, wind_dir_deg=80, wind_speed_kt=15),
    ]
    feats_shift = extract_intraday_metar_features(
        valid_obs=shift_obs,
        obs_temps_c=[o.temp_c for o in shift_obs],
        day_timestamps=timestamps,
        prior_mean_curve_c=curve,
        station_tz=ZoneInfo(station.timezone),
        polarity=Polarity.HIGHEST,
        ensemble=ens,
    )
    assert feats_shift.cloud_oktas_now == 8
    assert feats_shift.cloud_radiation_adj_c < 0.0
    assert feats_shift.wind_shift_deg == pytest.approx(140.0)
    assert feats_shift.sigma_inflation_factor > 1.2
    assert feats_shift.trend_decay_hours < feats_fast.trend_decay_hours


def test_intraday_prior_curve_uses_minutely_15_lamp_and_degrades_on_stale_shadow() -> None:
    """Fresh HRRR minutely_15 + LAMP shift peak curve; stale (>12h) shadow degrades cleanly to 0 weight."""
    station = get_station("KLGA")
    assert station is not None
    t0 = datetime(2026, 11, 26, 5, 0, tzinfo=timezone.utc)
    day_ts = [t0 + timedelta(hours=h) for h in range(24)]
    base_curve = [10.0 + 6.0 * max(0.0, 1.0 - abs(h - 14) / 7.0) for h in range(24)]
    trajs = [[v + (m - 5) * 0.1 for v in base_curve] for m in range(11)]

    fresh_meta = {
        "lamp_high_c": 18.0,
        "shadow_models": {
            "fetched_at_utc": (t0 + timedelta(hours=4)).isoformat(),
            "highres_timestamps_utc": [t.isoformat() for t in day_ts],
            "highres": {
                "gfs_hrrr": {
                    "hourly_c": [v + 0.5 for v in base_curve],
                    "minutely_15_daily_max_c": {"2026-11-26": 17.1},
                }
            },
        },
    }
    ens_fresh = _make_hourly_ensemble(station_icao="KLGA", t0=t0, base_curve=base_curve, metadata=fresh_meta)
    c_fresh = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso="2026-11-26",
        day_timestamps=day_ts,
        bias_trajectories=trajs,
        ensemble=ens_fresh,
        decision_time=t0 + timedelta(hours=8),
        bias_c=0.0,
        family_weights=(0.25, 0.45, 0.30),
    )
    assert "gfs_hrrr" in c_fresh.used_shadow_models
    assert c_fresh.used_minutely_15 is True
    assert c_fresh.used_lamp is True
    assert max(c_fresh.mean_curve_c) > max(base_curve) + 0.4

    # Stale shadow (>12h old) must drop shadow weight to 0 gracefully without raising
    stale_meta = dict(fresh_meta)
    stale_meta["shadow_models"] = {
        **fresh_meta["shadow_models"],
        "fetched_at_utc": (t0 - timedelta(hours=20)).isoformat(),
    }
    stale_meta["lamp_high_c"] = None
    ens_stale = _make_hourly_ensemble(station_icao="KLGA", t0=t0, base_curve=base_curve, metadata=stale_meta)
    c_stale = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso="2026-11-26",
        day_timestamps=day_ts,
        bias_trajectories=trajs,
        ensemble=ens_stale,
        decision_time=t0 + timedelta(hours=8),
        bias_c=0.0,
        family_weights=(0.25, 0.45, 0.30),
    )
    assert c_stale.used_shadow_models == ()
    assert c_stale.used_minutely_15 is False
    assert c_stale.used_lamp is False
    assert max(c_stale.mean_curve_c) == pytest.approx(max(base_curve), abs=1e-6)


def test_kalman_transition_smooth_morning_vs_peak_and_strict_temporal() -> None:
    """Morning METAR keeps Premarket Prior dominant; peak/post-peak shifts weight cleanly; future METAR raises."""
    t0 = datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc)
    curve = [8.0 + 7.0 * max(0.0, 1.0 - abs(h - 14) / 7.0) for h in range(24)]
    ens = _make_hourly_ensemble(station_icao="EGLC", t0=t0, base_curve=curve)
    event = _make_event("EGLC", t0, center_c=15)

    prior_std = [1.2 for _ in range(24)]
    w_morning = compute_kalman_nowcast_weight(
        prior_std_curve_c=prior_std,
        simulated_extremes_c=[14.5 + i * 0.019 for i in range(-100, 100)],
        lock_probability=0.02,
        obs_count=1,
        day_timestamps=ens.hourly_timestamps_utc,
        prior_mean_curve_c=curve,
        latest_obs_utc=t0 + timedelta(hours=1),
        polarity=Polarity.HIGHEST,
    )
    assert 0.05 <= w_morning <= 0.20

    w_peak = compute_kalman_nowcast_weight(
        prior_std_curve_c=prior_std,
        simulated_extremes_c=[15.0 + i * 0.004 for i in range(-100, 100)],
        lock_probability=0.80,
        obs_count=6,
        day_timestamps=ens.hourly_timestamps_utc,
        prior_mean_curve_c=curve,
        latest_obs_utc=t0 + timedelta(hours=14),
        polarity=Polarity.HIGHEST,
    )
    assert w_peak >= 0.80

    eng_nowcast = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_regional_nwp_weights=True,
        use_censored_max=True,
        use_intraday_nowcast=True,
    )
    eng_legacy = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_regional_nwp_weights=True,
        use_censored_max=True,
        use_intraday_nowcast=False,
    )

    obs_01z = [_make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=1), temp_c=8.2)]
    snap_pre = eng_nowcast.compute_probabilities(
        station=event.station,
        event=event,
        ensemble=ens,
        intraday_metars=[],
        clock=VirtualClock(t0 + timedelta(hours=1, minutes=5)),
        model_version="v4-nowcast",
    )
    snap_01z = eng_nowcast.compute_probabilities(
        station=event.station,
        event=event,
        ensemble=ens,
        intraday_metars=obs_01z,
        clock=VirtualClock(t0 + timedelta(hours=1, minutes=5)),
        model_version="v4-nowcast",
    )
    snap_legacy = eng_legacy.compute_probabilities(
        station=event.station,
        event=event,
        ensemble=ens,
        intraday_metars=obs_01z,
        clock=VirtualClock(t0 + timedelta(hours=1, minutes=5)),
        model_version="v2-legacy",
    )
    # 01Z transition must keep Student-t Prior continuity closer to Premarket than abrupt Gaussian MC switch
    diff_nowcast = max(abs(a.fair_probability - b.fair_probability) for a, b in zip(snap_pre.buckets, snap_01z.buckets))
    assert diff_nowcast < 0.08
    assert snap_01z.probability_sum == pytest.approx(1.0, abs=1e-6)
    assert snap_legacy.probability_sum == pytest.approx(1.0, abs=1e-6)

    # Physical impossible-bucket masking holds strictly after realized 15.1C high
    obs_peak = [
        *obs_01z,
        _make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=14), temp_c=15.1, wind_speed_kt=5),
        _make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=17), temp_c=12.4, wind_speed_kt=4),
    ]
    snap_post = eng_nowcast.compute_probabilities(
        station=event.station,
        event=event,
        ensemble=ens,
        intraday_metars=obs_peak,
        clock=VirtualClock(t0 + timedelta(hours=17, minutes=5)),
        model_version="v4-nowcast",
    )
    b14 = next(b for b in snap_post.buckets if b.label == "14°C")
    b15 = next(b for b in snap_post.buckets if b.label == "15°C")
    assert b14.is_impossible is True and b14.fair_probability == 0.0
    assert b15.fair_probability > 0.70

    # Strict temporal leakage check rejects future METAR >= decision_time
    future_obs = [_make_metar(station_icao="EGLC", observed_at_utc=t0 + timedelta(hours=5), temp_c=10.5)]
    with pytest.raises(TemporalIntegrityError):
        eng_nowcast.compute_probabilities(
            station=event.station,
            event=event,
            ensemble=ens,
            intraday_metars=future_obs,
            clock=VirtualClock(t0 + timedelta(hours=4)),
            strict_temporal=True,
        )


def test_debiased_family_variance_removes_constant_bias_expands_on_disagreement_and_falls_back() -> None:
    """Steady +1C AI warm bias yields tiny fam_var; real 2.5C frontal split widens sigma; missing shadow falls back."""
    t0 = datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc)
    curve = [8.0 + 7.0 * max(0.0, 1.0 - abs(h - 14) / 7.0) for h in range(24)]
    event = _make_event("EGLC", t0, center_c=15)
    station = event.station

    # History where AI is consistently +1.0C warmer than truth while Old3 and HighRes have 0.0C bias
    bias_hist = [
        DailyBiasObservation(
            local_date=(t0 - timedelta(days=d)).date(),
            forecast_extreme_c=15.0,
            observed_extreme_c=15.0,
            forecast_std_c=1.0,
            observed_at_utc=t0 - timedelta(days=d) + timedelta(hours=20),
            is_routine=True,
            raw_forecast_extreme_c=15.0,
            old3_extreme_c=15.0,
            highres_extreme_c=15.0,
            ai_extreme_c=16.0,
        )
        for d in range(1, 21)
    ]

    # Case 1: Calm agreement day once constant +1C AI bias is removed (Old3=15, HR=15, AI_raw=16 -> AI_deb=15)
    fv_calm = compute_debiased_family_var(
        mu_old3=15.0,
        mu_hr=15.0,
        mu_ai=16.0,
        recent_bias_obs=bias_hist,
        global_bias_obs=(),
        event_local_date=event.local_date,
        decision_time=t0 - timedelta(hours=2),
        strict_temporal=True,
    )
    assert fv_calm is not None and fv_calm < 0.05

    # Case 2: Real frontal disagreement (AI_raw=18.5 -> AI_deb=17.5 vs Old3/HR=15.0 -> 2.5C spread)
    fv_split = compute_debiased_family_var(
        mu_old3=15.0,
        mu_hr=15.0,
        mu_ai=18.5,
        recent_bias_obs=bias_hist,
        global_bias_obs=(),
        event_local_date=event.local_date,
        decision_time=t0 - timedelta(hours=2),
        strict_temporal=True,
    )
    assert fv_split is not None and fv_split > 1.0

    # End-to-end Engine sigma expansion on frontal disagreement vs calm agreement
    shadow_calm = {
        "shadow_models": {
            "fetched_at_utc": (t0 - timedelta(hours=2)).isoformat(),
            "highres_timestamps_utc": [(t0 + timedelta(hours=h)).isoformat() for h in range(24)],
            "highres": {
                "icon_eu": {"hourly_c": curve},
                "ecmwf_aifs025_single": {"hourly_c": [v + 1.0 for v in curve]},
            },
        }
    }
    shadow_split = {
        "shadow_models": {
            "fetched_at_utc": (t0 - timedelta(hours=2)).isoformat(),
            "highres_timestamps_utc": [(t0 + timedelta(hours=h)).isoformat() for h in range(24)],
            "highres": {
                "icon_eu": {"hourly_c": curve},
                "ecmwf_aifs025_single": {"hourly_c": [v + 3.5 for v in curve]},
            },
        }
    }
    ens_calm = _make_hourly_ensemble(station_icao="EGLC", t0=t0, base_curve=curve, metadata=shadow_calm)
    ens_split = _make_hourly_ensemble(station_icao="EGLC", t0=t0, base_curve=curve, metadata=shadow_split)
    ens_noshadow = _make_hourly_ensemble(station_icao="EGLC", t0=t0, base_curve=curve, metadata={})

    eng_fam = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
        use_family_variance=True,
        align_warmstart_bias_basis=True,
    )
    eng_nofam = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
        use_family_variance=False,
        align_warmstart_bias_basis=True,
    )

    day_idx = list(range(24))
    day_trajs = [[float(traj[i]) for i in day_idx] for traj in ens_calm.member_temps_c]
    raw_ext = [max(tr) for tr in day_trajs]

    l2_calm = eng_fam.evaluate_premarket_layer2(
        station=station, event=event, ensemble=ens_calm,
        day_indices=day_idx, day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=t0 - timedelta(hours=1), recent_bias_obs=bias_hist, strict_temporal=True,
    )
    l2_split = eng_fam.evaluate_premarket_layer2(
        station=station, event=event, ensemble=ens_split,
        day_indices=day_idx, day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=t0 - timedelta(hours=1), recent_bias_obs=bias_hist, strict_temporal=True,
    )
    assert l2_split.sigma_c > l2_calm.sigma_c * 1.25

    # Missing shadow fallback guard: sigma matches use_family_variance=False exactly (never under-disperses)
    l2_fb_fam = eng_fam.evaluate_premarket_layer2(
        station=station, event=event, ensemble=ens_noshadow,
        day_indices=day_idx, day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=t0 - timedelta(hours=1), recent_bias_obs=bias_hist, strict_temporal=True,
    )
    l2_fb_nofam = eng_nofam.evaluate_premarket_layer2(
        station=station, event=event, ensemble=ens_noshadow,
        day_indices=day_idx, day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=t0 - timedelta(hours=1), recent_bias_obs=bias_hist, strict_temporal=True,
    )
    assert l2_fb_fam.sigma_c == pytest.approx(l2_fb_nofam.sigma_c, abs=1e-9)
    assert l2_fb_fam.bias_probs == pytest.approx(l2_fb_nofam.bias_probs, abs=1e-9)

    # Strict temporal check rejects future family bias observation
    future_bias_obs = [
        DailyBiasObservation(
            local_date=(t0 - timedelta(days=1)).date(),
            forecast_extreme_c=15.0,
            observed_extreme_c=15.0,
            observed_at_utc=t0 + timedelta(hours=5),
            is_routine=True,
            old3_extreme_c=15.0,
            highres_extreme_c=15.0,
            ai_extreme_c=16.0,
        )
    ]
    with pytest.raises(TemporalIntegrityError):
        compute_debiased_family_var(
            mu_old3=15.0, mu_hr=15.0, mu_ai=16.0,
            recent_bias_obs=future_bias_obs, global_bias_obs=(),
            event_local_date=event.local_date,
            decision_time=t0 - timedelta(hours=1),
            strict_temporal=True,
        )
