"""Unit tests for v4.2 probability fixes (Bugs #1, #2, and #5b)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    EnsembleSnapshot,
    MetarObservation,
    Polarity,
    WeatherEvent,
)
from weather_quant.feeds.shadow_models import ShadowModelFeedHub
from weather_quant.probability.calibration import build_synthetic_degree_buckets
from weather_quant.probability.engine import (
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    build_daily_bias_observations_from_history,
)
from weather_quant.probability.intraday_nowcast import (
    build_intraday_prior_curve,
    extract_intraday_metar_features,
)


def _day_curve(peak_c: float, *, hours: int = 24) -> list[float]:
    return [peak_c - 6.0 * (abs(h - 14) / 14.0) for h in range(hours)]


def test_fix1_unbiased_intraday_prior_avoids_double_family_shift() -> None:
    """Verify use_unbiased_intraday_prior=True removes Old3->mu_c double counting on HighRes/AI."""
    station = get_station("EGLC")
    assert station is not None
    day_start = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    day_ts = [day_start + timedelta(hours=h) for h in range(24)]
    old3_curve = _day_curve(10.0)
    hr_curve = _day_curve(14.0)
    ai_curve = _day_curve(14.0)
    ts_iso = [ts.isoformat() for ts in day_ts]

    ens = EnsembleSnapshot(
        event_id="evt-fix1",
        station_icao="EGLC",
        fetched_at_utc=day_start - timedelta(hours=2),
        ingested_at_utc=day_start - timedelta(hours=2),
        hourly_timestamps_utc=day_ts,
        member_temps_c=[[v + (m - 10) * 0.05 for v in old3_curve] for m in range(21)],
        model_names=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        metadata={
            "shadow_models": {
                "fetched_at_utc": (day_start + timedelta(hours=8)).isoformat(),
                "highres_timestamps_utc": ts_iso,
                "highres": {"icon_d2": {"hourly_c": hr_curve}},
                "ensemble_timestamps_utc": ts_iso,
                "ensembles": {"ecmwf_aifs025": {"hourly_mean_c": ai_curve, "daily_max_std_c": {"2026-12-02": 0.4}}},
            }
        },
    )
    event = WeatherEvent(
        event_id="evt-fix1",
        slug="evt-fix1",
        title="EGLC Max",
        url="https://polymarket.com",
        station=station,
        local_date=date(2026, 12, 2),
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        unit="C",
        buckets=build_synthetic_degree_buckets(12, event_id="evt-fix1", half_width=5),
        fees_enabled=True,
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=day_start - timedelta(hours=6),
    )

    # Historical pair where all 3 families already have ~0 bias so station bias ~ 0C
    bias_obs = [
        DailyBiasObservation(
            local_date=date(2026, 11, 28 + k),
            forecast_extreme_c=12.0,
            observed_extreme_c=12.0,
            forecast_std_c=1.0,
            observed_at_utc=day_start - timedelta(days=4 - k),
            raw_forecast_extreme_c=10.0,
            old3_extreme_c=10.0,
            highres_extreme_c=14.0,
            ai_extreme_c=14.0,
        )
        for k in range(3)
    ]

    common_cfg = dict(
        distribution_mode="student_t_cdf",
        use_shadow_phys_ai=True,
        use_per_family_debias=True,
        use_family_variance=True,
        use_censored_max=True,
        use_intraday_nowcast=True,
        mos_anchor_weight=0.0,
        regional_family_weights={"EU:HIGHEST": (0.5, 0.25, 0.25)},
        shadow_model_weights={"icon_d2": 1.0, "ecmwf_aifs025_single": 1.0},
    )
    legacy_eng = EnsembleProbabilityEngine(**common_cfg, use_unbiased_intraday_prior=False)
    fixed_eng = EnsembleProbabilityEngine(**common_cfg, use_unbiased_intraday_prior=True)

    raw_ext = [max(traj) for traj in ens.member_temps_c]
    decision_time = day_start + timedelta(hours=10)
    l2_legacy = legacy_eng.evaluate_premarket_layer2(
        station=station,
        event=event,
        ensemble=ens,
        day_indices=list(range(24)),
        day_trajectories=ens.member_temps_c,
        raw_extremes_c=raw_ext,
        decision_time=decision_time,
        recent_bias_obs=bias_obs,
        global_bias_obs=bias_obs,
    )
    l2_fixed = fixed_eng.evaluate_premarket_layer2(
        station=station,
        event=event,
        ensemble=ens,
        day_indices=list(range(24)),
        day_trajectories=ens.member_temps_c,
        raw_extremes_c=raw_ext,
        decision_time=decision_time,
        recent_bias_obs=bias_obs,
        global_bias_obs=bias_obs,
    )
    assert l2_fixed.mu_c == pytest.approx(12.0, abs=0.05)

    prior_legacy = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso="2026-12-02",
        day_timestamps=day_ts,
        bias_trajectories=l2_legacy.bias_trajectories,
        ensemble=ens,
        decision_time=decision_time,
        bias_c=l2_legacy.mu_c - l2_legacy.raw_mean_c,
        family_weights=(0.5, 0.25, 0.25),
        model_weights={"icon_d2": 1.0, "ecmwf_aifs025_single": 1.0},
    )
    eff_old3 = l2_fixed.old3_bias_c if l2_fixed.old3_bias_c is not None else l2_fixed.bias_c
    prior_fixed = build_intraday_prior_curve(
        station=station,
        polarity=Polarity.HIGHEST,
        local_date_iso="2026-12-02",
        day_timestamps=day_ts,
        bias_trajectories=l2_fixed.bias_trajectories,
        ensemble=ens,
        decision_time=decision_time,
        bias_c=eff_old3,
        family_weights=(0.5, 0.25, 0.25),
        model_weights={"icon_d2": 1.0, "ecmwf_aifs025_single": 1.0},
        hr_bias_c=l2_fixed.hr_bias_c,
        ai_bias_c=l2_fixed.ai_bias_c,
        old3_anchor_remove_c=(l2_fixed.mu_c - l2_fixed.raw_mean_c) - eff_old3,
        post_blend_shift_c=l2_fixed.post_blend_shift_c,
    )

    # Legacy double-counts +2C delta across HR/AI (0.5*12 + 0.5*16 = 14C); fixed matches mu_c (~12C)
    assert max(prior_legacy.mean_curve_c) == pytest.approx(14.0, abs=0.1)
    assert max(prior_fixed.mean_curve_c) == pytest.approx(l2_fixed.mu_c, abs=0.05)


def test_fix2_freshest_premarket_bias_selection_respects_cutoff() -> None:
    """select_freshest_premarket=True selects newest <= D+2h snapshot instead of 3-day earliest or midday leak."""
    station = get_station("EGLC")
    assert station is not None
    target_d = date(2026, 12, 1)
    day_start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    day_ts = [day_start + timedelta(hours=h) for h in range(24)]

    def _snap(ingested: datetime, temp_c: float, *, with_shadow: bool) -> EnsembleSnapshot:
        meta = (
            {
                "shadow_models": {
                    "highres_timestamps_utc": [ts.isoformat() for ts in day_ts],
                    "highres": {"icon_d2": {"hourly_c": [temp_c] * 24}},
                }
            }
            if with_shadow
            else {}
        )
        return EnsembleSnapshot(
            event_id="evt-bias",
            station_icao="EGLC",
            fetched_at_utc=ingested,
            ingested_at_utc=ingested,
            hourly_timestamps_utc=day_ts,
            member_temps_c=[[temp_c] * 24 for _ in range(5)],
            model_names=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
            metadata=meta,
        )

    stale_snap = _snap(day_start - timedelta(days=3), 20.0, with_shadow=False)
    fresh_pre_snap = _snap(day_start - timedelta(hours=1), 12.0, with_shadow=True)
    midday_post_snap = _snap(day_start + timedelta(hours=12), 16.0, with_shadow=True)

    metars = [
        MetarObservation(
            station_icao="EGLC",
            raw_report=f"METAR EGLC 01{h:02d}20Z AUTO",
            observed_at_utc=day_start + timedelta(hours=h),
            ingested_at_utc=day_start + timedelta(hours=h, minutes=5),
            temp_c=11.0,
            whole_temp_c=11,
            is_routine=True,
        )
        for h in range(6, 15)
    ]

    obs_legacy = build_daily_bias_observations_from_history(
        station=station,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        ensembles=[stale_snap, fresh_pre_snap, midday_post_snap],
        metars=metars,
        before_local_date=date(2026, 12, 2),
        decision_time_utc=day_start + timedelta(days=1, hours=5),
        use_shadow_phys_ai=True,
        select_freshest_premarket=False,
    )
    obs_freshest = build_daily_bias_observations_from_history(
        station=station,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        ensembles=[stale_snap, fresh_pre_snap, midday_post_snap],
        metars=metars,
        before_local_date=date(2026, 12, 2),
        decision_time_utc=day_start + timedelta(days=1, hours=5),
        use_shadow_phys_ai=True,
        select_freshest_premarket=True,
    )

    assert len(obs_legacy) == 1
    assert obs_legacy[0].raw_forecast_extreme_c == pytest.approx(20.0)
    assert obs_legacy[0].highres_extreme_c is None

    assert len(obs_freshest) == 1
    assert obs_freshest[0].local_date == target_d
    assert obs_freshest[0].raw_forecast_extreme_c == pytest.approx(12.0)
    assert obs_freshest[0].highres_extreme_c == pytest.approx(12.0)


def test_fix5b_cloud_cover_aligns_to_target_heating_window() -> None:
    """align_cloud_cover_to_day=True uses target-day window rather than 96h average."""
    station = get_station("EGLC")
    assert station is not None
    day_start = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    day_ts = [day_start + timedelta(hours=h) for h in range(24)]
    curve = _day_curve(15.0)

    # Build 96h timestamps (yesterday + today + tomorrow + day after): 0% everywhere except target day (h 8..16 = 100%)
    all_ts: list[str] = []
    all_cloud: list[float] = []
    origin_96 = day_start - timedelta(days=1)
    for h in range(96):
        ts = origin_96 + timedelta(hours=h)
        all_ts.append(ts.isoformat())
        if day_start + timedelta(hours=8) <= ts <= day_start + timedelta(hours=16):
            all_cloud.append(100.0)
        else:
            all_cloud.append(0.0)

    ens = EnsembleSnapshot(
        event_id="evt-cloud",
        station_icao="EGLC",
        fetched_at_utc=day_start - timedelta(hours=1),
        ingested_at_utc=day_start - timedelta(hours=1),
        hourly_timestamps_utc=day_ts,
        member_temps_c=[curve for _ in range(5)],
        model_names=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        metadata={
            "cloud_cover": all_cloud,
            "shadow_models": {
                "highres_timestamps_utc": all_ts,
                "cloud_cover": all_cloud,
            },
        },
    )
    obs = [
        MetarObservation(
            station_icao="EGLC",
            raw_report="METAR EGLC 021020Z AUTO",
            observed_at_utc=day_start + timedelta(hours=10),
            ingested_at_utc=day_start + timedelta(hours=10, minutes=2),
            temp_c=12.5,
            whole_temp_c=13,
            cloud_cover_oktas=8,
            is_routine=True,
        )
    ]

    feats_legacy = extract_intraday_metar_features(
        valid_obs=obs,
        obs_temps_c=[12.5],
        day_timestamps=day_ts,
        prior_mean_curve_c=curve,
        station_tz=ZoneInfo(station.timezone),
        polarity=Polarity.HIGHEST,
        ensemble=ens,
        align_cloud_cover_to_day=False,
    )
    feats_aligned = extract_intraday_metar_features(
        valid_obs=obs,
        obs_temps_c=[12.5],
        day_timestamps=day_ts,
        prior_mean_curve_c=curve,
        station_tz=ZoneInfo(station.timezone),
        polarity=Polarity.HIGHEST,
        ensemble=ens,
        align_cloud_cover_to_day=True,
    )

    # Legacy averages 96h (~9.4% cloud) vs 100% METAR -> large negative cloud_adj; aligned matches 100% forecast -> ~0
    assert feats_legacy.cloud_radiation_adj_c < -0.3
    assert feats_aligned.cloud_radiation_adj_c == pytest.approx(0.0, abs=1e-6)


@pytest.mark.asyncio
async def test_shadow_enrich_ensemble_attaches_cloud_timestamps() -> None:
    station = get_station("EGLC")
    assert station is not None
    t0 = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    hub = ShadowModelFeedHub(clock=VirtualClock(t0), enabled=True)
    ts_list = [(t0 + timedelta(hours=h)).isoformat() for h in range(4)]
    hub._hr_cache["EGLC"] = (t0, ts_list, {"icon_d2": {"hourly_c": [10.0] * 4}})
    hub._cache["EGLC"] = (
        t0,
        {
            "fetched_at_utc": t0.isoformat(),
            "highres_timestamps_utc": ts_list,
            "cloud_cover": [10.0, None, 50.0, 90.0],
        },
    )
    ens = EnsembleSnapshot(
        event_id="evt-enr",
        station_icao="EGLC",
        fetched_at_utc=t0,
        ingested_at_utc=t0,
        hourly_timestamps_utc=[t0 + timedelta(hours=h) for h in range(4)],
        member_temps_c=[[10.0] * 4],
        model_names=["ecmwf_ifs025"],
    )
    enriched = await hub.enrich_ensemble(ens, station)
    assert enriched.metadata["cloud_cover"] == [10.0, 50.0, 90.0]
    assert enriched.metadata["cloud_cover_timestamps_utc"] == [ts_list[0], ts_list[2], ts_list[3]]
