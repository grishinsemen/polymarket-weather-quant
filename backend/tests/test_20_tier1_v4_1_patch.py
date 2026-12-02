"""Offline unit tests for Tier 1 Contour-1 upgrades (emos-phys-ai-v4.1 patch)."""

from __future__ import annotations

import io
import math
import zipfile
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx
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
from weather_quant.feeds.hub import ExternalMosFeedHub, apply_date_mos_anchors
from weather_quant.feeds.mosmix import parse_mosmix_kml
from weather_quant.feeds.shadow_models import select_shadow_models_for_station
from weather_quant.probability.calibration import build_synthetic_degree_buckets
from weather_quant.probability.censored_max import simulate_censored_extreme
from weather_quant.probability.engine import DailyBiasObservation, EnsembleProbabilityEngine
from weather_quant.probability.intraday_nowcast import compute_kalman_nowcast_weight
from weather_quant.probability.student_t_emos import (
    compute_debiased_family_means_and_var,
    compute_external_mos_posterior,
    compute_horizon_sigma_multiplier,
    extract_ai_ensemble_daily_std_c,
    extract_minutely_15_peak_delta_c,
)


def _kmz_with_tx_tn(*, tx_kelvin: float, tn_kelvin: float) -> bytes:
    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml:kml xmlns:kml="http://www.opengis.net/kml/2.2" xmlns:dwd="https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd">
  <kml:Document>
    <kml:ExtendedData>
      <dwd:ProductDefinition>
        <dwd:IssueTime>2026-12-01T12:00:00.000Z</dwd:IssueTime>
        <dwd:ForecastTimeSteps>
          <dwd:TimeStep>2026-12-02T06:00:00.000Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-02T12:00:00.000Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-02T14:00:00.000Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-02T18:00:00.000Z</dwd:TimeStep>
        </dwd:ForecastTimeSteps>
      </dwd:ProductDefinition>
    </kml:ExtendedData>
    <kml:Placemark>
      <kml:ExtendedData>
        <dwd:Forecast dwd:elementName="TTT">
          <dwd:value>280.15 285.15 287.15 283.15</dwd:value>
        </dwd:Forecast>
        <dwd:Forecast dwd:elementName="TX">
          <dwd:value>- - - {tx_kelvin:.2f}</dwd:value>
        </dwd:Forecast>
        <dwd:Forecast dwd:elementName="TN">
          <dwd:value>{tn_kelvin:.2f} - - -</dwd:value>
        </dwd:Forecast>
      </kml:ExtendedData>
    </kml:Placemark>
  </kml:Document>
</kml:kml>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("MOSMIX_L_LATEST_EDDM.kml", kml.encode("utf-8"))
    return buf.getvalue()


def test_mosmix_tx_tn_extraction_and_outlier_bounds() -> None:
    eddm = get_station("EDDM")
    assert eddm is not None
    # TTT high = 14.0C (287.15K), TTT low = 7.0C (280.15K); TX = 14.9C, TN = 6.2C
    res = parse_mosmix_kml(
        _kmz_with_tx_tn(tx_kelvin=288.05, tn_kelvin=279.35),
        station=eddm,
        target_local_date=date(2026, 12, 2),
        ingested_at_utc=datetime(2026, 12, 1, 13, 30, tzinfo=timezone.utc),
    )
    assert res is not None
    assert res.predicted_high_c == pytest.approx(14.9, abs=1e-2)
    assert res.predicted_low_c == pytest.approx(6.2, abs=1e-2)
    assert res.metadata["tx_c"] == pytest.approx(14.9, abs=1e-2)
    assert res.metadata["tn_c"] == pytest.approx(6.2, abs=1e-2)

    # Outlier TX (+5C above hourly peak) and TN (-5C below hourly trough) must be ignored
    res_out = parse_mosmix_kml(
        _kmz_with_tx_tn(tx_kelvin=292.15, tn_kelvin=274.15),
        station=eddm,
        target_local_date=date(2026, 12, 2),
        ingested_at_utc=datetime(2026, 12, 1, 13, 30, tzinfo=timezone.utc),
    )
    assert res_out is not None
    assert res_out.predicted_high_c == pytest.approx(14.0, abs=1e-2)
    assert res_out.predicted_low_c == pytest.approx(7.0, abs=1e-2)
    assert "tx_c" not in res_out.metadata
    assert "tn_c" not in res_out.metadata


@pytest.mark.asyncio
async def test_hub_nbp_quantile_flattening_and_mos_posterior_dedup() -> None:
    klga = get_station("KLGA")
    assert klga is not None
    clock = VirtualClock(datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc))

    nbp_text = """
 KLGA   NBM  NBP GUIDANCE    12/01/2026  1200 UTC
    WED 02| THU 03|
 UTC    12| 00  12| 00
 FHR    24| 36  48| 60
 TXNMN  41| 49  39| 51
 TXNSD   1|  2   1|  2
 TXNP1  39| 46  37| 48
 TXNP2  40| 48  38| 50
 TXNP5  41| 49  39| 51
 TXNP7  42| 50  40| 52
 TXNP9  43| 52  41| 54
"""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "noaa-nbm-grib2-pds.s3.amazonaws.com" and "nbptx" in request.url.path:
            return httpx.Response(200, text=nbp_text)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        hub = ExternalMosFeedHub(clock=clock, client=client, refresh_minutes=60, enabled=True)
        anchors = await hub.get_anchors(klga, date(2026, 12, 2))
        assert anchors["nbp_high_c"] == pytest.approx((49.0 - 32.0) * 5.0 / 9.0, abs=1e-2)
        assert anchors["nbp_high_p10_c"] == pytest.approx((46.0 - 32.0) * 5.0 / 9.0, abs=1e-2)
        assert anchors["nbp_high_p90_c"] == pytest.approx((52.0 - 32.0) * 5.0 / 9.0, abs=1e-2)
        assert anchors["nbp_low_p50_c"] == pytest.approx((41.0 - 32.0) * 5.0 / 9.0, abs=1e-2)

    snap = EnsembleSnapshot(
        event_id="evt-nbp",
        station_icao="KLGA",
        fetched_at_utc=clock.now(),
        ingested_at_utc=clock.now(),
        models=["ecmwf_ifs025"],
        member_count=1,
        hourly_timestamps_utc=[clock.now()],
        member_temps_c=[[10.0]],
        metadata={
            "nbp_high_c": 12.0,
            "nbp_uncertainty_c": 0.9,
            "nbm_high_c": 9.0,
            "nbm_uncertainty_c": 0.9,
            "mos_anchors_by_date": {"2026-12-03": {"mosmix_high_c": 11.0}},
        },
    )
    # Zero MOS weight returns exact no-op
    assert compute_external_mos_posterior(
        ensemble=snap, polarity=Polarity.HIGHEST, emos_mean_c=10.0, mos_anchor_weight=0.0
    ) == (0.0, 1.0)
    # Positive weight prefers nbp_high_c (12.0) and avoids double-counting nbm_high_c (9.0)
    shift, _ = compute_external_mos_posterior(
        ensemble=snap, polarity=Polarity.HIGHEST, emos_mean_c=10.0, emos_std_c=1.0, mos_anchor_weight=0.30
    )
    assert shift > 0.0
    projected = apply_date_mos_anchors(snap, date(2026, 12, 3))
    assert "nbp_high_c" not in projected.metadata
    assert projected.metadata["mosmix_high_c"] == pytest.approx(11.0)


def test_uk_shadow_models_include_both_icon_d2_and_icon_eu() -> None:
    for icao in ("EGLC", "EGLL"):
        st = get_station(icao)
        assert st is not None
        _, hr_models, _ = select_shadow_models_for_station(st)
        assert "icon_d2" in hr_models
        assert "icon_eu" in hr_models
        assert "ukmo_uk_deterministic_2km" in hr_models


def test_per_family_debias_and_robust_t_outlier_resistance() -> None:
    t0 = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    target_day = date(2026, 12, 2)
    hist: list[DailyBiasObservation] = []
    # True target = 15.0; Old3 predicts 15.5 (-0.5 bias), HR predicts 15.0 (0 bias), AI predicts 14.0 (+1.0 bias)
    for k in range(1, 16):
        obs_temp = 15.0
        # Inject one +8C storm outlier at k=10 to verify Student-t robustness
        if k == 10:
            obs_temp = 23.0
        hist.append(
            DailyBiasObservation(
                local_date=target_day - timedelta(days=k),
                forecast_extreme_c=15.0,
                observed_extreme_c=obs_temp,
                forecast_std_c=1.0,
                observed_at_utc=t0 - timedelta(days=k),
                is_routine=True,
                raw_forecast_extreme_c=15.5,
                old3_extreme_c=15.5,
                highres_extreme_c=15.0,
                ai_extreme_c=14.0,
            )
        )

    mu_rob, fam_var, _ = compute_debiased_family_means_and_var(
        mu_old3=15.5,
        mu_hr=15.0,
        mu_ai=14.0,
        family_weights=(0.25, 0.45, 0.30),
        recent_bias_obs=hist,
        global_bias_obs=(),
        event_local_date=target_day,
        decision_time=t0,
        window_days=60,
        half_life_days=10.0,
        shrinkage_days=2.0,
        use_robust_t_location=True,
        location_nu=6.0,
    )
    mu_ls, _, _ = compute_debiased_family_means_and_var(
        mu_old3=15.5,
        mu_hr=15.0,
        mu_ai=14.0,
        family_weights=(0.25, 0.45, 0.30),
        recent_bias_obs=hist,
        global_bias_obs=(),
        event_local_date=target_day,
        decision_time=t0,
        window_days=60,
        half_life_days=10.0,
        shrinkage_days=2.0,
        use_robust_t_location=False,
        location_nu=6.0,
    )
    # Robust t-MLE stays much closer to true 15.0C than non-robust weighted mean
    assert abs(mu_rob - 15.0) < abs(mu_ls - 15.0)
    assert abs(mu_rob - 15.0) < 0.35
    assert fam_var is not None and fam_var < 0.15

    # If AI is absent on target day, per-family debiased blend STILL targets ~15.0C (no residual +1C AI shift)
    mu_no_ai, _, _ = compute_debiased_family_means_and_var(
        mu_old3=15.5,
        mu_hr=15.0,
        mu_ai=None,
        family_weights=(0.25, 0.45, 0.30),
        recent_bias_obs=hist,
        global_bias_obs=(),
        event_local_date=target_day,
        decision_time=t0,
        window_days=60,
        half_life_days=10.0,
        shrinkage_days=2.0,
        use_robust_t_location=True,
        location_nu=6.0,
    )
    assert abs(mu_no_ai - 15.0) < 0.35


def _make_klga_v41_snapshot(
    t0: datetime,
    target_day: date,
    *,
    ai_std_c: float,
    m15_high_c: float,
) -> EnsembleSnapshot:
    start_utc = datetime(target_day.year, target_day.month, target_day.day, 0, 0, tzinfo=timezone.utc)
    hours = [start_utc + timedelta(hours=h) for h in range(30)]
    curve = [8.0 + 6.0 * math.exp(-0.5 * ((h - 19) / 3.0) ** 2) for h in range(len(hours))]
    ecmwf = [v - 0.3 for v in curve]
    gfs = [v + 0.3 for v in curve]
    icon = list(curve)
    members = [ecmwf, gfs, icon]
    return EnsembleSnapshot(
        event_id="evt-klga-v41",
        station_icao="KLGA",
        fetched_at_utc=t0,
        ingested_at_utc=t0,
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=3,
        hourly_timestamps_utc=hours,
        member_temps_c=members,
        metadata={
            "model_hourly_means_c": {
                "ecmwf_ifs025": ecmwf,
                "gfs_seamless": gfs,
                "icon_seamless": icon,
            },
            "shadow_models": {
                "fetched_at_utc": t0.isoformat(),
                "highres_timestamps_utc": [ts.isoformat() for ts in hours],
                "highres": {
                    "gfs_hrrr": {
                        "hourly_c": curve,
                        "minutely_15_daily_max_c": {target_day.isoformat(): m15_high_c},
                    },
                    "ecmwf_aifs025_single": {"hourly_c": curve},
                    "ncep_aigfs025": {"hourly_c": curve},
                },
                "ensembles": {
                    "ecmwf_aifs025": {
                        "member_count": 51,
                        "daily_max_std_c": {target_day.isoformat(): ai_std_c},
                    },
                    "ncep_aigefs025": {
                        "member_count": 31,
                        "daily_max_std_c": {target_day.isoformat(): ai_std_c},
                    },
                },
            },
        },
    )


def test_horizon_sigma_ai_spread_premarket_m15_and_v4_invariance() -> None:
    klga = get_station("KLGA")
    assert klga is not None
    target_day = date(2026, 12, 2)
    t_fetch = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
    snap_calm = _make_klga_v41_snapshot(t_fetch, target_day, ai_std_c=0.40, m15_high_c=14.6)
    snap_storm = _make_klga_v41_snapshot(t_fetch, target_day, ai_std_c=2.10, m15_high_c=14.6)

    assert extract_ai_ensemble_daily_std_c(snap_calm, target_day, Polarity.HIGHEST) == pytest.approx(0.40, abs=1e-3)
    assert extract_minutely_15_peak_delta_c(snap_calm, target_day, klga.timezone, Polarity.HIGHEST) == pytest.approx(0.60, abs=1e-2)
    assert compute_horizon_sigma_multiplier(36.0) == pytest.approx(1.0, abs=1e-3)
    assert 0.70 <= compute_horizon_sigma_multiplier(14.0) < compute_horizon_sigma_multiplier(36.0)
    assert compute_horizon_sigma_multiplier(2.0) >= 0.70

    buckets = build_synthetic_degree_buckets(14, event_id="evt-klga-v41", half_width=5)
    event = WeatherEvent(
        event_id="evt-klga-v41",
        slug="klga-v41",
        title="KLGA v4.1 Test",
        url="https://polymarket.com",
        station=klga,
        local_date=target_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="C",
        buckets=buckets,
        discovered_at_utc=t_fetch,
    )

    eng_v4 = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
        use_family_variance=True,
        use_censored_max=True,
        use_intraday_nowcast=True,
        mos_anchor_weight=0.0,
    )
    eng_v41 = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
        use_family_variance=True,
        use_censored_max=True,
        use_intraday_nowcast=True,
        mos_anchor_weight=0.0,
        bias_half_life_days=10.0,
        use_robust_t_bias=True,
        use_per_family_debias=True,
        use_horizon_sigma_scaling=True,
        horizon_sigma_ref_hours=36.0,
        horizon_sigma_floor=0.70,
        ai_ensemble_spread_weight=0.25,
        use_premarket_minutely_15=True,
        use_v4_1_censored_max=True,
    )

    day_idx = list(range(5, 29))
    day_trajs = [[float(traj[i]) for i in day_idx] for traj in snap_calm.member_temps_c]
    raw_ext = [max(traj) for traj in day_trajs]
    peak_ts = snap_calm.hourly_timestamps_utc[day_idx[14]]  # hour=19Z

    s_36 = eng_v41.evaluate_premarket_layer2(
        station=klga, event=event, ensemble=snap_calm, day_indices=day_idx,
        day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=peak_ts - timedelta(hours=36),
    )
    s_14 = eng_v41.evaluate_premarket_layer2(
        station=klga, event=event, ensemble=snap_calm, day_indices=day_idx,
        day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=peak_ts - timedelta(hours=14),
    )
    s_04 = eng_v41.evaluate_premarket_layer2(
        station=klga, event=event, ensemble=snap_calm, day_indices=day_idx,
        day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=peak_ts - timedelta(hours=4),
    )
    assert s_04.sigma_c < s_14.sigma_c < s_36.sigma_c

    # Stormy AI spread widens sigma_c significantly vs calm AI spread
    s_storm = eng_v41.evaluate_premarket_layer2(
        station=klga, event=event, ensemble=snap_storm, day_indices=day_idx,
        day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=peak_ts - timedelta(hours=14),
    )
    assert s_storm.sigma_c > s_14.sigma_c + 0.15

    # Premarket minutely_15 lifts v4.1 mu_c by ~+0.6C relative to v4 at equal 36h lead
    s_v4_36 = eng_v4.evaluate_premarket_layer2(
        station=klga, event=event, ensemble=snap_calm, day_indices=day_idx,
        day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=peak_ts - timedelta(hours=36),
    )
    assert s_36.mu_c - s_v4_36.mu_c == pytest.approx(0.60, abs=0.05)

    # Legacy v4 remains completely invariant to AI ensemble spread and horizon changes
    s_v4_storm = eng_v4.evaluate_premarket_layer2(
        station=klga, event=event, ensemble=snap_storm, day_indices=day_idx,
        day_trajectories=day_trajs, raw_extremes_c=raw_ext,
        decision_time=peak_ts - timedelta(hours=4),
    )
    assert s_v4_storm.sigma_c == pytest.approx(s_v4_36.sigma_c, abs=1e-9)
    assert s_v4_storm.mu_c == pytest.approx(s_v4_36.mu_c, abs=1e-9)


def test_censored_max_v4_1_post_peak_noise_t_30m_and_early_ramp() -> None:
    t0 = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
    day_ts = [t0 + timedelta(hours=h) for h in range(24)]
    prior_mean = [8.0 + 7.0 * math.exp(-0.5 * ((h - 14) / 3.2) ** 2) for h in range(24)]
    prior_std = [1.0 for _ in range(24)]

    # 2h after peak: realized max 15.0C, already cooled to 14.3C at 16:00
    obs = [
        (t0 + timedelta(hours=12), 14.2),
        (t0 + timedelta(hours=14), 15.0),
        (t0 + timedelta(hours=16), 14.3),
    ]
    res_old = simulate_censored_extreme(
        day_timestamps=day_ts,
        prior_mean_curve_c=prior_mean,
        prior_std_curve_c=prior_std,
        obs_points=obs,
        polarity=Polarity.HIGHEST,
        seed_key="eglc:post",
        n_simulations=1000,
        obs_noise_c=0.35,
        include_future_obs_noise=False,
        student_t_df=None,
        future_step_minutes=60,
    )
    res_new = simulate_censored_extreme(
        day_timestamps=day_ts,
        prior_mean_curve_c=prior_mean,
        prior_std_curve_c=prior_std,
        obs_points=obs,
        polarity=Polarity.HIGHEST,
        seed_key="eglc:post",
        n_simulations=1000,
        obs_noise_c=0.35,
        include_future_obs_noise=True,
        student_t_df=6.0,
        future_step_minutes=30,
    )
    p_breach_old = sum(1 for x in res_old.simulated_extremes_c if x > 15.5) / len(res_old.simulated_extremes_c)
    p_breach_new = sum(1 for x in res_new.simulated_extremes_c if x > 15.5) / len(res_new.simulated_extremes_c)
    assert p_breach_new > p_breach_old
    assert res_new.lock_probability < res_old.lock_probability
    assert len(res_new.conditional_future_mean_c) == 15  # 16:30..23:30 inclusive at 30m step

    # 1h after peak (14.8C vs 15.0C max): v4.1 keeps meaningful upside instead of premature lock
    obs_1h = [(t0 + timedelta(hours=12), 14.2), (t0 + timedelta(hours=14), 15.0), (t0 + timedelta(hours=15), 14.8)]
    res_1h_old = simulate_censored_extreme(
        day_timestamps=day_ts, prior_mean_curve_c=prior_mean, prior_std_curve_c=prior_std,
        obs_points=obs_1h, polarity=Polarity.HIGHEST, seed_key="eglc:1h", n_simulations=1000,
        obs_noise_c=0.35, include_future_obs_noise=False, student_t_df=None, future_step_minutes=60,
    )
    res_1h_new = simulate_censored_extreme(
        day_timestamps=day_ts, prior_mean_curve_c=prior_mean, prior_std_curve_c=prior_std,
        obs_points=obs_1h, polarity=Polarity.HIGHEST, seed_key="eglc:1h", n_simulations=1000,
        obs_noise_c=0.35, include_future_obs_noise=True, student_t_df=6.0, future_step_minutes=30,
    )
    p1h_old = sum(1 for x in res_1h_old.simulated_extremes_c if x > 15.2) / len(res_1h_old.simulated_extremes_c)
    p1h_new = sum(1 for x in res_1h_new.simulated_extremes_c if x > 15.2) / len(res_1h_new.simulated_extremes_c)
    assert p1h_new >= 0.03 and p1h_new > p1h_old

    # Early morning weight cap under soft_early_ramp=True
    w_early = compute_kalman_nowcast_weight(
        prior_std_curve_c=prior_std,
        simulated_extremes_c=[14.5 + i * 0.002 for i in range(-100, 100)],
        lock_probability=0.05,
        obs_count=3,
        day_timestamps=day_ts,
        prior_mean_curve_c=prior_mean,
        latest_obs_utc=t0 + timedelta(hours=2),  # 12h before peak
        polarity=Polarity.HIGHEST,
        soft_early_ramp=True,
    )
    assert 0.05 <= w_early <= 0.15

    # End-to-end EGLC impossible-bucket zeroing & strict_temporal guard
    eglc = get_station("EGLC")
    assert eglc is not None
    event = WeatherEvent(
        event_id="evt-eglc-v41",
        slug="eglc-v41",
        title="EGLC Test",
        url="https://polymarket.com",
        station=eglc,
        local_date=date(2026, 12, 2),
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        unit="C",
        buckets=build_synthetic_degree_buckets(15, event_id="evt-eglc-v41", half_width=4),
        discovered_at_utc=t0 - timedelta(hours=12),
    )
    ens = EnsembleSnapshot(
        event_id=event.event_id,
        station_icao="EGLC",
        fetched_at_utc=t0 - timedelta(hours=2),
        ingested_at_utc=t0 - timedelta(hours=2),
        models=["ecmwf_ifs025"],
        member_count=3,
        hourly_timestamps_utc=day_ts,
        member_temps_c=[prior_mean, [v + 0.3 for v in prior_mean], [v - 0.3 for v in prior_mean]],
        metadata={},
    )
    metars = [
        MetarObservation(
            station_icao="EGLC",
            raw_report="METAR EGLC 021420Z 15/10",
            observed_at_utc=t0 + timedelta(hours=14, minutes=20),
            ingested_at_utc=t0 + timedelta(hours=14, minutes=25),
            temp_c=15.0,
            whole_temp_c=15,
            has_remark_tenths=False,
            is_routine=True,
        ),
        MetarObservation(
            station_icao="EGLC",
            raw_report="METAR EGLC 021620Z 14/10",
            observed_at_utc=t0 + timedelta(hours=16, minutes=20),
            ingested_at_utc=t0 + timedelta(hours=16, minutes=25),
            temp_c=14.0,
            whole_temp_c=14,
            has_remark_tenths=False,
            is_routine=True,
        ),
    ]
    eng_v41 = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_regional_nwp_weights=True,
        use_censored_max=True,
        use_intraday_nowcast=True,
        mos_anchor_weight=0.0,
        use_v4_1_censored_max=True,
    )
    snap_out = eng_v41.compute_probabilities(
        station=eglc,
        event=event,
        ensemble=ens,
        intraday_metars=metars,
        clock=VirtualClock(t0 + timedelta(hours=16, minutes=30)),
        strict_temporal=True,
    )
    assert snap_out.probability_sum == pytest.approx(1.0, abs=1e-6)
    for b_meta, b_prob in zip(event.buckets, snap_out.buckets):
        if b_meta.upper_bound is not None and b_meta.upper_bound < 15.0:
            assert b_prob.is_impossible is True
            assert b_prob.fair_probability == 0.0

    with pytest.raises(TemporalIntegrityError):
        eng_v41.compute_probabilities(
            station=eglc,
            event=event,
            ensemble=ens,
            intraday_metars=metars,
            clock=VirtualClock(t0 + timedelta(hours=15, minutes=0)),
            strict_temporal=True,
        )
