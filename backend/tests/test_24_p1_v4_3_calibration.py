"""TDD tests for Phase P1 (emos-phys-ai-v4.3): clean HighRes, per-model bias, NBP quantiles, diurnal censored-max."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from weather_quant.domain.models import EnsembleSnapshot, Polarity, Station
from weather_quant.probability.engine import DailyBiasObservation
from weather_quant.probability.student_t_emos import (
    compute_external_mos_posterior,
)


def _make_station(icao: str, city: str, country: str, tz: str) -> Station:
    return Station(
        icao=icao,
        name=f"{city} Airport",
        city=city,
        lat=40.0,
        lon=0.0,
        elevation_m=100.0,
        timezone=tz,
        country=country,
    )


def _make_shadow_ensemble(
    *,
    station: Station,
    local_day: date,
    highres_temps: dict[str, float],
    ai_temps: dict[str, float] | None = None,
    old3_temp: float = 10.0,
    extra_meta: dict | None = None,
) -> EnsembleSnapshot:
    tz = ZoneInfo(station.timezone)
    start_local = datetime(local_day.year, local_day.month, local_day.day, 0, 0, tzinfo=tz)
    ts_utc = [(start_local + timedelta(hours=h)).astimezone(timezone.utc) for h in range(24)]
    ts_iso = [t.strftime("%Y-%m-%dT%H:%M") for t in ts_utc]

    hr_payload: dict[str, dict] = {
        m: {"hourly_c": [val] * 24} for m, val in highres_temps.items()
    }
    if ai_temps:
        for m, val in ai_temps.items():
            hr_payload[m] = {"hourly_c": [val] * 24}

    meta: dict = {
        "shadow_models": {
            "fetched_at_utc": (start_local - timedelta(hours=6)).astimezone(timezone.utc).isoformat(),
            "highres_timestamps_utc": ts_iso,
            "highres": hr_payload,
        }
    }
    if extra_meta:
        meta.update(extra_meta)

    return EnsembleSnapshot(
        event_id=f"ev-{station.icao.lower()}",
        station_icao=station.icao,
        fetched_at_utc=(start_local - timedelta(hours=6)).astimezone(timezone.utc),
        ingested_at_utc=(start_local - timedelta(hours=6)).astimezone(timezone.utc),
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=3,
        hourly_timestamps_utc=ts_utc,
        member_temps_c=[[old3_temp] * 24, [old3_temp] * 24, [old3_temp] * 24],
        metadata=meta,
    )


def test_external_mos_posterior_uses_nbp_p50_and_quantile_uncertainty() -> None:
    """compute_external_mos_posterior must read nbp_high_p50_c and (p90 - p10) quantile spread when nbp_high_c is absent."""
    kdal = _make_station("KDAL", "Dallas", "US", "America/Chicago")
    ens = _make_shadow_ensemble(
        station=kdal,
        local_day=date(2026, 12, 5),
        highres_temps={},
        extra_meta={
            "nbp_high_p10_c": 17.0,
            "nbp_high_p50_c": 19.0,
            "nbp_high_p90_c": 21.0,
        },
    )
    shift_c, sigma_scale = compute_external_mos_posterior(
        ensemble=ens,
        polarity=Polarity.HIGHEST,
        emos_mean_c=21.0,
        emos_std_c=1.2,
        mos_anchor_weight=0.25,
        sigma_shrink_strength=0.20,
    )
    # Must pull emos_mean_c=21.0 downward toward nbp_high_p50_c=19.0!
    assert shift_c < -0.20
    assert sigma_scale < 1.0


def test_clean_convective_highres_excludes_coarse_synoptic_and_nbm() -> None:
    """In v4.3 per-model mode, LIMC convective HighRes must ignore coarse arpege_europe, and KDAL must exclude ncep_nbm_conus."""
    from weather_quant.probability.student_t_emos import (
        CONVECTIVE_HIGHRES_MODELS,
        compute_debiased_per_model_details,
    )

    assert "ncep_nbm_conus" not in CONVECTIVE_HIGHRES_MODELS
    assert "meteofrance_arpege_europe" not in CONVECTIVE_HIGHRES_MODELS
    assert "ukmo_global_deterministic_10km" not in CONVECTIVE_HIGHRES_MODELS
    assert "jma_gsm" not in CONVECTIVE_HIGHRES_MODELS
    assert {"gfs_hrrr", "icon_d2", "meteofrance_arome_france", "gem_hrdps_continental", "jma_msm"}.issubset(
        set(CONVECTIVE_HIGHRES_MODELS)
    )

    # Case 1 (LIMC): 1.3-2.5km models agree at 8.3-8.6C, coarse arpege_europe=4.3C and Old3=3.8C
    limc_shadow = {
        "icon_d2": 8.6,
        "meteofrance_arome_france": 8.3,
        "knmi_harmonie_arome_europe": 8.6,
        "meteofrance_arpege_europe": 4.3,
        "ecmwf_aifs025_single": 7.5,
        "ncep_aigfs025": 8.5,
    }
    dec_t = datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc)
    res_limc = compute_debiased_per_model_details(
        mu_old3=3.8,
        shadow_extremes=limc_shadow,
        family_weights=(0.20, 0.50, 0.30),
        model_weights={
            "icon_d2": 1.0,
            "meteofrance_arome_france": 1.0,
            "knmi_harmonie_arome_europe": 1.0,
            "meteofrance_arpege_europe": 1.0,
            "ecmwf_aifs025_single": 1.0,
            "ncep_aigfs025": 1.0,
        },
        recent_bias_obs=(),
        global_bias_obs=(),
        event_local_date=date(2026, 12, 3),
        decision_time=dec_t,
    )
    # Convective HighRes mean must stay ~8.5C (unpolluted by arpege_europe=4.3C)
    assert res_limc.debiased_hr_c is not None
    assert res_limc.debiased_hr_c == pytest.approx(8.5, abs=0.05)

    # Case 2 (KDAL D-2): gfs_hrrr not yet available; only ncep_nbm_conus=21.5C present.
    # Historical gfs_hrrr has +1.5C bias, while ncep_nbm_conus is excluded from convective HighRes ->
    # must NEVER slap HRRR's +1.5C bias onto ncep_nbm_conus!
    hist = [
        DailyBiasObservation(
            local_date=date(2026, 12, 3) - timedelta(days=k),
            forecast_extreme_c=18.0,
            observed_extreme_c=19.5,
            old3_extreme_c=19.5,
            highres_extreme_c=18.0,
            ai_extreme_c=19.5,
            shadow_extremes_c={
                "gfs_hrrr": 18.0,
                "ncep_nbm_conus": 19.5,
                "ecmwf_aifs025_single": 19.5,
            },
            observed_at_utc=dec_t - timedelta(days=k),
            is_routine=True,
        )
        for k in range(1, 15)
    ]
    res_kdal_d2 = compute_debiased_per_model_details(
        mu_old3=20.0,
        shadow_extremes={"ncep_nbm_conus": 21.5, "ecmwf_aifs025_single": 19.5},
        family_weights=(0.25, 0.45, 0.30),
        model_weights={"gfs_hrrr": 1.0, "ncep_nbm_conus": 1.0, "ecmwf_aifs025_single": 1.0},
        recent_bias_obs=hist,
        global_bias_obs=(),
        event_local_date=date(2026, 12, 3),
        decision_time=dec_t,
    )
    assert res_kdal_d2.debiased_hr_c is None
    assert res_kdal_d2.debiased_mean_c < 20.1  # Never pushed to 22-23C by HRRR bias on NBM!

    # Case 3 (KDAL D-1): gfs_hrrr arrives at 18.0C with true +1.5C bias -> debiased HRRR ~19.3C
    res_kdal_d1 = compute_debiased_per_model_details(
        mu_old3=19.5,
        shadow_extremes={"gfs_hrrr": 18.0, "ncep_nbm_conus": 21.5, "ecmwf_aifs025_single": 19.5},
        family_weights=(0.25, 0.45, 0.30),
        model_weights={"gfs_hrrr": 1.0, "ncep_nbm_conus": 1.0, "ecmwf_aifs025_single": 1.0},
        recent_bias_obs=hist,
        global_bias_obs=(),
        event_local_date=date(2026, 12, 3),
        decision_time=dec_t,
    )
    assert res_kdal_d1.debiased_hr_c is not None
    assert res_kdal_d1.debiased_hr_c == pytest.approx(19.0, abs=0.4)


def test_diurnal_censored_max_decouples_predawn_radiative_cooling_from_afternoon_peak() -> None:
    """Clear-sky pre-dawn cooling must NOT drag the afternoon HIGHEST peak down like stationary synoptic_share=0.45."""
    import math
    from weather_quant.probability.censored_max import simulate_censored_extreme

    tz = ZoneInfo("UTC")
    day_ts = [datetime(2026, 12, 3, h, 0, tzinfo=tz) for h in range(24)]
    prior_mean = [10.0 - 5.0 * math.cos(math.pi * (h - 5) / 10.0) for h in range(24)]
    prior_std = [1.5] * 24

    # Clear-sky radiative cooling: 03:00..05:00 METARs are -3.0C colder than NWP mean
    predawn_obs = [(day_ts[h], prior_mean[h] - 3.0) for h in (3, 4, 5)]

    res_old = simulate_censored_extreme(
        day_timestamps=day_ts,
        prior_mean_curve_c=prior_mean,
        prior_std_curve_c=prior_std,
        obs_points=predawn_obs,
        polarity=Polarity.HIGHEST,
        seed_key="diurnal-test",
        n_simulations=800,
        diurnal_decoupling=False,
    )
    res_new = simulate_censored_extreme(
        day_timestamps=day_ts,
        prior_mean_curve_c=prior_mean,
        prior_std_curve_c=prior_std,
        obs_points=predawn_obs,
        polarity=Polarity.HIGHEST,
        seed_key="diurnal-test",
        n_simulations=800,
        diurnal_decoupling=True,
    )

    # Index 9 in future_hours (06:00..23:00) corresponds to 15:00 peak (15 - 6 = 9)
    peak_idx_in_future = 15 - 6
    old_peak_drop = prior_mean[15] - res_old.conditional_future_mean_c[peak_idx_in_future]
    new_peak_drop = prior_mean[15] - res_new.conditional_future_mean_c[peak_idx_in_future]
    assert old_peak_drop > 1.0  # Legacy stationary kernel over-reacts to pre-dawn cooling
    assert new_peak_drop < 0.55  # Diurnal decoupling keeps afternoon peak near prior
    assert new_peak_drop < 0.45 * old_peak_drop

    # Meanwhile, midday warming (+2.0C at 11:00..12:00) MUST still strongly update the 15:00 peak!
    midday_obs = [(day_ts[h], prior_mean[h] + 2.0) for h in (11, 12)]
    res_midday = simulate_censored_extreme(
        day_timestamps=day_ts,
        prior_mean_curve_c=prior_mean,
        prior_std_curve_c=prior_std,
        obs_points=midday_obs,
        polarity=Polarity.HIGHEST,
        seed_key="diurnal-midday",
        n_simulations=800,
        diurnal_decoupling=True,
    )
    midday_peak_lift = res_midday.conditional_future_mean_c[15 - 13] - prior_mean[15]
    assert midday_peak_lift > 1.1


def test_fallback_scale_uses_raw_forecast_std_and_global_warmstart_dedupes(tmp_path) -> None:
    """Fallback Old3 scale must not divide Old3 error by narrow 3-family std, and global warmstart must dedupe (icao, date)."""
    import json
    from weather_quant.probability.engine import EnsembleProbabilityEngine
    from weather_quant.probability.student_t_emos import compute_ewma_t_mle_scale

    dec_t = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)
    # Old3 residual is 1.2C with true Old3 std=1.2C, while 3-family std was narrow 0.55C
    obs_list = [
        DailyBiasObservation(
            local_date=date(2026, 12, 4) - timedelta(days=k),
            forecast_extreme_c=10.0,
            observed_extreme_c=10.0 + (1.2 if k % 2 == 0 else -1.2),
            forecast_std_c=0.55,
            raw_forecast_extreme_c=10.0,
            raw_forecast_std_c=1.20,
            observed_at_utc=dec_t - timedelta(days=k),
            is_routine=True,
            station_icao="KDAL",
        )
        for k in range(1, 25)
    ]
    scale_raw = compute_ewma_t_mle_scale(
        recent_bias_obs=obs_list,
        global_bias_obs=(),
        station_bias_c=0.0,
        het_std_fallback_c=1.20,
        event_local_date=date(2026, 12, 4),
        decision_time=dec_t,
        nu=6.0,
        obs_field="raw_forecast_extreme_c",
    )
    # Without double-inflation, standardized residual |z|=1.0 -> scale stays ~1.0 (not >1.5!)
    assert 0.85 <= scale_raw <= 1.25

    # Warmstart global pool must deduplicate identical (station_icao, local_date)
    ws_path = tmp_path / "ws.json"
    ws_path.write_text(
        json.dumps(
            {
                "KDAL_HIGHEST": [
                    {
                        "local_date": "2026-11-24",
                        "forecast_extreme_c": 10.0,
                        "observed_extreme_c": 11.0,
                        "is_routine": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    eng = EnsembleProbabilityEngine(warmstart_bias_path=str(ws_path))
    live_global = [
        DailyBiasObservation(
            local_date=date(2026, 11, 24),
            forecast_extreme_c=10.0,
            observed_extreme_c=11.0,
            station_icao="KDAL",
        )
    ]
    _, merged_global = eng._merge_warmstart_bias(
        station_icao="KORD",
        polarity=Polarity.HIGHEST,
        recent_bias_obs=(),
        global_bias_obs=live_global,
    )
    assert len(merged_global) == 1


def test_per_model_debias_supports_independent_4th_mos_family_without_hrrr_bias_leak() -> None:
    """With 4-tuple family_weights (old3, hr, ai, mos), ncep_nbm_conus gets its own ~0C bias separate from HRRR's +1.5C bias."""
    from weather_quant.probability.student_t_emos import compute_debiased_per_model_details

    dec_t = datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc)
    hist = [
        DailyBiasObservation(
            local_date=date(2026, 12, 3) - timedelta(days=k),
            forecast_extreme_c=19.5,
            observed_extreme_c=19.5,
            old3_extreme_c=19.5,
            highres_extreme_c=18.0,
            ai_extreme_c=19.5,
            shadow_extremes_c={
                "gfs_hrrr": 18.0,        # +1.5C cold bias
                "ncep_nbm_conus": 19.5,  # 0.0C bias (already statistical MOS)
                "ecmwf_aifs025_single": 19.5,
            },
            observed_at_utc=dec_t - timedelta(days=k),
            is_routine=True,
        )
        for k in range(1, 20)
    ]

    # D-2 (no HRRR): NBM must remain ~21.5C (0C bias), NOT 23.0C!
    res_d2 = compute_debiased_per_model_details(
        mu_old3=20.0,
        shadow_extremes={"ncep_nbm_conus": 21.5, "ecmwf_aifs025_single": 19.5},
        family_weights=(0.20, 0.20, 0.30, 0.30),
        model_weights={"gfs_hrrr": 1.0, "ncep_nbm_conus": 1.0, "ecmwf_aifs025_single": 1.0},
        recent_bias_obs=hist,
        global_bias_obs=(),
        event_local_date=date(2026, 12, 3),
        decision_time=dec_t,
    )
    assert res_d2.debiased_hr_c is None
    assert res_d2.debiased_mos_c == pytest.approx(21.5, abs=0.05)

    # D-1 (HRRR arrives at 18.0C): HRRR debiases to ~19.1C while NBM stays 21.5C independently
    res_d1 = compute_debiased_per_model_details(
        mu_old3=19.5,
        shadow_extremes={"gfs_hrrr": 18.0, "ncep_nbm_conus": 21.5, "ecmwf_aifs025_single": 19.5},
        family_weights=(0.20, 0.20, 0.30, 0.30),
        model_weights={"gfs_hrrr": 1.0, "ncep_nbm_conus": 1.0, "ecmwf_aifs025_single": 1.0},
        recent_bias_obs=hist,
        global_bias_obs=(),
        event_local_date=date(2026, 12, 3),
        decision_time=dec_t,
    )
    assert res_d1.debiased_hr_c == pytest.approx(19.0, abs=0.35)
    assert res_d1.debiased_mos_c == pytest.approx(21.5, abs=0.05)


