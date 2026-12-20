"""Tests for 2026 shadow-collect-only models: routing, parsing, cloud parity, and bitwise v4.6.2b/c invariance."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from weather_quant.discovery.stations import get_station, list_stations
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.feeds.shadow_models import (
    SHADOW_COLLECT_GLOBAL_MODELS,
    SHADOW_COLLECT_ONLY_MODELS,
    _ICON_CH2_ICAOS,
    _ICON_D2_EPS_ICAOS,
    _UK_ICAOS,
    _extract_shadow_cloud_cover,
    parse_shadow_highres_payload,
    select_shadow_models_for_station,
)
from weather_quant.probability.engine import DailyBiasObservation, EnsembleProbabilityEngine
from weather_quant.probability.student_t_emos import extract_shadow_model_extremes_c


def test_select_shadow_models_adds_new_models_strictly_by_verified_domain() -> None:
    for st in list_stations():
        icao = st.icao
        _, hr_models, _ = select_shadow_models_for_station(st)
        assert len(hr_models) == len(set(hr_models)), f"duplicate models for {icao}: {hr_models}"

        # Legacy baseline models are never removed or replaced
        assert "ecmwf_aifs025_single" in hr_models
        assert "ncep_aigfs025" in hr_models
        if st.country == "US":
            assert "gfs_hrrr" in hr_models
        if icao in _UK_ICAOS:
            assert "ukmo_uk_deterministic_2km" in hr_models
            assert "icon_d2" in hr_models

        # All 4 global 2026 shadow-collect models present everywhere
        for m in SHADOW_COLLECT_GLOBAL_MODELS:
            assert m in hr_models, f"{icao} missing global shadow model {m}"

        # Regional ensemble means routed strictly to live-verified domains (zero HTTP 400 risk)
        assert ("dwd_icon_d2_eps_ensemble_mean" in hr_models) == (icao in _ICON_D2_EPS_ICAOS), icao
        assert ("meteoswiss_icon_ch2_ensemble_mean" in hr_models) == (icao in _ICON_CH2_ICAOS), icao
        assert ("ukmo_uk_ensemble_mean_2km" in hr_models) == (icao in _UK_ICAOS), icao

    # Explicit negative checks on out-of-domain stations that return HTTP 400 on Open-Meteo
    _, epwa_hr, _ = select_shadow_models_for_station(get_station("EPWA"))
    assert "dwd_icon_d2_eps_ensemble_mean" not in epwa_hr
    assert "meteoswiss_icon_ch2_ensemble_mean" not in epwa_hr
    assert "ukmo_uk_ensemble_mean_2km" not in epwa_hr

    _, eglc_hr, _ = select_shadow_models_for_station(get_station("EGLC"))
    assert "dwd_icon_d2_eps_ensemble_mean" in eglc_hr
    assert "ukmo_uk_ensemble_mean_2km" in eglc_hr
    assert "meteoswiss_icon_ch2_ensemble_mean" not in eglc_hr

    _, eddm_hr, _ = select_shadow_models_for_station(get_station("EDDM"))
    assert "dwd_icon_d2_eps_ensemble_mean" in eddm_hr
    assert "meteoswiss_icon_ch2_ensemble_mean" in eddm_hr
    assert "ukmo_uk_ensemble_mean_2km" not in eddm_hr


def test_parse_shadow_highres_and_cloud_cover_parity_with_new_models() -> None:
    times = ["2026-12-20T00:00", "2026-12-20T01:00", "2026-12-20T02:00"]
    base_payload: dict[str, Any] = {
        "hourly": {
            "time": times,
            "temperature_2m_icon_d2": [4.0, 5.0, 6.0],
            "temperature_2m_ecmwf_aifs025_single": [4.5, 5.5, 6.5],
            "cloud_cover_icon_d2": [20.0, 40.0, 60.0],
            "cloud_cover_ecmwf_aifs025_single": [40.0, 60.0, 80.0],
        }
    }
    extended_payload: dict[str, Any] = {
        "hourly": {
            **base_payload["hourly"],
            "temperature_2m_dwd_aicon_global_native": [5.1, 6.1, 7.1],
            "temperature_2m_google_weathernext2_ensemble_mean": [3.2, 4.2, 5.2],
            "temperature_2m_google_weathernext3_ensemble_mean": [3.8, 4.8, 5.8],
            "temperature_2m_ecmwf_aifs025_ensemble_mean": [4.6, 5.6, 6.6],
            "temperature_2m_dwd_icon_d2_eps_ensemble_mean": [4.3, 5.3, 6.3],
            "temperature_2m_meteoswiss_icon_ch2_ensemble_mean": [4.4, 5.4, 6.4],
            "temperature_2m_ukmo_uk_ensemble_mean_2km": [4.7, 5.7, 6.7],
            # Extreme cloud covers on new shadow-collect-only models must NOT perturb baseline cloud_cover
            "cloud_cover_dwd_aicon_global_native": [0.0, 0.0, 0.0],
            "cloud_cover_google_weathernext2_ensemble_mean": [100.0, 100.0, 100.0],
            "cloud_cover_google_weathernext3_ensemble_mean": [100.0, 100.0, 100.0],
            "cloud_cover_ecmwf_aifs025_ensemble_mean": [100.0, 100.0, 100.0],
            "cloud_cover_dwd_icon_d2_eps_ensemble_mean": [100.0, 100.0, 100.0],
            "cloud_cover_meteoswiss_icon_ch2_ensemble_mean": [100.0, 100.0, 100.0],
            "cloud_cover_ukmo_uk_ensemble_mean_2km": [100.0, 100.0, 100.0],
        }
    }
    requested = (
        "icon_d2",
        "ecmwf_aifs025_single",
        *sorted(SHADOW_COLLECT_ONLY_MODELS),
    )
    ts_base, hr_base = parse_shadow_highres_payload(base_payload, ("icon_d2", "ecmwf_aifs025_single"), "Europe/Berlin")
    ts_ext, hr_ext = parse_shadow_highres_payload(extended_payload, requested, "Europe/Berlin")

    assert ts_ext == ts_base
    for m in SHADOW_COLLECT_ONLY_MODELS:
        assert m in hr_ext, f"parser missed {m}"
        assert len(hr_ext[m]["hourly_c"]) == 3
    assert hr_ext["icon_d2"] == hr_base["icon_d2"]
    assert hr_ext["ecmwf_aifs025_single"] == hr_base["ecmwf_aifs025_single"]

    cloud_base = _extract_shadow_cloud_cover(base_payload, ts_base)
    cloud_ext = _extract_shadow_cloud_cover(extended_payload, ts_ext)
    assert cloud_ext == cloud_base == [30.0, 50.0, 70.0]


def _make_event_and_ensemble(
    station: Station,
    *,
    include_new_shadow: bool,
    include_asia_new3_baseline: bool = False,
    extreme_new_temp_c: float = 42.0,
) -> tuple[WeatherEvent, EnsembleSnapshot, list[DailyBiasObservation]]:
    local_day = date(2026, 12, 20)
    start_utc = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    timestamps = [start_utc + timedelta(hours=h) for h in range(48)]
    ts_iso = [ts.isoformat() for ts in timestamps]
    base_curve = [10.0 + 3.0 * ((h % 24) / 23.0) for h in range(48)]
    members = [[v + (i - 10) * 0.15 for v in base_curve] for i in range(21)]

    hr_map: dict[str, dict[str, Any]] = {
        "ecmwf_aifs025_single": {"hourly_c": [v + 0.1 for v in base_curve]},
        "ncep_aigfs025": {"hourly_c": [v - 0.1 for v in base_curve]},
        "gfs_hrrr": {
            "hourly_c": [v + 0.2 for v in base_curve],
            "minutely_15_daily_max_c": {local_day.isoformat(): 13.4},
        },
        "ncep_nbm_conus": {"hourly_c": [v + 0.05 for v in base_curve]},
        "icon_d2": {"hourly_c": [v + 0.15 for v in base_curve]},
        "icon_eu": {"hourly_c": [v + 0.05 for v in base_curve]},
        "ukmo_uk_deterministic_2km": {"hourly_c": [v - 0.05 for v in base_curve]},
        "jma_msm": {"hourly_c": [v + 0.1 for v in base_curve]},
        "kma_gdps": {"hourly_c": [v - 0.1 for v in base_curve]},
    }
    if include_asia_new3_baseline:
        hr_map["dwd_aicon_global_native"] = {"hourly_c": [v + 0.3 for v in base_curve]}
        hr_map["icon_global"] = {"hourly_c": [v + 0.2 for v in base_curve]}
        hr_map["ecmwf_ifs"] = {"hourly_c": [v - 0.2 for v in base_curve]}

    if include_new_shadow:
        for m in SHADOW_COLLECT_ONLY_MODELS:
            if include_asia_new3_baseline and m == "dwd_aicon_global_native":
                continue
            hr_map[m] = {
                "hourly_c": [extreme_new_temp_c] * 48,
                "minutely_15_daily_max_c": {local_day.isoformat(): extreme_new_temp_c + 0.7},
            }

    ensemble = EnsembleSnapshot(
        event_id=f"evt-{station.icao}",
        station_icao=station.icao,
        fetched_at_utc=datetime(2026, 12, 19, 18, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 19, 18, 5, tzinfo=timezone.utc),
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=len(members),
        hourly_timestamps_utc=timestamps,
        member_temps_c=members,
        metadata={
            "model_hourly_means_c": {
                "ecmwf_ifs025": [v + 0.1 for v in base_curve],
                "gfs_seamless": [v - 0.1 for v in base_curve],
                "icon_seamless": list(base_curve),
            },
            "cloud_cover": [50.0] * 48,
            "cloud_cover_timestamps_utc": ts_iso,
            "shadow_models": {
                "fetched_at_utc": datetime(2026, 12, 19, 18, 0, tzinfo=timezone.utc).isoformat(),
                "highres_timestamps_utc": ts_iso,
                "highres": hr_map,
                "ensemble_timestamps_utc": [],
                "ensembles": {},
            },
        },
    )

    buckets = [
        Bucket(bucket_id="b0", market_id="m0", token_id="t0", label="10C or below", lower_bound=None, upper_bound=10.5, unit="C"),
        Bucket(bucket_id="b1", market_id="m1", token_id="t1", label="11C", lower_bound=10.5, upper_bound=11.5, unit="C"),
        Bucket(bucket_id="b2", market_id="m2", token_id="t2", label="12C", lower_bound=11.5, upper_bound=12.5, unit="C"),
        Bucket(bucket_id="b3", market_id="m3", token_id="t3", label="13C", lower_bound=12.5, upper_bound=13.5, unit="C"),
        Bucket(bucket_id="b4", market_id="m4", token_id="t4", label="14C or above", lower_bound=13.5, upper_bound=None, unit="C"),
    ]
    event = WeatherEvent(
        event_id=f"evt-{station.icao}",
        slug=f"highest-temp-{station.icao.lower()}",
        title=f"Highest temperature {station.city}",
        url=f"https://polymarket.com/event/highest-temp-{station.icao.lower()}",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        unit="C",
        buckets=buckets,
        discovered_at_utc=start_utc - timedelta(hours=24),
    )

    bias_obs = [
        DailyBiasObservation(
            station_icao=station.icao,
            local_date=local_day - timedelta(days=d),
            polarity=Polarity.HIGHEST,
            forecast_extreme_c=13.0,
            observed_extreme_c=13.2,
            resolved_at_utc=datetime(2026, 12, 19, 0, 0, tzinfo=timezone.utc) - timedelta(days=d - 1),
            raw_forecast_extreme_c=13.0,
            old3_extreme_c=13.0,
            highres_extreme_c=13.1,
            ai_extreme_c=12.9,
            shadow_extremes_c={
                "ecmwf_aifs025_single": 13.0,
                "ncep_aigfs025": 12.9,
                "gfs_hrrr": 13.1,
                "icon_d2": 13.1,
                "ukmo_uk_deterministic_2km": 13.0,
                "dwd_aicon_global_native": 13.0,
                "google_weathernext2_ensemble_mean": 11.8,
                "ecmwf_aifs025_ensemble_mean": 13.0,
                "dwd_icon_d2_eps_ensemble_mean": 13.0,
                "ukmo_uk_ensemble_mean_2km": 13.0,
                "meteoswiss_icon_ch2_ensemble_mean": 13.0,
            },
        )
        for d in range(1, 10)
    ]
    return event, ensemble, bias_obs


def _v4_6_2_base_config(*, enable_asia_new3: bool = False, enable_v4_6_3: bool = False) -> dict[str, Any]:
    return {
        "distribution_mode": "student_t_cdf",
        "student_t_df": 6.0,
        "use_regional_nwp_weights": True,
        "use_shadow_phys_ai": True,
        "use_intraday_nowcast": True,
        "use_family_variance": True,
        "use_per_family_debias": True,
        "use_per_model_debias": True,
        "use_v4_4_calibration": True,
        "use_v4_6_aligned_calibration": True,
        "use_horizon_sigma_scaling": True,
        "use_horizon_family_weights": True,
        "use_censored_max": True,
        "use_v4_1_censored_max": True,
        "use_diurnal_censored_max": True,
        "use_log_opinion_nowcast_blend": True,
        "include_icon_eu_in_eu_highres": True,
        "align_cloud_cover_to_day": True,
        "enable_asia_new3_models": enable_asia_new3,
        "enable_v4_6_3_shadow_models": enable_v4_6_3,
    }


def test_v4_6_2b_and_v4_6_2c_bitwise_parity_premarket_and_intraday_with_new_shadow_models() -> None:
    """Bitwise parity guarantee: extreme values in 2026 shadow-collect models have ZERO effect on v4.6.2b & v4.6.2c."""
    for icao, asia_new3 in [("KLGA", False), ("EDDM", False), ("EGLC", False), ("RKSI", False), ("KLGA", True), ("EDDM", True), ("RKSI", True)]:
        st = get_station(icao)
        assert st is not None
        engine = EnsembleProbabilityEngine.from_model_config(
            _v4_6_2_base_config(enable_asia_new3=asia_new3, enable_v4_6_3=False)
        )
        is_asia = icao == "RKSI"
        ev_base, ens_base, bias_obs = _make_event_and_ensemble(
            st, include_new_shadow=False, include_asia_new3_baseline=(asia_new3 and is_asia)
        )
        ev_ext, ens_ext, _ = _make_event_and_ensemble(
            st, include_new_shadow=True, include_asia_new3_baseline=(asia_new3 and is_asia), extreme_new_temp_c=45.0
        )

        # 1. Premarket parity
        pre_clk = VirtualClock(datetime(2026, 12, 19, 20, 0, tzinfo=timezone.utc))
        snap_base = engine.compute_probabilities(
            station=st,
            event=ev_base,
            ensemble=ens_base,
            recent_bias_obs=bias_obs,
            global_bias_obs=bias_obs,
            clock=pre_clk,
        )
        snap_ext = engine.compute_probabilities(
            station=st,
            event=ev_ext,
            ensemble=ens_ext,
            recent_bias_obs=bias_obs,
            global_bias_obs=bias_obs,
            clock=pre_clk,
        )
        assert [b.fair_probability for b in snap_ext.buckets] == [
            b.fair_probability for b in snap_base.buckets
        ], f"Premarket parity broke for {icao} (asia_new3={asia_new3})"

        # 2. Intraday parity (with live Routine METAR observations)
        intra_clk = VirtualClock(datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc))
        metars = [
            MetarObservation(
                station_icao=icao,
                observed_at_utc=datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc),
                ingested_at_utc=datetime(2026, 12, 20, 10, 2, tzinfo=timezone.utc),
                raw_report=f"METAR {icao} 201000Z 00000KT 9999 FEW040 11/05 Q1015",
                report_type="METAR",
                temp_c=11.2,
                whole_temp_c=11,
                is_routine=True,
                cloud_cover_oktas=2,
            ),
            MetarObservation(
                station_icao=icao,
                observed_at_utc=datetime(2026, 12, 20, 11, 0, tzinfo=timezone.utc),
                ingested_at_utc=datetime(2026, 12, 20, 11, 2, tzinfo=timezone.utc),
                raw_report=f"METAR {icao} 201100Z 00000KT 9999 SCT040 12/05 Q1015",
                report_type="METAR",
                temp_c=12.1,
                whole_temp_c=12,
                is_routine=True,
                cloud_cover_oktas=4,
            ),
        ]
        intra_base = engine.compute_probabilities(
            station=st,
            event=ev_base,
            ensemble=ens_base,
            intraday_metars=metars,
            recent_bias_obs=bias_obs,
            global_bias_obs=bias_obs,
            clock=intra_clk,
        )
        intra_ext = engine.compute_probabilities(
            station=st,
            event=ev_ext,
            ensemble=ens_ext,
            intraday_metars=metars,
            recent_bias_obs=bias_obs,
            global_bias_obs=bias_obs,
            clock=intra_clk,
        )
        assert [b.fair_probability for b in intra_ext.buckets] == [
            b.fair_probability for b in intra_base.buckets
        ], f"Intraday parity broke for {icao} (asia_new3={asia_new3})"

        # 3. Verify shadow_extremes_c extraction (used for DailyBiasObservation collection) captures all new models
        captured = extract_shadow_model_extremes_c(
            ensemble=ens_ext,
            local_date=ev_ext.local_date,
            station_timezone=st.timezone,
            polarity=Polarity.HIGHEST,
        )
        for m in SHADOW_COLLECT_ONLY_MODELS:
            assert m in captured, f"{m} must be captured for daily bias accumulation"


def test_opt_in_v4_6_3_flag_activates_new_models_and_keeps_wn3_collect_only() -> None:
    st = get_station("EDDM")
    assert st is not None
    ev_base, ens_base, bias_obs = _make_event_and_ensemble(st, include_new_shadow=False)
    ev_ext, ens_ext, _ = _make_event_and_ensemble(st, include_new_shadow=True, extreme_new_temp_c=17.0)

    eng_off = EnsembleProbabilityEngine.from_model_config(_v4_6_2_base_config(enable_v4_6_3=False))
    eng_on = EnsembleProbabilityEngine.from_model_config(_v4_6_2_base_config(enable_v4_6_3=True))
    pre_clk = VirtualClock(datetime(2026, 12, 19, 20, 0, tzinfo=timezone.utc))

    snap_off = eng_off.compute_probabilities(
        station=st, event=ev_ext, ensemble=ens_ext, recent_bias_obs=bias_obs, global_bias_obs=bias_obs, clock=pre_clk
    )
    snap_on = eng_on.compute_probabilities(
        station=st, event=ev_ext, ensemble=ens_ext, recent_bias_obs=bias_obs, global_bias_obs=bias_obs, clock=pre_clk
    )
    snap_base_on = eng_on.compute_probabilities(
        station=st, event=ev_base, ensemble=ens_base, recent_bias_obs=bias_obs, global_bias_obs=bias_obs, clock=pre_clk
    )
    assert [b.fair_probability for b in snap_off.buckets] == [b.fair_probability for b in snap_base_on.buckets]
    assert [b.fair_probability for b in snap_on.buckets] != [b.fair_probability for b in snap_off.buckets]
    # google_weathernext3_ensemble_mean stays excluded even with enable_v4_6_3_shadow_models=True
    assert "google_weathernext3_ensemble_mean" in (eng_on._excluded_shadow_models("EU") or set())
