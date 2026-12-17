"""Unit tests for Patch C (emos-phys-ai-v4.6.2c) ASIA_OTHER brain upgrades.

Verifies:
1. Shadow model selection routes the 3 new models strictly to ASIA_OTHER (0 EU/US leakage)
   and replaces dead kma_gdps with jma_msm on RK*/ZSPD/ZSQD/RCSS.
2. enable_asia_mosmix_anchor is strictly opt-in (v4.6.2b default=False unchanged).
3. enable_asia_new3_models is strictly opt-in, ASIA_OTHER-only, keeps dnwp_* weights
   clamped, and leaves EU/US and v4.6.2b bit-for-bit identical.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.domain.clock import VirtualClock
from weather_quant.feeds.shadow_models import ASIA_NEW3_MODELS, select_shadow_models_for_station
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.student_t_emos import (
    ASIA_ONLY_NEW3_MODELS,
    compute_external_mos_posterior,
)


def _make_station(icao: str, country: str, tz: str, lat: float, lon: float) -> Station:
    return Station(
        icao=icao,
        name=icao,
        city=icao,
        country=country,
        lat=lat,
        lon=lon,
        elevation_m=10.0,
        timezone=tz,
        unit="C" if country != "US" else "F",
    )


def _make_event_and_ensemble(
    station: Station,
    *,
    with_new3: bool,
    new3_temp_c: float = 24.0,
    base_temp_c: float = 20.0,
    mosmix_temp_c: float | None = None,
) -> tuple[WeatherEvent, EnsembleSnapshot]:
    local_d = date(2026, 12, 10)
    t0 = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    ts = [t0 + timedelta(hours=h) for h in range(48)]
    ts_iso = [t.isoformat() for t in ts]

    buckets = [
        Bucket(
            bucket_id=f"b-{i}",
            market_id=f"m-{i}",
            token_id=f"tok-{i}",
            label=f"{18 + i}C",
            lower_bound=float(18 + i) - 0.5,
            upper_bound=float(18 + i) + 0.5,
            unit="C",
        )
        for i in range(8)
    ]
    event = WeatherEvent(
        event_id=f"ev-{station.icao}",
        slug=f"ev-{station.icao.lower()}",
        title=f"Highest temp in {station.icao}",
        url=f"https://polymarket.com/event/ev-{station.icao.lower()}",
        station=station,
        local_date=local_d,
        polarity=Polarity.HIGHEST,
        buckets=buckets,
        discovered_at_utc=t0 - timedelta(hours=24),
    )

    highres_models: dict[str, dict[str, list[float]]] = {
        "ukmo_global_deterministic_10km": {"hourly_c": [base_temp_c] * 48},
        "ecmwf_aifs025_single": {"hourly_c": [base_temp_c] * 48},
    }
    if with_new3:
        for m in ASIA_ONLY_NEW3_MODELS:
            highres_models[m] = {"hourly_c": [new3_temp_c] * 48}

    meta: dict[str, object] = {
        "model_hourly_means_c": {
            "ecmwf_ifs025": [base_temp_c] * 48,
            "gfs_seamless": [base_temp_c] * 48,
            "icon_seamless": [base_temp_c] * 48,
        },
        "shadow_models": {
            "highres_timestamps_utc": ts_iso,
            "highres": highres_models,
        },
    }
    if mosmix_temp_c is not None:
        meta["mosmix_high_c"] = mosmix_temp_c

    ens = EnsembleSnapshot(
        event_id=event.event_id,
        station_icao=station.icao,
        fetched_at_utc=t0 - timedelta(hours=12),
        ingested_at_utc=t0 - timedelta(hours=12),
        hourly_timestamps_utc=ts,
        member_temps_c=[[base_temp_c + (i - 2) * 0.2] * 48 for i in range(5)],
        metadata=meta,
    )
    return event, ens


def test_select_shadow_models_routes_new3_strictly_to_asia_other() -> None:
    for icao, country, tz, lat, lon in [
        ("RJTT", "JP", "Asia/Tokyo", 35.55, 139.78),
        ("RKSI", "KR", "Asia/Seoul", 37.46, 126.44),
        ("ZSPD", "CN", "Asia/Shanghai", 31.14, 121.81),
        ("RCSS", "TW", "Asia/Taipei", 25.07, 121.55),
        ("OEJN", "SA", "Asia/Riyadh", 21.68, 39.16),
        ("CYYZ", "CA", "America/Toronto", 43.68, -79.63),
    ]:
        st = _make_station(icao, country, tz, lat, lon)
        _, hr_models, _ = select_shadow_models_for_station(st)
        for m in ASIA_NEW3_MODELS:
            assert m in hr_models, f"{icao} missing {m}"
        assert "kma_gdps" not in hr_models
        if icao in {"RJTT", "RKSI", "ZSPD", "RCSS"}:
            assert "jma_msm" in hr_models

    for icao, country, tz, lat, lon in [
        ("KMIA", "US", "America/New_York", 25.79, -80.29),
        ("EGLL", "GB", "Europe/London", 51.47, -0.45),
        ("LFPG", "FR", "Europe/Paris", 49.01, 2.55),
        ("EDDM", "DE", "Europe/Berlin", 48.35, 11.79),
    ]:
        st = _make_station(icao, country, tz, lat, lon)
        _, hr_models, _ = select_shadow_models_for_station(st)
        for m in ASIA_NEW3_MODELS:
            assert m not in hr_models, f"EU/US station {icao} must not fetch {m}"


def test_asia_mosmix_anchor_is_strictly_opt_in() -> None:
    st_asia = _make_station("RKSI", "KR", "Asia/Seoul", 37.46, 126.44)
    _, ens = _make_event_and_ensemble(st_asia, with_new3=False, base_temp_c=20.0, mosmix_temp_c=23.0)

    shift_off, _ = compute_external_mos_posterior(
        ensemble=ens,
        polarity=Polarity.HIGHEST,
        emos_mean_c=20.0,
        emos_std_c=1.0,
        mos_anchor_weight=0.35,
        region="ASIA_OTHER",
        use_v4_6_aligned_calibration=True,
        enable_asia_mosmix_anchor=False,
    )
    shift_on, _ = compute_external_mos_posterior(
        ensemble=ens,
        polarity=Polarity.HIGHEST,
        emos_mean_c=20.0,
        emos_std_c=1.0,
        mos_anchor_weight=0.35,
        region="ASIA_OTHER",
        use_v4_6_aligned_calibration=True,
        enable_asia_mosmix_anchor=True,
    )
    assert shift_off == 0.0
    assert shift_on > 0.2


def test_asia_new3_engine_gating_and_dnwp_clamp_preserved() -> None:
    base_cfg = {
        "distribution_mode": "student_t_cdf",
        "use_shadow_phys_ai": True,
        "use_per_model_debias": True,
        "use_v4_6_aligned_calibration": True,
        "regional_shadow_model_weights": {
            "ASIA_OTHER_HIGHEST": {
                "ukmo_global_deterministic_10km": 0.45,
                "ecmwf_aifs025_single": 0.35,
                "dnwp_national_local": 0.30,
                "dnwp_ecmwf_aifs": 0.30,
            },
            "US_HIGHEST": {
                "ukmo_global_deterministic_10km": 0.45,
                "ecmwf_aifs025_single": 0.35,
                "dnwp_hrrr": 0.30,
            },
        },
    }
    eng_b = EnsembleProbabilityEngine.from_model_config(base_cfg)
    eng_c = EnsembleProbabilityEngine.from_model_config(
        {
            **base_cfg,
            "enable_asia_mosmix_anchor": True,
            "enable_asia_new3_models": True,
        }
    )

    # dnwp_* stays clamped at 0.30 in both v4.6.2b and v4.6.2c
    w_asia_c = eng_c._model_weights_for_pool("ASIA_OTHER_HIGHEST")
    assert w_asia_c["dnwp_national_local"] == 0.30
    assert w_asia_c["dnwp_ecmwf_aifs"] == 0.30
    assert w_asia_c["dwd_aicon_global_native"] == 0.75
    assert w_asia_c["icon_global"] == 0.70
    assert w_asia_c["ecmwf_ifs"] == 0.55

    # US pool must not receive ASIA new3 weights
    w_us_c = eng_c._model_weights_for_pool("US_HIGHEST")
    for m in ASIA_ONLY_NEW3_MODELS:
        assert m not in w_us_c

    decision_time = datetime(2026, 12, 9, 18, 0, tzinfo=timezone.utc)

    clk = VirtualClock(decision_time)

    def _probs(snap):
        return [round(b.fair_probability, 8) for b in snap.buckets]

    # 1) v4.6.2b ignores new3 even on ASIA_OTHER (bit-for-bit backward compatible)
    st_asia = _make_station("RKSI", "KR", "Asia/Seoul", 37.46, 126.44)
    ev_a0, ens_a0 = _make_event_and_ensemble(st_asia, with_new3=False)
    ev_a1, ens_a1 = _make_event_and_ensemble(st_asia, with_new3=True, new3_temp_c=24.0)
    res_b0 = eng_b.compute_probabilities(station=st_asia, event=ev_a0, ensemble=ens_a0, clock=clk)
    res_b1 = eng_b.compute_probabilities(station=st_asia, event=ev_a1, ensemble=ens_a1, clock=clk)
    assert _probs(res_b0) == _probs(res_b1)

    # 2) v4.6.2c responds to new3 on ASIA_OTHER
    res_c0 = eng_c.compute_probabilities(station=st_asia, event=ev_a0, ensemble=ens_a0, clock=clk)
    res_c1 = eng_c.compute_probabilities(station=st_asia, event=ev_a1, ensemble=ens_a1, clock=clk)
    assert _probs(res_c1) != _probs(res_c0)

    # 3) v4.6.2c ignores new3 on US (0 regression)
    st_us = _make_station("KMIA", "US", "America/New_York", 25.79, -80.29)
    ev_u0, ens_u0 = _make_event_and_ensemble(st_us, with_new3=False)
    ev_u1, ens_u1 = _make_event_and_ensemble(st_us, with_new3=True, new3_temp_c=24.0)
    res_cu0 = eng_c.compute_probabilities(station=st_us, event=ev_u0, ensemble=ens_u0, clock=clk)
    res_cu1 = eng_c.compute_probabilities(station=st_us, event=ev_u1, ensemble=ens_u1, clock=clk)
    assert _probs(res_cu0) == _probs(res_cu1)


def test_verified_2km_regional_fixes_and_shadow_std_scaling() -> None:
    # 1) Verified 3/3-season 2km regional routing fixes
    _, efhk_hr, _ = select_shadow_models_for_station(_make_station("EFHK", "FI", "Europe/Helsinki", 60.32, 24.96))
    assert "metno_nordic" in efhk_hr and "dmi_harmonie_arome_europe" in efhk_hr

    _, eham_hr, _ = select_shadow_models_for_station(_make_station("EHAM", "NL", "Europe/Amsterdam", 52.31, 4.76))
    assert "ukmo_uk_deterministic_2km" in eham_hr and "dmi_harmonie_arome_europe" in eham_hr

    _, cyyz_hr, _ = select_shadow_models_for_station(_make_station("CYYZ", "CA", "America/Toronto", 43.68, -79.63))
    assert "gfs_hrrr" in cyyz_hr and "ncep_nbm_conus" in cyyz_hr

    # 2) shadow_std_scale_weight dynamically widens distribution on disagreement vs tight agreement
    st_eu = _make_station("EDDM", "DE", "Europe/Berlin", 48.35, 11.79)
    ev_calm, ens_calm = _make_event_and_ensemble(st_eu, with_new3=False, base_temp_c=20.0)
    ev_front, ens_front = _make_event_and_ensemble(st_eu, with_new3=False, base_temp_c=20.0)
    # Inject 3 agreeing vs 3 disagreeing shadow models (mean=20.0 in both!)
    ens_calm.metadata["shadow_models"]["highres"] = {
        "icon_d2": {"hourly_c": [20.0] * 48},
        "meteofrance_arome_france": {"hourly_c": [20.0] * 48},
        "ecmwf_aifs025_single": {"hourly_c": [20.0] * 48},
    }
    ens_front.metadata["shadow_models"]["highres"] = {
        "icon_d2": {"hourly_c": [18.0] * 48},
        "meteofrance_arome_france": {"hourly_c": [20.0] * 48},
        "ecmwf_aifs025_single": {"hourly_c": [22.0] * 48},
    }
    base_cfg = {
        "distribution_mode": "student_t_cdf",
        "student_t_df": 10.0,
        "use_shadow_phys_ai": True,
        "use_per_model_debias": True,
        "use_v4_6_aligned_calibration": True,
        "enable_asia_new3_models": True,
    }
    eng_static = EnsembleProbabilityEngine.from_model_config({**base_cfg, "shadow_std_scale_weight": 0.0})
    eng_dyn = EnsembleProbabilityEngine.from_model_config({**base_cfg, "shadow_std_scale_weight": 0.25})
    clk = VirtualClock(datetime(2026, 12, 9, 18, 0, tzinfo=timezone.utc))

    p_calm_stat = max(b.fair_probability for b in eng_static.compute_probabilities(station=st_eu, event=ev_calm, ensemble=ens_calm, clock=clk).buckets)
    p_calm_dyn = max(b.fair_probability for b in eng_dyn.compute_probabilities(station=st_eu, event=ev_calm, ensemble=ens_calm, clock=clk).buckets)
    p_front_stat = max(b.fair_probability for b in eng_static.compute_probabilities(station=st_eu, event=ev_front, ensemble=ens_front, clock=clk).buckets)
    p_front_dyn = max(b.fair_probability for b in eng_dyn.compute_probabilities(station=st_eu, event=ev_front, ensemble=ens_front, clock=clk).buckets)

    # Agreement -> sharper peak (higher max prob); Disagreement -> wider bell (lower max prob)
    assert p_calm_dyn > p_calm_stat
    assert p_front_dyn < p_front_stat
