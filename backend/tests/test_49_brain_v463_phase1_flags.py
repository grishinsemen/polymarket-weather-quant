"""Unit, temporal-integrity, and bitwise-parity tests for Brain v4.6.3 Phase 1 opt-in flags."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    ModelVersionRecord,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.probability.engine import DailyBiasObservation, EnsembleProbabilityEngine
from weather_quant.probability.student_t_emos import (
    compute_adaweather_model_weights,
    compute_dtr_kalman_adjustment_c,
    compute_external_mos_posterior,
    compute_weighted_nwp_mean_and_var,
    extract_shadow_model_extremes_c,
    phase0_drop1_models_for,
    region5_of_station,
)
from weather_quant.replay.fast_store import InMemoryReplayStore
from weather_quant.strategy.engine import (
    R_STALE_CYCLE_CENTER_GAP,
    StrategyEngine,
    v6_5_0_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _station(icao: str, country: str, tz: str) -> Station:
    return Station(
        icao=icao,
        name=icao,
        city=icao,
        country=country,
        lat=40.0,
        lon=0.0,
        elevation_m=50.0,
        timezone=tz,
    )


def _make_event(
    station: Station,
    local_day: date,
    polarity: Polarity = Polarity.HIGHEST,
    unit: str = "C",
) -> WeatherEvent:
    temps = [8, 9, 10, 11, 12, 13, 14]
    buckets: list[Bucket] = []
    for idx, t in enumerate(temps):
        lo = None if idx == 0 else float(t)
        hi = None if idx == len(temps) - 1 else float(t)
        buckets.append(
            Bucket(
                bucket_id=f"ev-b{idx}",
                market_id=f"ev-m{idx}",
                label=f"{t}°{unit}",
                token_id=f"ev-yes-{idx}",
                no_token_id=f"ev-no-{idx}",
                lower_bound=lo,
                upper_bound=hi,
                unit=unit,  # type: ignore[arg-type]
                outcome_index=idx,
            )
        )
    return WeatherEvent(
        event_id=f"ev-{station.icao}-{local_day.isoformat()}-{polarity.value}",
        slug="test-ev",
        title="Test Event",
        url="https://polymarket.com/event/test",
        station=station,
        local_date=local_day,
        polarity=polarity,
        unit=unit,  # type: ignore[arg-type]
        remark_tenths_enabled=False,
        buckets=buckets,
        neg_risk=True,
        fees_enabled=False,
        active=True,
        discovered_at_utc=datetime(local_day.year, local_day.month, local_day.day, tzinfo=timezone.utc)
        - timedelta(days=1),
    )


def _make_ensemble(
    event: WeatherEvent,
    *,
    ecmwf_peak: float = 12.0,
    gfs_peak: float = 16.0,
    icon_peak: float = 11.0,
    metadata_extra: dict | None = None,
) -> EnsembleSnapshot:
    base = datetime(event.local_date.year, event.local_date.month, event.local_date.day, 0, 0, tzinfo=timezone.utc)
    hours = [base + timedelta(hours=h) for h in range(24)]
    ts_iso = [h.isoformat() for h in hours]

    def _curve(peak: float) -> list[float]:
        return [round(peak - 4.0 + 4.0 * (1.0 - abs((h - 14) / 14.0)), 3) for h in range(24)]

    c_e = _curve(ecmwf_peak)
    c_g = _curve(gfs_peak)
    c_i = _curve(icon_peak)
    members = [c_e, c_g, c_i, [v + 0.3 for v in c_e], [v - 0.3 for v in c_i]]
    meta = {
        "model_hourly_means_c": {
            "ecmwf_ifs025": c_e,
            "gfs_seamless": c_g,
            "icon_seamless": c_i,
        },
        "shadow_models": {
            "highres_timestamps_utc": ts_iso,
            "highres": {
                "ecmwf_aifs025_single": {"hourly_c": _curve(11.5)},
                "ncep_aigfs025": {"hourly_c": _curve(15.5)},
                "dwd_aicon_global_native": {"hourly_c": _curve(11.2)},
                "icon_global": {"hourly_c": _curve(14.0)},
                "ecmwf_ifs": {"hourly_c": _curve(14.2)},
                "jma_gsm": {"hourly_c": _curve(8.0)},
                "meteofrance_arpege_world": {"hourly_c": _curve(14.8)},
                "ncep_nbm_conus": {"hourly_c": _curve(13.0)},
            },
            "ensemble_timestamps_utc": ts_iso,
            "ensembles": {
                "ecmwf_aifs025": {"hourly_mean_c": _curve(11.6), "member_count": 51},
                "ncep_aigefs025": {"hourly_mean_c": _curve(10.8), "member_count": 31},
            },
        },
    }
    if metadata_extra:
        meta.update(metadata_extra)
    ing = base - timedelta(hours=6)
    return EnsembleSnapshot(
        event_id=event.event_id,
        station_icao=event.station.icao,
        fetched_at_utc=ing,
        ingested_at_utc=ing,
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=len(members),
        hourly_timestamps_utc=hours,
        member_temps_c=members,
        metadata=meta,
    )


def test_gfs_mu_only_preserves_im_var_old3() -> None:
    st = _station("KLGA", "US", "UTC")
    ev = _make_event(st, date(2026, 12, 10), Polarity.HIGHEST)
    ens = _make_ensemble(ev, ecmwf_peak=12.0, gfs_peak=18.0, icon_peak=10.0)
    day_idx = list(range(24))
    raw_ext = [max(tr) for tr in ens.member_temps_c]

    mu_full, var_full, _ = compute_weighted_nwp_mean_and_var(
        ensemble=ens,
        day_indices=day_idx,
        polarity=Polarity.HIGHEST,
        raw_extremes_c=raw_ext,
        weights=(0.2, 0.3, 0.5),
        drop_gfs_mu_only=False,
    )
    mu_nogfs, var_nogfs, _ = compute_weighted_nwp_mean_and_var(
        ensemble=ens,
        day_indices=day_idx,
        polarity=Polarity.HIGHEST,
        raw_extremes_c=raw_ext,
        weights=(0.2, 0.3, 0.5),
        drop_gfs_mu_only=True,
    )
    # GFS removed from mu -> mu drops significantly from 18C pull
    assert mu_nogfs < mu_full - 1.5
    assert abs(mu_nogfs - (0.2 * 12.0 + 0.5 * 10.0) / 0.7) < 1e-6
    # im_var_old3 MUST remain bit-identical so sigma does not collapse!
    assert var_nogfs == pytest.approx(var_full, abs=1e-12)


def test_phase0_drop1_rules_and_asia_aicon_only_and_aigefs_slot() -> None:
    st_eu = _station("EDDM", "DE", "UTC")
    st_south = _station("SAEZ", "AR", "UTC")
    st_asia = _station("RJTT", "JP", "UTC")
    st_us = _station("KLGA", "US", "UTC")

    assert region5_of_station(st_eu) == "EU"
    assert region5_of_station(st_south) == "SOUTH/OTHER"
    assert region5_of_station(st_asia) == "ASIA/COASTAL"
    assert region5_of_station(st_us) == "US"

    eu_hi_drops, eu_hi_gfs = phase0_drop1_models_for(st_eu, Polarity.HIGHEST)
    assert "ncep_aigfs025" in eu_hi_drops and not eu_hi_gfs

    south_hi_drops, _ = phase0_drop1_models_for(st_south, Polarity.HIGHEST)
    assert "meteofrance_arpege_world" in south_hi_drops
    assert "ncep_aigfs025" not in south_hi_drops  # kept in SOUTH/OTHER HIGHEST

    asia_lo_drops, asia_lo_gfs = phase0_drop1_models_for(st_asia, Polarity.LOWEST)
    assert {"ncep_aigfs025", "jma_gsm", "meteofrance_arpege_world"} <= asia_lo_drops
    assert asia_lo_gfs is True

    # Pure AICON in ASIA_OTHER excludes clones icon_global / ecmwf_ifs
    eng_aicon = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        use_shadow_phys_ai=True,
        enable_asia_aicon_only=True,
    )
    excl_asia = eng_aicon._excluded_shadow_models("ASIA_OTHER", station=st_asia, polarity=Polarity.HIGHEST)
    assert excl_asia is not None
    assert "dwd_aicon_global_native" not in excl_asia
    assert "icon_global" in excl_asia and "ecmwf_ifs" in excl_asia

    # ncep_aigefs025 clean slot + conditional ncep_nbm_conus drop when dnwp_nbm present
    ev_us = _make_event(st_us, date(2026, 12, 10), Polarity.HIGHEST)
    base = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    ts_iso = [(base + timedelta(hours=h)).isoformat() for h in range(24)]
    ens_us = _make_ensemble(
        ev_us,
        metadata_extra={
            "direct_nwp": {
                "nbm_direct_hourly": {
                    "hourly_timestamps_utc": ts_iso,
                    "hourly_c": [12.0] * 24,
                }
            }
        },
    )
    ext_base = extract_shadow_model_extremes_c(
        ens_us,
        ev_us.local_date,
        "UTC",
        Polarity.HIGHEST,
        use_v4_6_aligned_calibration=True,
        use_clean_direct_nwp_slots=True,
        enable_ncep_aigefs025_slot=False,
        drop_nbm_when_dnwp_present=False,
    )
    assert "ncep_aigefs025" not in ext_base
    assert "ncep_nbm_conus" in ext_base and "dnwp_nbm" in ext_base

    ext_opt = extract_shadow_model_extremes_c(
        ens_us,
        ev_us.local_date,
        "UTC",
        Polarity.HIGHEST,
        use_v4_6_aligned_calibration=True,
        use_clean_direct_nwp_slots=True,
        enable_ncep_aigefs025_slot=True,
        drop_nbm_when_dnwp_present=True,
    )
    assert "ncep_aigefs025" in ext_opt
    assert "ncep_nbm_conus" not in ext_opt
    assert "dnwp_nbm" in ext_opt


def test_bitwise_parity_v462b_when_all_phase1_flags_false() -> None:
    st = _station("EDDM", "DE", "UTC")
    ev = _make_event(st, date(2026, 12, 10), Polarity.HIGHEST)
    ens = _make_ensemble(ev)
    cfg = {
        "distribution_mode": "student_t_cdf",
        "student_t_df": 6.0,
        "bias_half_life_days": 8.0,
        "use_regional_nwp_weights": True,
        "use_shadow_phys_ai": True,
        "use_family_variance": True,
        "use_per_model_debias": True,
        "use_v4_6_aligned_calibration": True,
        "use_clean_direct_nwp_slots": True,
        "use_lamp_taf_anchors": True,
    }
    eng_default = EnsembleProbabilityEngine.from_model_config(cfg)
    eng_explicit_false = EnsembleProbabilityEngine.from_model_config(
        {
            **cfg,
            "enable_phase0_drop1_cleanup": False,
            "enable_asia_aicon_only": False,
            "enable_ncep_aigefs025_slot": False,
            "enable_layer0_warmstart": False,
            "enable_intl_taf_anchor": False,
            "enable_dtr_kalman_bias": False,
            "enable_adaweather_online_weights": False,
        }
    )
    clk = VirtualClock(datetime(2026, 12, 9, 23, 0, tzinfo=timezone.utc))
    s1 = eng_default.compute_probabilities(st, ev, ens, clock=clk, model_version="v4.6.2b")
    s2 = eng_explicit_false.compute_probabilities(st, ev, ens, clock=clk, model_version="v4.6.2b")
    assert [b.fair_probability for b in s1.buckets] == [b.fair_probability for b in s2.buckets]


def test_layer0_warmstart_parquet_is_strictly_causal(tmp_path: Path) -> None:
    """Warmstart backfills ONLY the 4 new 2026 slots strictly causally and NEVER adds legacy slots even on <14d NEW-15."""
    pq_path = tmp_path / "warmstart.parquet"
    rows = []
    # 10 past days with +2.0C warm bias (actual = forecast + 2.0) on BOTH legacy & new 2026 slot (AICON)
    for d_off in range(2, 12):
        ld = (date(2026, 12, 15) - timedelta(days=d_off)).isoformat()
        for m, fc in (
            ("ecmwf_ifs025", 10.0),
            ("gfs_seamless", 10.0),
            ("icon_seamless", 10.0),
            ("ncep_aigfs025", 10.0),
            ("dwd_aicon_global_native", 10.0),
        ):
            rows.append(
                {
                    "station_icao": "WMKK",
                    "region3": "ASIA_OTHER",
                    "region5": "ASIA/COASTAL",
                    "timezone": "UTC",
                    "local_date": ld,
                    "polarity": "HIGHEST",
                    "model": m,
                    "forecast_c": fc,
                    "actual_c": 12.0,
                }
            )
    # Poison future date (= event date) that MUST be ignored
    for m in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless", "dwd_aicon_global_native"):
        rows.append(
            {
                "station_icao": "WMKK",
                "region3": "ASIA_OTHER",
                "region5": "ASIA/COASTAL",
                "timezone": "UTC",
                "local_date": "2026-12-15",
                "polarity": "HIGHEST",
                "model": m,
                "forecast_c": 10.0,
                "actual_c": -30.0,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), pq_path)

    st = _station("WMKK", "MY", "UTC")
    ev = _make_event(st, date(2026, 12, 15), Polarity.HIGHEST)
    base = datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc)
    ts_iso = [(base + timedelta(hours=h)).isoformat() for h in range(24)]
    ens = _make_ensemble(
        ev,
        ecmwf_peak=10.0,
        gfs_peak=10.0,
        icon_peak=10.0,
        metadata_extra={
            "shadow_models": {
                "highres_timestamps_utc": ts_iso,
                "highres": {
                    "ecmwf_aifs025_single": {"hourly_c": [10.0] * 24},
                    "dwd_aicon_global_native": {"hourly_c": [10.0] * 24},
                },
            }
        },
    )
    # Only 5 live days (<14d NEW-15 cold-start) with 0.0C bias on old3 and NO aicon / ncep_aigfs025 in shadow_extremes_c
    live_5d = [
        DailyBiasObservation(
            local_date=date(2026, 12, 15) - timedelta(days=d_off),
            station_icao="WMKK",
            forecast_extreme_c=10.0,
            raw_forecast_extreme_c=10.0,
            observed_extreme_c=12.0,
            old3_extreme_c=12.0,  # 0.0C live bias on old3
            shadow_extremes_c={"ecmwf_aifs025_single": 12.0},
            observed_at_utc=datetime(2026, 12, 15 - d_off, 23, 59, 59, tzinfo=timezone.utc),
            is_routine=True,
        )
        for d_off in range(2, 7)
    ]
    eng = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
        use_per_model_debias=True,
        use_v4_6_aligned_calibration=True,
        bias_half_life_days=8.0,
        enable_phase2_d0_allowlist=True,
        enable_layer0_warmstart=True,
        layer0_warmstart_parquet_path=str(pq_path),
    )
    dec_t = datetime(2026, 12, 14, 23, 0, tzinfo=timezone.utc)
    merged_st, _ = eng._merge_warmstart_bias(
        station_icao="WMKK",
        polarity=Polarity.HIGHEST,
        recent_bias_obs=live_5d,
        global_bias_obs=tuple(live_5d),
        decision_time=dec_t,
    )
    # Even on <14d NEW-15: zero extra previous-runs-api dates added, zero legacy slots touched, AICON backfilled!
    assert len(merged_st) == len(live_5d)
    assert all("dwd_aicon_global_native" in (o.shadow_extremes_c or {}) for o in merged_st)
    assert all("ncep_aigfs025" not in (o.shadow_extremes_c or {}) for o in merged_st)

    l2 = eng.evaluate_premarket_layer2(
        station=st,
        event=ev,
        ensemble=ens,
        day_indices=list(range(24)),
        day_trajectories=ens.member_temps_c,
        raw_extremes_c=[max(tr) for tr in ens.member_temps_c],
        recent_bias_obs=live_5d,
        global_bias_obs=tuple(live_5d),
        decision_time=dec_t,
        strict_temporal=True,
    )
    # AICON receives causal +2.0C warmstart bias while old3 stays untouched at 0.0C; future -30C poison excluded
    assert l2.old3_bias_c == pytest.approx(0.0, abs=1e-6)
    assert l2.model_biases_c is not None and l2.model_biases_c["dwd_aicon_global_native"] > 0.8


def test_intl_taf_anchor_bans_eu_highest_and_applies_to_other_intl_and_lowest() -> None:
    st_eu = _station("EDDM", "DE", "UTC")
    st_intl = _station("RJTT", "JP", "UTC")
    ev_eu = _make_event(st_eu, date(2026, 12, 10), Polarity.HIGHEST)
    ev_intl = _make_event(st_intl, date(2026, 12, 10), Polarity.HIGHEST)
    ev_eu_lo = _make_event(st_eu, date(2026, 12, 10), Polarity.LOWEST)

    taf_meta = {
        "mos_anchors_by_date": {
            "2026-12-10": {
                "taf_high_c": 15.0,
                "taf_low_c": 4.0,
            }
        }
    }
    ens_eu = _make_ensemble(ev_eu, metadata_extra=taf_meta)
    ens_intl = _make_ensemble(ev_intl, metadata_extra=taf_meta)

    shift_eu_hi, _ = compute_external_mos_posterior(
        ensemble=ens_eu,
        polarity=Polarity.HIGHEST,
        emos_mean_c=11.0,
        emos_std_c=1.0,
        mos_anchor_weight=0.28,
        local_date=date(2026, 12, 10),
        region="EU",
        use_v4_6_aligned_calibration=True,
        enable_intl_taf_anchor=True,
        taf_bias_c=0.0,
    )
    assert shift_eu_hi == 0.0  # hard ban in EU_HIGHEST!

    shift_intl_hi, _ = compute_external_mos_posterior(
        ensemble=ens_intl,
        polarity=Polarity.HIGHEST,
        emos_mean_c=11.0,
        emos_std_c=1.0,
        mos_anchor_weight=0.28,
        local_date=date(2026, 12, 10),
        region="ASIA_OTHER",
        use_v4_6_aligned_calibration=True,
        enable_intl_taf_anchor=True,
        taf_bias_c=-0.5,
    )
    # debiased TAF = 14.5, delta clamped to +2.5, w=0.15 -> +0.375
    assert shift_intl_hi == pytest.approx(0.15 * 2.5, abs=1e-6)

    shift_eu_lo, _ = compute_external_mos_posterior(
        ensemble=ens_eu,
        polarity=Polarity.LOWEST,
        emos_mean_c=6.0,
        emos_std_c=1.0,
        mos_anchor_weight=0.28,
        local_date=date(2026, 12, 10),
        region="EU",
        use_v4_6_aligned_calibration=True,
        enable_intl_taf_anchor=True,
        taf_bias_c=0.0,
    )
    # LOWEST uses w=0.10 -> 0.10 * (4.0 - 6.0) = -0.20
    assert shift_eu_lo == pytest.approx(-0.20, abs=1e-6)


def test_dtr_kalman_bias_respects_min_obs_and_beta_cap() -> None:
    target = date(2026, 12, 20)
    dec_t = datetime(2026, 12, 19, 23, 0, tzinfo=timezone.utc)

    # Fewer than 14 obs -> strictly 0.0
    short_hist = [
        DailyBiasObservation(
            local_date=target - timedelta(days=i),
            forecast_extreme_c=10.0,
            observed_extreme_c=12.0,
            observed_at_utc=dec_t - timedelta(days=i),
            forecast_dtr_c=12.0 if i % 2 == 0 else 2.0,
        )
        for i in range(1, 10)
    ]
    assert compute_dtr_kalman_adjustment_c(
        dtr_fcst_c=12.0,
        recent_bias_obs=short_hist,
        event_local_date=target,
        decision_time=dec_t,
        min_obs=14,
    ) == 0.0

    # 20 obs with strong positive DTR slope: err = 0.25 * (DTR - 7)
    long_hist = [
        DailyBiasObservation(
            local_date=target - timedelta(days=i),
            forecast_extreme_c=10.0,
            observed_extreme_c=10.0 + (1.5 if i % 2 == 0 else -1.5),
            observed_at_utc=dec_t - timedelta(days=i),
            forecast_dtr_c=12.0 if i % 2 == 0 else 2.0,
        )
        for i in range(1, 21)
    ]
    adj_hi = compute_dtr_kalman_adjustment_c(
        dtr_fcst_c=12.0,
        recent_bias_obs=long_hist,
        event_local_date=target,
        decision_time=dec_t,
        min_obs=14,
        max_abs_beta=0.15,
    )
    adj_avg = compute_dtr_kalman_adjustment_c(
        dtr_fcst_c=7.0,
        recent_bias_obs=long_hist,
        event_local_date=target,
        decision_time=dec_t,
        min_obs=14,
        max_abs_beta=0.15,
    )
    assert 0.1 < adj_hi <= 0.15 * 5.0 + 1e-6
    assert abs(adj_avg) < 1e-9


def test_adaweather_online_weights_upweights_lower_mse_model() -> None:
    target = date(2026, 12, 20)
    dec_t = datetime(2026, 12, 19, 23, 0, tzinfo=timezone.utc)
    hist = []
    for i in range(1, 25):
        ld = target - timedelta(days=i)
        # model_good has tiny error (+-0.2C), model_bad has huge error (+-2.5C)
        sgn = 1.0 if i % 2 == 0 else -1.0
        hist.append(
            DailyBiasObservation(
                local_date=ld,
                forecast_extreme_c=10.0,
                observed_extreme_c=10.0,
                observed_at_utc=dec_t - timedelta(days=i),
                station_icao="EDDM",
                shadow_extremes_c={
                    "model_good": 10.0 + 0.2 * sgn,
                    "model_bad": 10.0 + 2.5 * sgn,
                },
            )
        )
    w = compute_adaweather_model_weights(
        base_weights={"model_good": 0.5, "model_bad": 0.5},
        candidate_models=["model_good", "model_bad"],
        global_bias_obs=hist,
        event_local_date=target,
        decision_time=dec_t,
        same_region_icaos=frozenset({"EDDM"}),
        eta=0.35,
        blend_lambda=0.40,
        min_obs_days=14,
    )
    assert w["model_good"] > 0.55
    assert w["model_bad"] < 0.45

    # Also verify full engine path with enable_adaweather_online_weights=True (covers STATION_CATALOG lookup)
    st_eu = _station("EDDM", "DE", "UTC")
    ev_eu = _make_event(st_eu, target, Polarity.HIGHEST)
    ens_eu = _make_ensemble(ev_eu)
    eng_ada = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
        use_per_model_debias=True,
        use_v4_6_aligned_calibration=True,
        enable_adaweather_online_weights=True,
    )
    l2_ada = eng_ada.evaluate_premarket_layer2(
        station=st_eu,
        event=ev_eu,
        ensemble=ens_eu,
        day_indices=list(range(24)),
        day_trajectories=ens_eu.member_temps_c,
        raw_extremes_c=[max(tr) for tr in ens_eu.member_temps_c],
        decision_time=dec_t,
        recent_bias_obs=hist,
        global_bias_obs=hist,
        strict_temporal=True,
    )
    assert l2_ada.mu_c == pytest.approx(l2_ada.p50_c, abs=1e-9)


@pytest.mark.asyncio
async def test_b3_us_eu_fresh_cycle_gate_blocks_only_stale_divergent_buy_no() -> None:
    now = datetime(2026, 12, 10, 14, 25, tzinfo=timezone.utc)
    st_us = _station("KLGA", "US", "UTC")
    ev = _make_event(st_us, date(2026, 12, 11), Polarity.HIGHEST, unit="C")

    # Market centers ~11.9C, model centers ~10.6C -> |mu_mod - mu_mkt| ~ 1.3C > 0.8C, per-bucket |p - mid| <= 0.15
    mkt_mids = [0.02, 0.05, 0.10, 0.18, 0.30, 0.22, 0.13]
    mod_probs = [0.05, 0.15, 0.25, 0.28, 0.16, 0.08, 0.03]

    books: dict[str, OrderBookSnapshot] = {}
    for b, m in zip(ev.buckets, mkt_mids):
        bid = round(max(0.01, m - 0.01), 2)
        ask = round(min(0.99, m + 0.01), 2)
        books[b.bucket_id] = OrderBookSnapshot(
            event_id=ev.event_id,
            bucket_id=b.bucket_id,
            token_id=b.token_id,
            bids=[OrderLevel(price=bid, size=100.0)],
            asks=[OrderLevel(price=ask, size=100.0)],
            best_bid=bid,
            best_ask=ask,
            midpoint=m,
            spread=round(ask - bid, 2),
            tick_size=0.01,
            ingested_at_utc=now - timedelta(seconds=5),
            is_stale=False,
        )

    from weather_quant.domain.models import BucketFairProbability, EventProbabilitySnapshot

    prob_snap = EventProbabilitySnapshot(
        event_id=ev.event_id,
        station_icao=st_us.icao,
        model_version="test-v463",
        computed_at_utc=now - timedelta(seconds=10),
        buckets=[
            BucketFairProbability(
                event_id=ev.event_id,
                bucket_id=b.bucket_id,
                label=b.label,
                fair_probability=p,
                is_impossible=False,
                model_version="test-v463",
            )
            for b, p in zip(ev.buckets, mod_probs)
        ],
        probability_sum=sum(mod_probs),
    )

    base_manifest = v6_5_0_multi_kelly_strict_manifest(created_at_utc=now)
    gated_manifest = base_manifest.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.5.0::b3gate",
            "config_json": {
                **dict(base_manifest.config_json or {}),
                "max_buy_no_center_disagreement_c_by_segment": None,
                "enable_us_eu_fresh_cycle_gate": True,
                "us_eu_fresh_cycle_max_age_hours": 4.0,
                "us_eu_fresh_cycle_max_gap_c": 0.8,
            },
        }
    )

    # Case 1: Stale ensemble (5h old) + >0.8C center gap -> BLOCKED with R_STALE_CYCLE_CENTER_GAP
    store1 = InMemoryReplayStore(record_audit=True)
    await store1.ensure_schema()
    clk1 = VirtualClock(now)
    eng1 = StrategyEngine(db=None, store=store1, executor=PaperExecutor(db=None, store=store1, clock=clk1), clock=clk1, manifest=gated_manifest)
    res_stale = await eng1.tick_event(
        ev,
        prob_snap,
        books,
        ensemble_ingested_at_utc=now - timedelta(hours=5.0),
    )
    assert not res_stale.placed
    assert any(R_STALE_CYCLE_CENTER_GAP in reasons for reasons in res_stale.skipped.values())

    # Case 2: Fresh ensemble (2h old) -> NOT blocked by freshness gate
    store2 = InMemoryReplayStore(record_audit=True)
    await store2.ensure_schema()
    clk2 = VirtualClock(now)
    eng2 = StrategyEngine(db=None, store=store2, executor=PaperExecutor(db=None, store=store2, clock=clk2), clock=clk2, manifest=gated_manifest)
    res_fresh = await eng2.tick_event(
        ev,
        prob_snap,
        books,
        ensemble_ingested_at_utc=now - timedelta(hours=2.0),
    )
    assert not any(R_STALE_CYCLE_CENTER_GAP in reasons for reasons in res_fresh.skipped.values())


def test_layer0_warmstart_zero_diff_on_warm_stations_and_legacy_slots(tmp_path: Path) -> None:
    """Warm stations (>=14d) must be bit-identical (0-diff) on v4.6.2b slots, while new 2026 slots still get warmstart."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    st_warm = _station("EDDM", "DE", "UTC")
    target_date = date(2026, 12, 20)
    ev = _make_event(st_warm, target_date, Polarity.HIGHEST)
    base = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
    ts_iso = [(base + timedelta(hours=h)).isoformat() for h in range(24)]
    ens = _make_ensemble(
        ev,
        metadata_extra={
            "shadow_models": {
                "highres_timestamps_utc": ts_iso,
                "highres": {
                    "icon_d2": {"hourly_c": [10.0] * 24},
                    "ecmwf_aifs025_single": {"hourly_c": [10.0] * 24},
                    "ncep_aigfs025": {"hourly_c": [10.0] * 24},
                    "dwd_aicon_global_native": {"hourly_c": [10.0] * 24},
                },
            }
        },
    )

    # 16 settled live bias days for EDDM (established warm station >= 14d), strictly < decision_time
    live_obs: list[DailyBiasObservation] = []
    for d_off in range(2, 18):
        ld = target_date - timedelta(days=d_off)
        live_obs.append(
            DailyBiasObservation(
                local_date=ld,
                station_icao="EDDM",
                forecast_extreme_c=10.0,
                raw_forecast_extreme_c=10.0,
                observed_extreme_c=10.0,
                old3_extreme_c=10.0,
                shadow_extremes_c={"icon_d2": 10.0, "ecmwf_aifs025_single": 10.0},
                observed_at_utc=datetime(ld.year, ld.month, ld.day, 23, 59, 59, tzinfo=timezone.utc),
                is_routine=True,
            )
        )

    # Parquet carries extreme +12C bias on BOTH legacy slots (ncep_aigfs025, older dates) AND new 2026 slot (aicon)
    pq_path = tmp_path / "warmstart_warm_station.parquet"
    rows = []
    for d_off in range(1, 25):
        ld = (target_date - timedelta(days=d_off)).isoformat()
        for m in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless", "ncep_aigfs025", "dwd_aicon_global_native"):
            rows.append(
                {
                    "station_icao": "EDDM",
                    "region3": "EU",
                    "region5": "EU",
                    "timezone": "UTC",
                    "local_date": ld,
                    "polarity": "HIGHEST",
                    "model": m,
                    "forecast_c": 10.0,
                    "actual_c": 22.0,  # +12C bias!
                }
            )
    pq.write_table(pa.Table.from_pylist(rows), pq_path)

    base_cfg = {
        "distribution_mode": "student_t_cdf",
        "student_t_df": 6.0,
        "bias_half_life_days": 8.0,
        "use_regional_nwp_weights": True,
        "use_shadow_phys_ai": True,
        "use_family_variance": True,
        "use_per_model_debias": True,
        "use_v4_6_aligned_calibration": True,
        "use_clean_direct_nwp_slots": True,
    }
    clk = VirtualClock(datetime(2026, 12, 19, 23, 0, tzinfo=timezone.utc))

    # 1. On v4.6.2b config (no new 2026 models active): strict bitwise 0-diff on warm station!
    eng_off = EnsembleProbabilityEngine.from_model_config({**base_cfg, "enable_layer0_warmstart": False})
    eng_on = EnsembleProbabilityEngine.from_model_config(
        {**base_cfg, "enable_layer0_warmstart": True, "layer0_warmstart_parquet_path": str(pq_path)}
    )
    snap_off = eng_off.compute_probabilities(
        st_warm, ev, ens, recent_bias_obs=live_obs, global_bias_obs=tuple(live_obs), clock=clk, strict_temporal=True
    )
    snap_on = eng_on.compute_probabilities(
        st_warm, ev, ens, recent_bias_obs=live_obs, global_bias_obs=tuple(live_obs), clock=clk, strict_temporal=True
    )
    assert [b.fair_probability for b in snap_on.buckets] == [b.fair_probability for b in snap_off.buckets]

    # 2. With enable_v4_6_3_shadow_models=True: new slot (aicon) receives warmstart, while legacy ncep_aigfs025 stays untouched!
    eng_new = EnsembleProbabilityEngine.from_model_config(
        {
            **base_cfg,
            "enable_v4_6_3_shadow_models": True,
            "enable_layer0_warmstart": True,
            "layer0_warmstart_parquet_path": str(pq_path),
        }
    )
    merged_st, _ = eng_new._merge_warmstart_bias(
        station_icao="EDDM",
        polarity=Polarity.HIGHEST,
        recent_bias_obs=live_obs,
        global_bias_obs=tuple(live_obs),
        decision_time=clk.now(),
    )
    assert len(merged_st) == len(live_obs)  # No extra previous-runs-api dates appended to warm station
    assert all("dwd_aicon_global_native" in (o.shadow_extremes_c or {}) for o in merged_st)
    assert all("ncep_aigfs025" not in (o.shadow_extremes_c or {}) for o in merged_st)


def test_phase2_d0_allowlist_and_nzwn_drop1_exception() -> None:
    st_nzwn = _station("NZWN", "NZ", "UTC")
    st_saez = _station("SAEZ", "AR", "UTC")
    st_eddm = _station("EDDM", "DE", "UTC")
    st_epwa = _station("EPWA", "PL", "UTC")
    st_eglc = _station("EGLC", "GB", "UTC")
    st_klga = _station("KLGA", "US", "UTC")

    # NZWN preserves meteofrance_arpege_world, while SAEZ still drops it
    nz_hi, _ = phase0_drop1_models_for(st_nzwn, Polarity.HIGHEST)
    assert "meteofrance_arpege_world" not in nz_hi
    nz_lo, nz_lo_gfs = phase0_drop1_models_for(st_nzwn, Polarity.LOWEST)
    assert "meteofrance_arpege_world" not in nz_lo and nz_lo_gfs is True
    saez_hi, _ = phase0_drop1_models_for(st_saez, Polarity.HIGHEST)
    assert "meteofrance_arpege_world" in saez_hi

    eng_d0 = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        use_shadow_phys_ai=True,
        use_v4_6_aligned_calibration=True,
        enable_phase0_drop1_cleanup=True,
        enable_phase2_d0_allowlist=True,
    )
    # EU_HI (EDDM): AICON + WN2 + D2_EPS allowed; CH2/UKMO2k/WN3 excluded
    ex_eddm_hi = eng_d0._excluded_shadow_models("EU", station=st_eddm, polarity=Polarity.HIGHEST) or frozenset()
    assert "dwd_aicon_global_native" not in ex_eddm_hi
    assert "google_weathernext2_ensemble_mean" not in ex_eddm_hi
    assert "dwd_icon_d2_eps_ensemble_mean" not in ex_eddm_hi
    assert {"meteoswiss_icon_ch2_ensemble_mean", "ukmo_uk_ensemble_mean_2km", "google_weathernext3_ensemble_mean"} <= ex_eddm_hi

    # EPWA_HI: D2_EPS excluded (keep icon_d2)
    ex_epwa_hi = eng_d0._excluded_shadow_models("EU", station=st_epwa, polarity=Polarity.HIGHEST) or frozenset()
    assert "dwd_icon_d2_eps_ensemble_mean" in ex_epwa_hi
    assert "google_weathernext2_ensemble_mean" not in ex_epwa_hi

    # EU_LO: WN2 and D2_EPS excluded; AICON allowed
    ex_eddm_lo = eng_d0._excluded_shadow_models("EU", station=st_eddm, polarity=Polarity.LOWEST) or frozenset()
    assert "google_weathernext2_ensemble_mean" in ex_eddm_lo
    assert "dwd_icon_d2_eps_ensemble_mean" in ex_eddm_lo
    assert "dwd_aicon_global_native" not in ex_eddm_lo

    # UK_LO (EGLC): AICON excluded, WN2 allowed
    ex_eglc_lo = eng_d0._excluded_shadow_models("EU", station=st_eglc, polarity=Polarity.LOWEST) or frozenset()
    assert "dwd_aicon_global_native" in ex_eglc_lo
    assert "google_weathernext2_ensemble_mean" not in ex_eglc_lo

    # US_HI (KLGA): AICON allowed, WN2 excluded
    ex_klga_hi = eng_d0._excluded_shadow_models("US", station=st_klga, polarity=Polarity.HIGHEST) or frozenset()
    assert "dwd_aicon_global_native" not in ex_klga_hi
    assert "google_weathernext2_ensemble_mean" in ex_klga_hi

    # Direct replacement D2_EPS -> icon_d2 & 50/50 AIFS_ens blend into aifs_single without duplication
    ev_eddm = _make_event(st_eddm, date(2026, 12, 20), Polarity.HIGHEST)
    base = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
    ts_iso = [(base + timedelta(hours=h)).isoformat() for h in range(24)]
    ens_eddm = _make_ensemble(
        ev_eddm,
        metadata_extra={
            "shadow_models": {
                "highres_timestamps_utc": ts_iso,
                "highres": {
                    "icon_d2": {"hourly_c": [10.0] * 24},
                    "dwd_icon_d2_eps_ensemble_mean": {"hourly_c": [12.0] * 24},
                    "ecmwf_aifs025_single": {"hourly_c": [10.0] * 24},
                    "ecmwf_aifs025_ensemble_mean": {"hourly_c": [14.0] * 24},
                    "dwd_aicon_global_native": {"hourly_c": [11.0] * 24},
                    "google_weathernext2_ensemble_mean": {"hourly_c": [11.5] * 24},
                },
            }
        },
    )
    ext_eddm = extract_shadow_model_extremes_c(
        ens_eddm,
        ev_eddm.local_date,
        "UTC",
        Polarity.HIGHEST,
        use_v4_6_aligned_calibration=True,
        exclude_models=ex_eddm_hi,
        replace_icon_d2_with_d2_eps=True,
        blend_aifs_ens_with_single=True,
    )
    assert "dwd_icon_d2_eps_ensemble_mean" in ext_eddm and "icon_d2" not in ext_eddm
    assert "ecmwf_aifs025_ensemble_mean" not in ext_eddm
    assert ext_eddm["ecmwf_aifs025_single"] == pytest.approx(12.0, abs=1e-9)  # 50/50 blend of 10 and 14
    assert "dwd_aicon_global_native" in ext_eddm and "google_weathernext2_ensemble_mean" in ext_eddm

    # On EPWA, D2_EPS is excluded so icon_d2 is preserved!
    ext_epwa = extract_shadow_model_extremes_c(
        ens_eddm,
        ev_eddm.local_date,
        "UTC",
        Polarity.HIGHEST,
        use_v4_6_aligned_calibration=True,
        exclude_models=ex_epwa_hi,
        replace_icon_d2_with_d2_eps=True,
        blend_aifs_ens_with_single=True,
    )
    assert "icon_d2" in ext_epwa and "dwd_icon_d2_eps_ensemble_mean" not in ext_epwa


def test_v4_6_3a_opt_in_manifest_composition_and_isolation() -> None:
    from weather_quant.probability.manifests import (
        V4_6_2B_CANONICAL_CONFIG,
        builtin_opt_in_model_manifest,
        v4_6_3a_model_manifest,
    )

    m = v4_6_3a_model_manifest()
    assert m.model_version == "emos-phys-ai-v4.6.3a"
    assert m.model_type == "emos_student_t"
    assert m.is_active is False

    cfg = m.config_json
    assert cfg["enable_phase0_drop1_cleanup"] is True
    assert cfg["enable_phase2_d0_allowlist"] is True
    assert cfg["enable_layer0_warmstart"] is True
    # Rejected Phase 1 flags remain strictly off
    assert cfg.get("enable_ncep_aigefs025_slot", False) is False
    assert cfg.get("enable_intl_taf_anchor", False) is False
    assert cfg.get("enable_dtr_kalman_bias", False) is False
    assert cfg.get("enable_adaweather_online_weights", False) is False
    assert cfg.get("enable_asia_new3_models", False) is False
    # Live v4.6.2b core invariants preserved
    assert cfg["use_d1_boundary_v2"] is True
    assert cfg["bias_half_life_days"] == 8.0
    assert cfg["use_tsemos_ar1"] is True

    eng = EnsembleProbabilityEngine.from_model_config(cfg)
    assert eng.enable_phase0_drop1_cleanup is True
    assert eng.enable_phase2_d0_allowlist is True
    assert eng.enable_layer0_warmstart is True
    assert eng.enable_dtr_kalman_bias is False
    assert eng.enable_adaweather_online_weights is False

    # Builtin resolver works read-only without mutating base v4.6.2b record
    base_rec = ModelVersionRecord(
        model_version="emos-phys-ai-v4.6.2b",
        model_type="emos_student_t",
        description="base",
        feature_schema_hash="h",
        config_json=dict(V4_6_2B_CANONICAL_CONFIG),
        is_active=True,
        created_at_utc=datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc),
    )
    resolved = builtin_opt_in_model_manifest("emos-phys-ai-v4.6.3a", {"emos-phys-ai-v4.6.2b": base_rec})
    assert resolved is not None and resolved.model_version == "emos-phys-ai-v4.6.3a"
    assert resolved.is_active is False
    assert "enable_phase2_d0_allowlist" not in base_rec.config_json
    assert builtin_opt_in_model_manifest("emos-phys-ai-v4.6.2b", {}) is None
