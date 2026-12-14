"""Tests for Point 2: D-1 boundary v2 fixes, clean Direct NWP slots/anchor, and seasonal DJF tau."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    Polarity,
    WeatherEvent,
)
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.student_t_emos import (
    compute_external_mos_posterior,
    extract_clean_direct_nwp_slots_c,
    extract_shadow_model_extremes_c,
)


def _make_event(icao: str = "KATL", local_date: date = date(2026, 12, 12), polarity: Polarity = Polarity.HIGHEST) -> WeatherEvent:
    st = get_station(icao)
    assert st is not None
    buckets = [
        Bucket(bucket_id="b0", market_id="m0", token_id="t0", label="10°C or below", lower_bound=None, upper_bound=10.0, unit="C", outcome_index=0),
        Bucket(bucket_id="b1", market_id="m1", token_id="t1", label="11°C", lower_bound=11.0, upper_bound=11.0, unit="C", outcome_index=1),
        Bucket(bucket_id="b2", market_id="m2", token_id="t2", label="12°C", lower_bound=12.0, upper_bound=12.0, unit="C", outcome_index=2),
        Bucket(bucket_id="b3", market_id="m3", token_id="t3", label="13°C", lower_bound=13.0, upper_bound=13.0, unit="C", outcome_index=3),
        Bucket(bucket_id="b4", market_id="m4", token_id="t4", label="14°C", lower_bound=14.0, upper_bound=14.0, unit="C", outcome_index=4),
        Bucket(bucket_id="b5", market_id="m5", token_id="t5", label="15°C or higher", lower_bound=15.0, upper_bound=None, unit="C", outcome_index=5),
    ]
    return WeatherEvent(
        event_id=f"evt-{icao}-{local_date.isoformat()}",
        slug=f"test-{icao.lower()}",
        title="Test event",
        url="https://polymarket.com/event/test",
        station=st,
        local_date=local_date,
        polarity=polarity,
        remark_tenths_enabled=True,
        unit="C",
        buckets=buckets,
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc),
    )


def _make_ensemble(ev: WeatherEvent, base_temp_c: float = 12.0, metadata: dict | None = None) -> EnsembleSnapshot:
    start_u = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)
    ts_list = [start_u + timedelta(hours=h) for h in range(42)]
    members = [[base_temp_c + (m - 2) * 0.4 for _ in ts_list] for m in range(5)]
    return EnsembleSnapshot(
        event_id=ev.event_id,
        station_icao=ev.station.icao,
        fetched_at_utc=start_u,
        ingested_at_utc=start_u,
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=5,
        hourly_timestamps_utc=ts_list,
        member_temps_c=members,
        metadata=metadata or {},
    )


def test_d1_boundary_v2_spike_guard_heavy_tail_and_shash_passthrough() -> None:
    ev = _make_event("SAEZ", date(2026, 12, 12), Polarity.HIGHEST)
    ens = _make_ensemble(ev, base_temp_c=12.0)
    # Local day start for SAEZ (UTC-3) is 2026-12-12 03:00Z; D-1 evening METAR at 01:00Z (2h before midnight)
    obs_time = datetime(2026, 12, 12, 1, 0, tzinfo=timezone.utc)
    dec_time = datetime(2026, 12, 12, 2, 0, tzinfo=timezone.utc)

    # Spike glitch METAR: 28°C vs 12°C ensemble (|ΔT| = 16°C >= 5°C)
    spike_metar = MetarObservation(
        station_icao="SAEZ",
        raw_report="METAR SAEZ 120100Z 00000KT CAVOK 28/10 Q1015",
        observed_at_utc=obs_time,
        ingested_at_utc=obs_time + timedelta(minutes=2),
        temp_c=28.0,
        whole_temp_c=28.0,
        is_routine=True,
    )

    eng_v1 = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_premarket_d1_boundary=True,
        use_d1_boundary_v2=False,
    )
    eng_v2 = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_premarket_d1_boundary=True,
        use_d1_boundary_v2=True,
    )
    eng_no_d1 = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_premarket_d1_boundary=False,
    )

    snap_v1 = eng_v1.compute_probabilities(ev.station, ev, ens, intraday_metars=[spike_metar], clock=VirtualClock(dec_time))
    snap_v2 = eng_v2.compute_probabilities(ev.station, ev, ens, intraday_metars=[spike_metar], clock=VirtualClock(dec_time))
    snap_base = eng_no_d1.compute_probabilities(ev.station, ev, ens, intraday_metars=[spike_metar], clock=VirtualClock(dec_time))

    # v1 was corrupted by the 28C spike (pushed almost 100% into top bucket >=15C)
    assert snap_v1.buckets[-1].fair_probability > 0.90
    # v2 spike-guard ignores the 16C glitch and falls back cleanly to base Layer 2 probs
    assert [b.fair_probability for b in snap_v2.buckets] == pytest.approx(
        [b.fair_probability for b in snap_base.buckets], abs=1e-6
    )

    # Normal D-1 evening reading (14.5C vs 12.0C, |ΔT|=2.5C < 5C): v2 heavy-tail gives less extreme collapse than v1
    mild_metar = spike_metar.model_copy(update={"temp_c": 14.5, "whole_temp_c": 14.5, "raw_report": "METAR SAEZ 120100Z 00000KT CAVOK 15/10 Q1015"})
    snap_v1_m = eng_v1.compute_probabilities(ev.station, ev, ens, intraday_metars=[mild_metar], clock=VirtualClock(dec_time))
    snap_v2_m = eng_v2.compute_probabilities(ev.station, ev, ens, intraday_metars=[mild_metar], clock=VirtualClock(dec_time))
    # Under heavy-tailed Student-t(4.5) with sig_00>=0.65, bucket b2 (12°C) retains noticeably more tail probability than norm(0.35)
    assert snap_v2_m.buckets[2].fair_probability > snap_v1_m.buckets[2].fair_probability

    # SHASH pass-through: v2 preserves SHASH skew/tail during D-1 boundary conditioning
    eng_shash_v2 = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        use_premarket_d1_boundary=True,
        use_d1_boundary_v2=True,
        use_shash_cdf=True,
        shash_params_by_polarity={"HIGHEST": (0.35, 0.85, 1.0)},
    )
    snap_sh = eng_shash_v2.compute_probabilities(ev.station, ev, ens, intraday_metars=[mild_metar], clock=VirtualClock(dec_time))
    assert abs(snap_sh.buckets[-1].fair_probability - snap_v2_m.buckets[-1].fair_probability) > 0.01


def test_clean_direct_nwp_slots_isolate_nbm_and_direct_anchor_shifts_us() -> None:
    ev = _make_event("KATL", date(2026, 12, 12), Polarity.HIGHEST)
    ts_iso = [(datetime(2026, 12, 12, 5, 0, tzinfo=timezone.utc) + timedelta(hours=h)).isoformat() for h in range(24)]
    meta = {
        "shadow_models": {
            "highres_timestamps_utc": ts_iso,
            "highres": {"ncep_nbm_conus": {"hourly_c": [12.0] * 24}},
        },
        "direct_nwp": {
            "nws_gridpoints_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": [14.5] * 24},
            "nws_wfo_minmax": {"max_c_by_date": {"2026-12-12": 15.0}},
            "nbm_direct_hourly": {"hourly_timestamps_utc": ts_iso, "hourly_c": [12.5] * 24},
            "national_local_hourly": {"model": "icon_d2", "hourly_timestamps_utc": ts_iso, "hourly_c": [13.0] * 24},
        },
    }
    ens = _make_ensemble(ev, base_temp_c=12.0, metadata=meta)

    # Clean slots NEVER overwrite ncep_nbm_conus
    ext = extract_shadow_model_extremes_c(
        ens,
        ev.local_date,
        ev.station.timezone,
        ev.polarity,
        use_clean_direct_nwp_slots=True,
    )
    assert ext["ncep_nbm_conus"] == pytest.approx(12.0)
    assert ext["dnwp_nws_gridpoints"] == pytest.approx(14.5)
    assert ext["dnwp_nws_wfo"] == pytest.approx(15.0)
    assert ext["dnwp_nbm"] == pytest.approx(12.5)

    # Direct NWP anchor shifts EMOS mean positively toward NWS Gridpoints + WFO even when mos_anchors_by_date is empty
    shift_off, _ = compute_external_mos_posterior(
        ensemble=ens,
        polarity=ev.polarity,
        emos_mean_c=12.0,
        emos_std_c=1.1,
        mos_anchor_weight=0.28,
        local_date=ev.local_date,
        region="US",
        use_v4_6_aligned_calibration=True,
        use_direct_nwp_anchor=False,
        station_timezone=ev.station.timezone,
    )
    shift_on, _ = compute_external_mos_posterior(
        ensemble=ens,
        polarity=ev.polarity,
        emos_mean_c=12.0,
        emos_std_c=1.1,
        mos_anchor_weight=0.28,
        local_date=ev.local_date,
        region="US",
        use_v4_6_aligned_calibration=True,
        use_direct_nwp_anchor=True,
        station_timezone=ev.station.timezone,
    )
    assert shift_off == pytest.approx(0.0)
    assert shift_on > 0.6


def test_seasonal_bucket_temperature_scale_widens_djf_and_sharpens_jja() -> None:
    ev_win = _make_event("KATL", date(2026, 12, 12), Polarity.HIGHEST)
    ev_sum = _make_event("KATL", date(2026, 7, 12), Polarity.HIGHEST)
    ens_win = _make_ensemble(ev_win, base_temp_c=12.0)
    start_sum = datetime(2026, 7, 11, 18, 0, tzinfo=timezone.utc)
    ens_sum = ens_win.model_copy(
        update={
            "event_id": ev_sum.event_id,
            "fetched_at_utc": start_sum,
            "ingested_at_utc": start_sum,
            "hourly_timestamps_utc": [start_sum + timedelta(hours=h) for h in range(42)],
        }
    )

    eng_base = EnsembleProbabilityEngine(distribution_mode="student_t_cdf", student_t_df=6.0)
    eng_seas = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        student_t_df=6.0,
        bucket_temperature_scale_by_season={"DJF": 1.0712, "MAM": 0.9869, "JJA": 0.8726, "SON": 0.9077},
    )

    p_win_base = eng_base.compute_probabilities(ev_win.station, ev_win, ens_win, clock=VirtualClock(datetime(2026, 12, 11, 20, 0, tzinfo=timezone.utc)))
    p_win_seas = eng_seas.compute_probabilities(ev_win.station, ev_win, ens_win, clock=VirtualClock(datetime(2026, 12, 11, 20, 0, tzinfo=timezone.utc)))
    # DJF tau > 1 flattens modal peak and raises tail probability
    assert max(b.fair_probability for b in p_win_seas.buckets) < max(b.fair_probability for b in p_win_base.buckets)
    assert p_win_seas.buckets[0].fair_probability > p_win_base.buckets[0].fair_probability

    p_sum_base = eng_base.compute_probabilities(ev_sum.station, ev_sum, ens_sum, clock=VirtualClock(datetime(2026, 7, 11, 20, 0, tzinfo=timezone.utc)))
    p_sum_seas = eng_seas.compute_probabilities(ev_sum.station, ev_sum, ens_sum, clock=VirtualClock(datetime(2026, 7, 11, 20, 0, tzinfo=timezone.utc)))
    # JJA tau < 1 sharpens modal peak
    assert max(b.fair_probability for b in p_sum_seas.buckets) > max(b.fair_probability for b in p_sum_base.buckets)
