"""Offline tests for emos-phys-ai-v4 (Two-Family Old3 + High-Res + AI Student-t EMOS)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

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
from weather_quant.probability.engine import (
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    build_daily_bias_observations_from_history,
)
from weather_quant.probability.student_t_emos import (
    compute_phys_ai_mean_and_var,
    extract_shadow_model_extremes_c,
)


def _make_klga_snapshot(t0: datetime, target_day: date, *, with_shadow: bool) -> EnsembleSnapshot:
    hours = [datetime(target_day.year, target_day.month, target_day.day, h, 0, tzinfo=timezone.utc) for h in range(24)]
    # Make local New York day (EST = UTC-5) well covered: add 6 hours of next UTC day too
    hours += [
        datetime(target_day.year, target_day.month, target_day.day, 23, 0, tzinfo=timezone.utc) + timedelta(hours=k)
        for k in range(1, 7)
    ]
    n_h = len(hours)
    # Old3 NWP peaks at ~10.0°C (ecmwf=9.5, gfs=10.5, icon=10.0)
    ecmwf = [7.0 + (2.5 if h == 18 else 0.0) for h in range(n_h)]
    gfs = [7.5 + (3.0 if h == 18 else 0.0) for h in range(n_h)]
    icon = [7.0 + (3.0 if h == 18 else 0.0) for h in range(n_h)]
    members = [ecmwf, ecmwf, gfs, gfs, icon, icon]

    meta: dict[str, Any] = {
        "model_hourly_means_c": {
            "ecmwf_ifs025": ecmwf,
            "gfs_seamless": gfs,
            "icon_seamless": icon,
        }
    }
    if with_shadow:
        # AI & High-Res predict a warmer afternoon: HR ~ 13.0C, AI ~ 14.0C
        hr_curve = [8.0 + (5.0 if h == 19 else 0.0) for h in range(n_h)]
        ai_curve = [8.5 + (5.5 if h == 19 else 0.0) for h in range(n_h)]
        meta["shadow_models"] = {
            "fetched_at_utc": t0.isoformat(),
            "highres_timestamps_utc": [ts.isoformat() for ts in hours],
            "highres": {
                "gfs_hrrr": {"hourly_c": hr_curve},
                "ncep_nbm_conus": {"hourly_c": hr_curve},
                "ecmwf_aifs025_single": {"hourly_c": ai_curve},
                "ncep_aigfs025": {"hourly_c": ai_curve},
            },
        }

    return EnsembleSnapshot(
        event_id="evt-klga-v4",
        station_icao="KLGA",
        fetched_at_utc=t0,
        ingested_at_utc=t0,
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=len(members),
        hourly_timestamps_utc=hours,
        member_temps_c=members,
        metadata=meta,
    )


def _make_klga_event(t0: datetime, target_day: date) -> WeatherEvent:
    klga = get_station("KLGA")
    assert klga is not None
    buckets = [
        Bucket(bucket_id="b0", market_id="m0", token_id="t0", label="48°F or below", unit="F", lower_bound=None, upper_bound=48.0, outcome_index=0),
        Bucket(bucket_id="b1", market_id="m1", token_id="t1", label="49-50°F", unit="F", lower_bound=49.0, upper_bound=50.0, outcome_index=1),
        Bucket(bucket_id="b2", market_id="m2", token_id="t2", label="51-52°F", unit="F", lower_bound=51.0, upper_bound=52.0, outcome_index=2),
        Bucket(bucket_id="b3", market_id="m3", token_id="t3", label="53-54°F", unit="F", lower_bound=53.0, upper_bound=54.0, outcome_index=3),
        Bucket(bucket_id="b4", market_id="m4", token_id="t4", label="55°F or higher", unit="F", lower_bound=55.0, upper_bound=None, outcome_index=4),
    ]
    return WeatherEvent(
        event_id="evt-klga-v4",
        slug="klga-v4-test",
        title="KLGA Test",
        url="https://polymarket.com",
        station=klga,
        local_date=target_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="F",
        buckets=buckets,
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=t0,
    )


def test_extract_shadow_model_extremes_and_min_hours_guard() -> None:
    t0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
    target_day = date(2026, 12, 2)
    snap = _make_klga_snapshot(t0, target_day, with_shadow=True)

    ext_hi = extract_shadow_model_extremes_c(snap, target_day, "America/New_York", Polarity.HIGHEST)
    assert ext_hi["gfs_hrrr"] == pytest.approx(13.0)
    assert ext_hi["ecmwf_aifs025_single"] == pytest.approx(14.0)

    ext_lo = extract_shadow_model_extremes_c(snap, target_day, "America/New_York", Polarity.LOWEST)
    assert ext_lo["gfs_hrrr"] == pytest.approx(8.0)
    assert ext_lo["ecmwf_aifs025_single"] == pytest.approx(8.5)

    # Guard: if local day only has 6 non-null hours (< min_hours=12), skip incomplete model curve
    sparse_snap = snap.model_copy(
        update={
            "metadata": {
                "shadow_models": {
                    "highres_timestamps_utc": snap.metadata["shadow_models"]["highres_timestamps_utc"][:10],
                    "highres": {"gfs_hrrr": {"hourly_c": [12.0] * 10}},
                }
            }
        }
    )
    assert extract_shadow_model_extremes_c(sparse_snap, target_day, "America/New_York", Polarity.HIGHEST) == {}


def test_compute_phys_ai_mean_blending_and_fallback() -> None:
    t0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
    target_day = date(2026, 12, 2)
    snap_with = _make_klga_snapshot(t0, target_day, with_shadow=True)
    snap_no = _make_klga_snapshot(t0, target_day, with_shadow=False)
    day_idx = list(range(5, 29))
    raw_ext = [9.5, 9.5, 10.5, 10.5, 10.0, 10.0]

    # No shadow_models -> graceful fallback to Old3 with shadow_active=False
    mu0, _, _, act0 = compute_phys_ai_mean_and_var(
        ensemble=snap_no,
        local_date=target_day,
        station_timezone="America/New_York",
        day_indices=day_idx,
        polarity=Polarity.HIGHEST,
        raw_extremes_c=raw_ext,
        nwp_weights=(0.05, 0.40, 0.55),
        family_weights=(0.50, 0.30, 0.20),
    )
    assert act0 is False
    expected_old3 = (0.05 * 9.5 + 0.40 * 10.5 + 0.55 * 10.0) / 1.0
    assert mu0 == pytest.approx(expected_old3, abs=1e-4)

    # With shadow_models -> blends Old3 + HR(13.0) + AI(14.0)
    mu1, _, _, act1 = compute_phys_ai_mean_and_var(
        ensemble=snap_with,
        local_date=target_day,
        station_timezone="America/New_York",
        day_indices=day_idx,
        polarity=Polarity.HIGHEST,
        raw_extremes_c=raw_ext,
        nwp_weights=(0.05, 0.40, 0.55),
        family_weights=(0.50, 0.30, 0.20),
    )
    assert act1 is True
    assert mu1 == pytest.approx(0.50 * expected_old3 + 0.30 * 13.0 + 0.20 * 14.0, abs=1e-4)


def test_engine_v4_warmstart_basis_alignment_and_v2_invariance(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
    target_day = date(2026, 12, 2)
    clock = VirtualClock(t0 + timedelta(hours=1))
    klga = get_station("KLGA")
    assert klga is not None
    event = _make_klga_event(t0, target_day)
    snap_with = _make_klga_snapshot(t0, target_day, with_shadow=True)
    snap_no = _make_klga_snapshot(t0, target_day, with_shadow=False)

    # Warmstart file with distinct Phys+AI bias (+0.2C) vs Old3 bias (+2.0C)
    ws_path = tmp_path / "ws_v4.json"
    ws_rows = [
        {
            "local_date": (target_day - timedelta(days=k)).isoformat(),
            "forecast_extreme_c": 12.0,
            "raw_forecast_extreme_c": 10.0,
            "observed_extreme_c": 12.2,  # +0.2C bias for Phys+AI, +2.2C bias for Old3
            "forecast_std_c": 1.0,
            "observed_at_utc": datetime(2026, 11, 20, 23, 0, tzinfo=timezone.utc).isoformat(),
            "is_routine": True,
        }
        for k in range(1, 12)
    ]
    ws_path.write_text(json.dumps({"KLGA_HIGHEST": ws_rows}), encoding="utf-8")

    cfg_v2 = {
        "distribution_mode": "student_t_cdf",
        "student_t_df": 7.0,
        "use_regional_nwp_weights": True,
        "bias_half_life_days": 14.0,
        "bias_shrinkage_days": 2.0,
        "mos_anchor_weight": 0.0,
    }
    cfg_v4 = {
        **cfg_v2,
        "use_shadow_phys_ai": True,
        "align_warmstart_bias_basis": True,
        "warmstart_bias_path": str(ws_path),
    }

    eng_v2 = EnsembleProbabilityEngine.from_model_config(cfg_v2)
    eng_v4 = EnsembleProbabilityEngine.from_model_config(cfg_v4)

    # 1. v2 ignores shadow_models completely (bit-for-bit identical)
    p_v2_no = eng_v2.compute_probabilities(station=klga, event=event, ensemble=snap_no, clock=clock, model_version="v2")
    p_v2_sh = eng_v2.compute_probabilities(station=klga, event=event, ensemble=snap_with, clock=clock, model_version="v2")
    assert [b.fair_probability for b in p_v2_no.buckets] == [b.fair_probability for b in p_v2_sh.buckets]

    # 2. v4 shifts mu_c warmer when shadow_models exist and uses Phys+AI bias (~+0.2C),
    #    whereas without shadow_models it falls back to raw_forecast_extreme_c bias (~+2.2C)
    day_idx = list(range(5, 29))
    day_trajs = [[float(traj[i]) for i in day_idx] for traj in snap_with.member_temps_c]
    raw_ext = [max(traj) for traj in day_trajs]
    st_v2 = eng_v2.evaluate_premarket_layer2(
        station=klga,
        event=event,
        ensemble=snap_with,
        day_indices=day_idx,
        day_trajectories=day_trajs,
        raw_extremes_c=raw_ext,
        decision_time=clock.now(),
    )
    st_v4_sh = eng_v4.evaluate_premarket_layer2(
        station=klga,
        event=event,
        ensemble=snap_with,
        day_indices=day_idx,
        day_trajectories=day_trajs,
        raw_extremes_c=raw_ext,
        decision_time=clock.now(),
    )
    st_v4_no = eng_v4.evaluate_premarket_layer2(
        station=klga,
        event=event,
        ensemble=snap_no,
        day_indices=day_idx,
        day_trajectories=day_trajs,
        raw_extremes_c=raw_ext,
        decision_time=clock.now(),
    )
    assert st_v4_sh.mu_c > st_v2.mu_c + 1.0
    assert st_v4_sh.bias_c == pytest.approx(0.2, abs=0.1)
    assert st_v4_no.bias_c == pytest.approx(2.2, abs=0.2)

    p_v4_sh = eng_v4.compute_probabilities(station=klga, event=event, ensemble=snap_with, clock=clock, model_version="v4")
    p_v4_no = eng_v4.compute_probabilities(station=klga, event=event, ensemble=snap_no, clock=clock, model_version="v4")
    assert p_v4_sh.buckets[-1].fair_probability > p_v2_sh.buckets[-1].fair_probability
    assert [b.fair_probability for b in p_v4_sh.buckets] != [b.fair_probability for b in p_v4_no.buckets]


def test_build_daily_bias_observations_uses_shadow_phys_ai() -> None:
    klga = get_station("KLGA")
    assert klga is not None
    d_hist = date(2026, 12, 1)
    snap = _make_klga_snapshot(datetime(2026, 11, 30, 18, 0, tzinfo=timezone.utc), d_hist, with_shadow=True)
    metars = [
        MetarObservation(
            station_icao="KLGA",
            observed_at_utc=datetime(2026, 12, 1, hr, 51, tzinfo=timezone.utc),
            ingested_at_utc=datetime(2026, 12, 1, hr, 53, tzinfo=timezone.utc),
            raw_report=f"KLGA 01{hr:02d}51Z 00000KT 10SM CLR 14/05 A3000 RMK T01400050",
            temp_c=14.0 if hr == 19 else 10.0,
            whole_temp_c=14 if hr == 19 else 10,
            is_routine=True,
        )
        for hr in (12, 14, 16, 18, 19, 20, 21)
    ]

    obs = build_daily_bias_observations_from_history(
        station=klga,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        ensembles=[snap],
        metars=metars,
        before_local_date=date(2026, 12, 2),
        window_days=30,
        decision_time_utc=datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc),
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
    )
    # decision_time_utc is still on Dec 1 local day -> excluded until day closes
    assert obs == []

    obs_next_day = build_daily_bias_observations_from_history(
        station=klga,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        ensembles=[snap],
        metars=metars,
        before_local_date=date(2026, 12, 3),
        window_days=30,
        decision_time_utc=datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
    )
    assert len(obs_next_day) == 1
    assert isinstance(obs_next_day[0], DailyBiasObservation)
    # Phys+AI forecast_extreme_c must be warmer than raw Old3 fallback basis
    assert obs_next_day[0].raw_forecast_extreme_c is not None
    assert obs_next_day[0].forecast_extreme_c > obs_next_day[0].raw_forecast_extreme_c + 1.0
