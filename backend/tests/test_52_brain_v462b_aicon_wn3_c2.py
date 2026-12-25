"""Unit, 0-diff, Lesson C-1 intraday continuity, and NaN-fallback tests for emos-phys-ai-v4.6.2b+aicon+wn3+c2."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.feeds.weathernext import WN3_GEE_COLLECTION_0P05DEG
from weather_quant.probability.engine import (
    GEE_WN3_SLOT_NAME,
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    extract_wn3_gee_dtr_and_spread_c,
)
from weather_quant.probability.manifests import (
    V4_6_2B_CANONICAL_CONFIG,
    builtin_opt_in_model_manifest,
    v4_6_2b_aicon_wn3_c2_model_manifest,
    v4_6_2b_aicon_wn3_model_manifest,
    v4_6_2b_wn3_model_manifest,
)


def _station(icao: str = "RJTT", country: str = "JP", tz: str = "Asia/Tokyo") -> Station:
    return Station(
        icao=icao,
        name=icao,
        city=icao,
        country=country,
        lat=35.5494,
        lon=139.7798,
        elevation_m=6.0,
        timezone=tz,
    )


def _make_event(station: Station, local_day: date, polarity: Polarity = Polarity.LOWEST) -> WeatherEvent:
    temps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    buckets = [
        Bucket(
            bucket_id=f"ev-b{idx}",
            market_id=f"ev-m{idx}",
            label=f"{t}°C",
            token_id=f"ev-yes-{idx}",
            no_token_id=f"ev-no-{idx}",
            lower_bound=None if idx == 0 else float(t),
            upper_bound=None if idx == len(temps) - 1 else float(t),
            unit="C",
            outcome_index=idx,
        )
        for idx, t in enumerate(temps)
    ]
    return WeatherEvent(
        event_id=f"ev-{station.icao}-{local_day.isoformat()}-{polarity.value}",
        slug="test-c2",
        title="Test C2 Event",
        url="https://polymarket.com/event/test-c2",
        station=station,
        local_date=local_day,
        polarity=polarity,
        unit="C",
        remark_tenths_enabled=False,
        buckets=buckets,
        neg_risk=True,
        fees_enabled=False,
        active=True,
        discovered_at_utc=datetime(local_day.year, local_day.month, local_day.day, tzinfo=timezone.utc)
        - timedelta(days=2),
    )


def _make_ensemble(
    event: WeatherEvent,
    *,
    wn3_payload: dict[str, Any] | None = None,
    trough_c: float = 5.0,
    peak_c: float = 15.0,
) -> EnsembleSnapshot:
    # Build 48h UTC hourly grid spanning D-1 and D in Asia/Tokyo (+9)
    start_utc = datetime(event.local_date.year, event.local_date.month, event.local_date.day, 0, 0, tzinfo=timezone.utc) - timedelta(hours=12)
    hours = [start_utc + timedelta(hours=h) for h in range(48)]
    ts_iso = [h.isoformat() for h in hours]

    def _diurnal(offset: float) -> list[float]:
        out = []
        for dt_u in hours:
            loc_h = (dt_u.hour + 9) % 24
            # Smooth diurnal wave: min at 05:00 local, max at 14:00 local
            amp = 0.5 * (peak_c - trough_c)
            mid = 0.5 * (peak_c + trough_c) + offset
            val = mid - amp * math.cos(2.0 * math.pi * (loc_h - 5) / 24.0)
            out.append(round(val, 4))
        return out

    c_e = _diurnal(0.0)
    c_g = _diurnal(0.2)
    c_i = _diurnal(-0.1)
    members = [c_e, c_g, c_i, _diurnal(0.4), _diurnal(-0.4)]
    meta: dict[str, Any] = {
        "model_hourly_means_c": {
            "ecmwf_ifs025": c_e,
            "gfs_seamless": c_g,
            "icon_seamless": c_i,
        },
        "shadow_models": {
            "highres_timestamps_utc": ts_iso,
            "highres": {
                "ecmwf_aifs025_single": {"hourly_c": _diurnal(0.1)},
                "dwd_aicon_global_native": {"hourly_c": _diurnal(0.05)},
            },
        },
    }
    if wn3_payload is not None:
        meta["weathernext3_gee"] = wn3_payload
    ing = start_utc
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


def _build_synthetic_lowest_history(
    target_day: date,
    *,
    include_target_station: bool = True,
    prev_day_err_c: float = -2.5,
) -> tuple[list[DailyBiasObservation], list[DailyBiasObservation]]:
    """Build strictly causal LOWEST history where larger DTR -> colder residual (actual < forecast)."""
    recent: list[DailyBiasObservation] = []
    global_obs: list[DailyBiasObservation] = []

    other_stations = ["EDDM", "KORD", "NZWN", "RKSI", "ZBAA"]
    for st_idx, icao in enumerate(other_stations):
        for age in range(1, 16):
            d = target_day - timedelta(days=age)
            dtr = 4.0 + (age % 5) * 3.0  # 4..16 C
            sp = 2.0 + (age % 3) * 0.8
            # Strong negative slope wrt DTR: high DTR -> colder actual
            err = -0.15 * (dtr - 10.0) - 0.10 * (sp - 2.8)
            fc = 5.0
            obs = DailyBiasObservation(
                local_date=d,
                forecast_extreme_c=fc,
                observed_extreme_c=round(fc + err, 4),
                observed_at_utc=datetime(d.year, d.month, d.day, 14, 59, 59, tzinfo=timezone.utc),
                is_routine=True,
                old3_extreme_c=fc,
                shadow_extremes_c={GEE_WN3_SLOT_NAME: fc},
                station_icao=icao,
                wn3_dtr_c=dtr,
                wn3_spread_c=sp,
            )
            global_obs.append(obs)

    if include_target_station:
        for age in range(1, 16):
            d = target_day - timedelta(days=age)
            dtr = 4.0 + (age % 5) * 3.0
            sp = 2.0 + (age % 3) * 0.8
            err = prev_day_err_c if age == 1 else (-0.15 * (dtr - 10.0) - 0.10 * (sp - 2.8))
            fc = 5.0
            obs = DailyBiasObservation(
                local_date=d,
                forecast_extreme_c=fc,
                observed_extreme_c=round(fc + err, 4),
                observed_at_utc=datetime(d.year, d.month, d.day, 14, 59, 59, tzinfo=timezone.utc),
                is_routine=True,
                old3_extreme_c=fc,
                shadow_extremes_c={GEE_WN3_SLOT_NAME: fc},
                station_icao="RJTT",
                wn3_dtr_c=dtr,
                wn3_spread_c=sp,
            )
            recent.append(obs)
            global_obs.append(obs)

    return recent, global_obs


def _wn3_daily_payload(
    day_d: date,
    *,
    tmax_mean: float | None = 18.0,
    tmin_mean: float | None = 3.0,
    tmin_p10: float | None = 1.0,
    tmin_p90: float | None = 5.0,
    ing_utc: str = "2026-12-22T12:00:00+00:00",
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "ingestion_time_utc": ing_utc,
    }
    if tmax_mean is not None:
        entry["tmax_mean_c"] = tmax_mean
    if tmin_mean is not None:
        entry["tmin_mean_c"] = tmin_mean
    if tmin_p10 is not None:
        entry["tmin_p10_c"] = tmin_p10
    if tmin_p90 is not None:
        entry["tmin_p90_c"] = tmin_p90
    return {
        "source": "google_weathernext3_gee",
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "ingestion_time_utc": ing_utc,
        "daily_extremes_c": {day_d.isoformat(): entry},
    }


def test_c2_manifest_defaults_and_opt_in_resolution() -> None:
    m_wn3 = v4_6_2b_wn3_model_manifest()
    m_aicon = v4_6_2b_aicon_wn3_model_manifest()
    m_c2 = v4_6_2b_aicon_wn3_c2_model_manifest()

    assert m_c2.model_version == "emos-phys-ai-v4.6.2b+aicon+wn3+c2"
    assert m_c2.is_active is False
    assert builtin_opt_in_model_manifest("emos-phys-ai-v4.6.2b+aicon+wn3+c2") is not None

    # Base manifests keep C2 flags strictly disabled
    for base_cfg in (V4_6_2B_CANONICAL_CONFIG, m_wn3.config_json, m_aicon.config_json):
        assert not base_cfg.get("enable_post_wn3_ar1", False)
        assert not base_cfg.get("enable_wn3_lowest_dtr_spread_corrector", False)

    # C2 enables the 3 Zero-RPC center-mu modules and leaves sigma untouched
    assert m_c2.config_json["wn3_gee_weight"] == pytest.approx(0.62)
    assert m_c2.config_json["enable_post_wn3_ar1"] is True
    assert m_c2.config_json["post_wn3_ar1_phi_by_polarity"] == {"HIGHEST": 0.0, "LOWEST": 0.18}
    assert m_c2.config_json["enable_wn3_lowest_dtr_spread_corrector"] is True
    assert m_c2.config_json["student_t_df"] == pytest.approx(m_aicon.config_json["student_t_df"])
    assert m_c2.config_json["regional_family_het_var"] == m_aicon.config_json["regional_family_het_var"]


def test_bitwise_zero_diff_on_v462b_wn3_and_aicon_wn3() -> None:
    """v4.6.2b, v4.6.2b+wn3, and v4.6.2b+aicon+wn3 must be bitwise 0-diff with C2 fields present vs absent."""
    st = _station("RJTT", "JP", "Asia/Tokyo")
    day_d = date(2026, 12, 23)
    ev = _make_event(st, day_d, Polarity.LOWEST)
    now_u = datetime(2026, 12, 22, 14, 0, tzinfo=timezone.utc)
    clk = VirtualClock(now_u)

    recent_full, global_full = _build_synthetic_lowest_history(day_d)
    recent_strip = [o.model_copy(update={"wn3_dtr_c": None, "wn3_spread_c": None}) for o in recent_full]
    global_strip = [o.model_copy(update={"wn3_dtr_c": None, "wn3_spread_c": None}) for o in global_full]

    ens_full = _make_ensemble(ev, wn3_payload=_wn3_daily_payload(day_d))
    ens_no_q = _make_ensemble(
        ev, wn3_payload=_wn3_daily_payload(day_d, tmax_mean=None, tmin_p10=None, tmin_p90=None)
    )

    configs = [
        dict(V4_6_2B_CANONICAL_CONFIG),
        dict(v4_6_2b_wn3_model_manifest().config_json),
        dict(v4_6_2b_aicon_wn3_model_manifest().config_json),
    ]
    for raw_cfg in configs:
        cfg = {
            **raw_cfg,
            "warmstart_bias_path": None,
            "enable_layer0_warmstart": False,
            "wn3_gee_warmstart_path": None,
        }
        eng = EnsembleProbabilityEngine.from_model_config(cfg)
        p1 = eng.compute_probabilities(
            st, ev, ens_full, recent_bias_obs=recent_full, global_bias_obs=global_full, clock=clk
        )
        p2 = eng.compute_probabilities(
            st, ev, ens_no_q, recent_bias_obs=recent_strip, global_bias_obs=global_strip, clock=clk
        )
        assert [b.fair_probability for b in p1.buckets] == [b.fair_probability for b in p2.buckets]


def test_lesson_c1_intraday_continuity_2355_to_0005_local() -> None:
    """Lesson C-1: All 3 C2 center shifts pass through post_blend_shift_c without zeroing or doubling at 00:00 local."""
    st = _station("RJTT", "JP", "Asia/Tokyo")  # UTC+9 -> 2026-12-23 00:00 local == 2026-12-22 15:00Z
    day_d = date(2026, 12, 23)
    ev = _make_event(st, day_d, Polarity.LOWEST)
    recent, global_obs = _build_synthetic_lowest_history(day_d, prev_day_err_c=-3.0)

    # Strong combined C2 shift: WN3 trough=2.5C (vs base ~5.0C), high DTR=16C (colder), AR1 prev_err=-3.0C
    ens = _make_ensemble(
        ev,
        wn3_payload=_wn3_daily_payload(day_d, tmax_mean=18.5, tmin_mean=2.5, tmin_p10=0.5, tmin_p90=4.5),
        trough_c=5.0,
        peak_c=15.0,
    )
    cfg = {
        **v4_6_2b_aicon_wn3_c2_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
    }
    eng = EnsembleProbabilityEngine.from_model_config(cfg)

    # 23:55 local on D-1 = 14:55Z on 2026-12-22 (Premarket)
    t_pre = datetime(2026, 12, 22, 14, 55, tzinfo=timezone.utc)
    # 00:05 local on D = 15:05Z on 2026-12-22 (Intraday, 1st routine METAR near overnight temp 8.0C > trough)
    t_intra = datetime(2026, 12, 22, 15, 5, tzinfo=timezone.utc)

    # 1. Inspect PremarketLayer2State directly: verify post_blend_shift_c carries all 3 modules (significant < -1.5C)
    from zoneinfo import ZoneInfo

    tz = ZoneInfo(st.timezone)
    day_indices = [
        idx for idx, ts in enumerate(ens.hourly_timestamps_utc) if ts.astimezone(tz).date() == day_d
    ]
    day_trajs = [[traj[i] for i in day_indices] for traj in ens.member_temps_c]
    raw_ext = [min(traj) for traj in day_trajs]
    layer2 = eng.evaluate_premarket_layer2(
        station=st,
        event=ev,
        ensemble=ens,
        day_indices=day_indices,
        day_trajectories=day_trajs,
        raw_extremes_c=raw_ext,
        decision_time=t_pre,
        recent_bias_obs=recent,
        global_bias_obs=global_obs,
    )
    assert layer2.post_blend_shift_c < -1.5, f"Expected large combined C2 shift, got {layer2.post_blend_shift_c}"

    # 2. Compute discrete probabilities at 23:55 local (premarket) and 00:05 local (intraday)
    p_pre = eng.compute_probabilities(
        st, ev, ens, recent_bias_obs=recent, global_bias_obs=global_obs, clock=VirtualClock(t_pre)
    )
    metar_0005 = MetarObservation(
        station_icao="RJTT",
        observed_at_utc=datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 22, 15, 2, tzinfo=timezone.utc),
        raw_report="METAR RJTT 221500Z 00000KT CAVOK 08/02 Q1018",
        whole_temp_c=8,
        temp_c=8.0,
        is_routine=True,
    )
    p_intra = eng.compute_probabilities(
        st,
        ev,
        ens,
        recent_bias_obs=recent,
        global_bias_obs=global_obs,
        intraday_metars=[metar_0005],
        clock=VirtualClock(t_intra),
    )

    centers = [float(i) for i in range(len(ev.buckets))]
    mu_pre = sum(b.fair_probability * c for b, c in zip(p_pre.buckets, centers))
    mu_intra = sum(b.fair_probability * c for b, c in zip(p_intra.buckets, centers))

    # If post_blend_shift_c were zeroed OR doubled at 00:00 local, |mu_intra - mu_pre| would jump by >= 1.5C!
    assert abs(mu_intra - mu_pre) < 0.45, (
        f"Midnight discontinuity detected (Lesson C-1): mu_pre={mu_pre:.3f}C, mu_intra={mu_intra:.3f}C, "
        f"post_blend_shift_c={layer2.post_blend_shift_c:.3f}C"
    )
    # Also confirm sigma was NOT compressed/altered relative to aicon+wn3
    cfg_base = {
        **v4_6_2b_aicon_wn3_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
    }
    eng_base = EnsembleProbabilityEngine.from_model_config(cfg_base)
    layer2_base = eng_base.evaluate_premarket_layer2(
        station=st,
        event=ev,
        ensemble=ens,
        day_indices=day_indices,
        day_trajectories=day_trajs,
        raw_extremes_c=raw_ext,
        decision_time=t_pre,
        recent_bias_obs=recent,
        global_bias_obs=global_obs,
    )
    assert layer2.sigma_c == pytest.approx(layer2_base.sigma_c, abs=1e-12)


def test_c2_nan_and_missing_dtr_or_spread_clean_zero_diff_fallback() -> None:
    """Missing or NaN WN3 Tmax/Tmin (DTR) or p10/p90 (spread) must cleanly produce exact 0.0 shift."""
    st = _station("RJTT", "JP", "Asia/Tokyo")
    day_d = date(2026, 12, 23)
    ev = _make_event(st, day_d, Polarity.LOWEST)
    now_u = datetime(2026, 12, 22, 14, 0, tzinfo=timezone.utc)
    clk = VirtualClock(now_u)
    recent, global_obs = _build_synthetic_lowest_history(day_d)

    cfg_c2 = {
        **v4_6_2b_aicon_wn3_c2_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
    }
    cfg_no_dtr = {**cfg_c2, "enable_wn3_lowest_dtr_spread_corrector": False}
    eng_c2 = EnsembleProbabilityEngine.from_model_config(cfg_c2)
    eng_no_dtr = EnsembleProbabilityEngine.from_model_config(cfg_no_dtr)

    # Case 1: missing tmax_mean (no DTR)
    ens_no_dtr = _make_ensemble(ev, wn3_payload=_wn3_daily_payload(day_d, tmax_mean=None))
    assert extract_wn3_gee_dtr_and_spread_c(ens_no_dtr, day_d, st.timezone, Polarity.LOWEST, decision_time_utc=now_u)[0] is None
    p_c2 = eng_c2.compute_probabilities(st, ev, ens_no_dtr, recent_bias_obs=recent, global_bias_obs=global_obs, clock=clk)
    p_ref = eng_no_dtr.compute_probabilities(st, ev, ens_no_dtr, recent_bias_obs=recent, global_bias_obs=global_obs, clock=clk)
    assert [b.fair_probability for b in p_c2.buckets] == [b.fair_probability for b in p_ref.buckets]

    # Case 2: missing p10/p90 (no spread)
    ens_no_sp = _make_ensemble(ev, wn3_payload=_wn3_daily_payload(day_d, tmin_p10=None, tmin_p90=None))
    assert extract_wn3_gee_dtr_and_spread_c(ens_no_sp, day_d, st.timezone, Polarity.LOWEST, decision_time_utc=now_u)[1] is None
    p_c2_sp = eng_c2.compute_probabilities(st, ev, ens_no_sp, recent_bias_obs=recent, global_bias_obs=global_obs, clock=clk)
    p_ref_sp = eng_no_dtr.compute_probabilities(st, ev, ens_no_sp, recent_bias_obs=recent, global_bias_obs=global_obs, clock=clk)
    assert [b.fair_probability for b in p_c2_sp.buckets] == [b.fair_probability for b in p_ref_sp.buckets]

    # Case 3: NaN values in p90
    ens_nan = _make_ensemble(ev, wn3_payload=_wn3_daily_payload(day_d, tmin_p90=float("nan")))
    p_c2_nan = eng_c2.compute_probabilities(st, ev, ens_nan, recent_bias_obs=recent, global_bias_obs=global_obs, clock=clk)
    p_ref_nan = eng_no_dtr.compute_probabilities(st, ev, ens_nan, recent_bias_obs=recent, global_bias_obs=global_obs, clock=clk)
    assert [b.fair_probability for b in p_c2_nan.buckets] == [b.fair_probability for b in p_ref_nan.buckets]

    # Case 4: HIGHEST polarity -> DTR+spread corrector is strictly LOWEST ONLY (0-diff on HIGHEST)
    ev_hi = _make_event(st, day_d, Polarity.HIGHEST)
    ens_hi = _make_ensemble(ev_hi, wn3_payload=_wn3_daily_payload(day_d))
    p_c2_hi = eng_c2.compute_probabilities(st, ev_hi, ens_hi, recent_bias_obs=recent, global_bias_obs=global_obs, clock=clk)
    p_ref_hi = eng_no_dtr.compute_probabilities(st, ev_hi, ens_hi, recent_bias_obs=recent, global_bias_obs=global_obs, clock=clk)
    assert [b.fair_probability for b in p_c2_hi.buckets] == [b.fair_probability for b in p_ref_hi.buckets]


def test_c2_strict_causality_and_bayesian_shrinkage_on_cold_station() -> None:
    """Future/same-day observations are ignored; cold station (n_s=0) smoothly shrinks to global prior."""
    st = _station("RJTT", "JP", "Asia/Tokyo")
    day_d = date(2026, 12, 23)
    ev = _make_event(st, day_d, Polarity.LOWEST)
    now_u = datetime(2026, 12, 22, 14, 0, tzinfo=timezone.utc)
    ens = _make_ensemble(ev, wn3_payload=_wn3_daily_payload(day_d, tmax_mean=19.0, tmin_mean=3.0, tmin_p10=1.0, tmin_p90=5.0))

    # Cold station RJTT (0 station history, 75 global observations across other stations)
    _, global_only = _build_synthetic_lowest_history(day_d, include_target_station=False)
    cfg_c2 = {
        **v4_6_2b_aicon_wn3_c2_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
    }
    eng = EnsembleProbabilityEngine.from_model_config(cfg_c2)
    shift_cold = eng._compute_wn3_lowest_dtr_spread_shift_c(
        station=st,
        polarity=Polarity.LOWEST,
        event_local_date=day_d,
        decision_time=now_u,
        ensemble=ens,
        recent_bias_obs=(),
        global_bias_obs=global_only,
        wn3_weight=0.62,
    )
    # High DTR=16C vs global mean 10C -> negative (colder) shift via global prior, well bounded
    assert -1.5 < shift_cold < -0.05

    # Inject a toxic future/same-day observation (+99C) and verify strict causality (0-diff!)
    future_obs = DailyBiasObservation(
        local_date=day_d,
        forecast_extreme_c=5.0,
        observed_extreme_c=104.0,
        observed_at_utc=datetime(day_d.year, day_d.month, day_d.day, 14, 59, 59, tzinfo=timezone.utc),
        is_routine=True,
        old3_extreme_c=5.0,
        shadow_extremes_c={GEE_WN3_SLOT_NAME: 5.0},
        station_icao="RJTT",
        wn3_dtr_c=16.0,
        wn3_spread_c=4.0,
    )
    shift_with_future = eng._compute_wn3_lowest_dtr_spread_shift_c(
        station=st,
        polarity=Polarity.LOWEST,
        event_local_date=day_d,
        decision_time=now_u,
        ensemble=ens,
        recent_bias_obs=(future_obs,),
        global_bias_obs=(*global_only, future_obs),
        wn3_weight=0.62,
    )
    assert shift_with_future == pytest.approx(shift_cold, abs=1e-12)


def test_c2_no_wn3_fallback_is_bitwise_zero_diff_and_preserves_eu_highest_ar1() -> None:
    """When WN3 is absent, +c2 must be bitwise 0-diff vs aicon+wn3 on both EU_HIGHEST and LOWEST.

    On EU_HIGHEST with WN3 present, legacy EU_HIGHEST AR(1) (0.12) must remain active (not replaced by 0.04).
    """
    day_d = date(2026, 12, 23)
    now_u = datetime(2026, 12, 22, 14, 0, tzinfo=timezone.utc)
    clk = VirtualClock(now_u)
    recent_lo, global_lo = _build_synthetic_lowest_history(day_d, prev_day_err_c=-3.0)

    cfg_base = {
        **v4_6_2b_aicon_wn3_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
    }
    cfg_c2 = {
        **v4_6_2b_aicon_wn3_c2_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
    }
    eng_base = EnsembleProbabilityEngine.from_model_config(cfg_base)
    eng_c2 = EnsembleProbabilityEngine.from_model_config(cfg_c2)

    # 1. LOWEST without WN3 -> bitwise 0-diff (legacy LOWEST AR1=0.18 preserved)
    st_lo = _station("RJTT", "JP", "Asia/Tokyo")
    ev_lo = _make_event(st_lo, day_d, Polarity.LOWEST)
    ens_lo_no_wn3 = _make_ensemble(ev_lo, wn3_payload=None)
    p_base_lo = eng_base.compute_probabilities(
        st_lo, ev_lo, ens_lo_no_wn3, recent_bias_obs=recent_lo, global_bias_obs=global_lo, clock=clk
    )
    p_c2_lo = eng_c2.compute_probabilities(
        st_lo, ev_lo, ens_lo_no_wn3, recent_bias_obs=recent_lo, global_bias_obs=global_lo, clock=clk
    )
    assert [b.fair_probability for b in p_c2_lo.buckets] == [b.fair_probability for b in p_base_lo.buckets]

    # 2. EU_HIGHEST without WN3 -> bitwise 0-diff (legacy EU_HIGHEST AR1=0.12 preserved)
    st_eu = Station(
        icao="EDDM",
        name="Munich",
        city="Munich",
        country="DE",
        lat=48.3538,
        lon=11.7861,
        elevation_m=453.0,
        timezone="Europe/Berlin",
    )
    ev_eu = _make_event(st_eu, day_d, Polarity.HIGHEST)
    recent_eu = [o.model_copy(update={"station_icao": "EDDM"}) for o in recent_lo]
    global_eu = [o.model_copy(update={"station_icao": "EDDM"}) if o.station_icao == "RJTT" else o for o in global_lo]
    ens_eu_no_wn3 = _make_ensemble(ev_eu, wn3_payload=None, trough_c=2.0, peak_c=8.0)
    p_base_eu = eng_base.compute_probabilities(
        st_eu, ev_eu, ens_eu_no_wn3, recent_bias_obs=recent_eu, global_bias_obs=global_eu, clock=clk
    )
    p_c2_eu = eng_c2.compute_probabilities(
        st_eu, ev_eu, ens_eu_no_wn3, recent_bias_obs=recent_eu, global_bias_obs=global_eu, clock=clk
    )
    assert [b.fair_probability for b in p_c2_eu.buckets] == [b.fair_probability for b in p_base_eu.buckets]

    # 3. EU_HIGHEST with WN3 present: with wn3_gee_weight aligned to 0.50, +c2 is bitwise 0-diff vs aicon+wn3
    #    (proving legacy EU_HIGHEST AR1=0.12 is preserved and HIGHEST post-WN3 AR1 is inactive).
    ens_eu_wn3 = _make_ensemble(
        ev_eu,
        wn3_payload=_wn3_daily_payload(day_d, tmax_mean=9.0, tmin_mean=1.0, tmin_p10=0.0, tmin_p90=2.0),
        trough_c=2.0,
        peak_c=8.0,
    )
    eng_c2_w50 = EnsembleProbabilityEngine.from_model_config({**cfg_c2, "wn3_gee_weight": 0.50})
    p_base_eu_w = eng_base.compute_probabilities(
        st_eu, ev_eu, ens_eu_wn3, recent_bias_obs=recent_eu, global_bias_obs=global_eu, clock=clk
    )
    p_c2_eu_w50 = eng_c2_w50.compute_probabilities(
        st_eu, ev_eu, ens_eu_wn3, recent_bias_obs=recent_eu, global_bias_obs=global_eu, clock=clk
    )
    assert [b.fair_probability for b in p_c2_eu_w50.buckets] == [b.fair_probability for b in p_base_eu_w.buckets]
