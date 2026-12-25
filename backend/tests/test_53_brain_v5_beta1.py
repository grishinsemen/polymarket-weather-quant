"""Unit, 0-diff, Tail-Guard, US Midnight Cold-Front Guard, sidecar isolation, and Lesson C-1 tests for v5-beta1."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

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
from weather_quant.probability.engine import EnsembleProbabilityEngine
from weather_quant.probability.manifests import (
    V4_6_2B_CANONICAL_CONFIG,
    builtin_opt_in_model_manifest,
    v4_6_2b_aicon_wn3_model_manifest,
    v4_6_2b_wn3_model_manifest,
    v5_beta1_model_manifest,
)


def _us_station() -> Station:
    return Station(
        icao="KATL",
        name="Atlanta",
        city="Atlanta",
        country="US",
        lat=33.6407,
        lon=-84.4277,
        elevation_m=313.0,
        timezone="America/New_York",
    )


def _jp_station() -> Station:
    return Station(
        icao="RJTT",
        name="Tokyo Haneda",
        city="Tokyo",
        country="JP",
        lat=35.5494,
        lon=139.7798,
        elevation_m=6.0,
        timezone="Asia/Tokyo",
    )


def _make_c_event(station: Station, local_day: date, polarity: Polarity, center_c: int = 12) -> WeatherEvent:
    temps = list(range(center_c - 6, center_c + 7))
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
        slug="test-v5-beta1",
        title="Test v5-beta1",
        url="https://polymarket.com/event/test-v5-beta1",
        station=station,
        local_date=local_day,
        polarity=polarity,
        unit="C",
        remark_tenths_enabled=(station.country == "US"),
        buckets=buckets,
        neg_risk=True,
        fees_enabled=False,
        active=True,
        discovered_at_utc=datetime(local_day.year, local_day.month, local_day.day, tzinfo=timezone.utc)
        - timedelta(days=2),
    )


def _make_curve_ensemble(
    event: WeatherEvent,
    *,
    hourly_local_fn: Any,
    wn3_payload: dict[str, Any] | None = None,
    mos_day_anchors: dict[str, Any] | None = None,
) -> EnsembleSnapshot:
    tz = ZoneInfo(event.station.timezone)
    day0_local = datetime(event.local_date.year, event.local_date.month, event.local_date.day, 0, 0, tzinfo=tz)
    start_utc = (day0_local - timedelta(hours=12)).astimezone(timezone.utc)
    hours = [start_utc + timedelta(hours=h) for h in range(48)]
    ts_iso = [h.isoformat() for h in hours]

    def _series(offset: float) -> list[float]:
        out = []
        for dt_u in hours:
            loc_h = dt_u.astimezone(tz).hour
            out.append(round(float(hourly_local_fn(loc_h)) + offset, 4))
        return out

    c_e = _series(0.0)
    c_g = _series(0.15)
    c_i = _series(-0.15)
    members = [c_e, c_g, c_i, _series(0.3), _series(-0.3)]
    meta: dict[str, Any] = {
        "model_hourly_means_c": {
            "ecmwf_ifs025": c_e,
            "gfs_seamless": c_g,
            "icon_seamless": c_i,
        },
        "shadow_models": {
            "highres_timestamps_utc": ts_iso,
            "highres": {
                "ecmwf_aifs025_single": {"hourly_c": _series(0.05)},
                "dwd_aicon_global_native": {"hourly_c": _series(-0.05)},
            },
        },
    }
    if wn3_payload is not None:
        meta["weathernext3_gee"] = wn3_payload
    if mos_day_anchors is not None:
        meta["mos_anchors_by_date"] = {event.local_date.isoformat(): mos_day_anchors}
    return EnsembleSnapshot(
        event_id=event.event_id,
        station_icao=event.station.icao,
        fetched_at_utc=start_utc,
        ingested_at_utc=start_utc,
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=len(members),
        hourly_timestamps_utc=hours,
        member_temps_c=members,
        metadata=meta,
    )


def _wn3_payload(
    day_d: date,
    *,
    tmax_mean: float | None = 17.5,
    tmax_p10: float | None = 14.5,
    tmax_p90: float | None = 20.5,
    tmin_mean: float | None = 4.0,
    tmin_p10: float | None = 2.0,
    tmin_p90: float | None = 6.0,
    ing_utc: str = "2026-12-23T12:00:00+00:00",
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "ingestion_time_utc": ing_utc,
    }
    for k, v in (
        ("tmax_mean_c", tmax_mean),
        ("tmax_p10_c", tmax_p10),
        ("tmax_p90_c", tmax_p90),
        ("tmin_mean_c", tmin_mean),
        ("tmin_p10_c", tmin_p10),
        ("tmin_p90_c", tmin_p90),
    ):
        if v is not None:
            entry[k] = v
    return {
        "source": "google_weathernext3_gee",
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "ingestion_time_utc": ing_utc,
        "daily_extremes_c": {day_d.isoformat(): entry},
    }


def _layer2_for(
    eng: EnsembleProbabilityEngine,
    st: Station,
    ev: WeatherEvent,
    ens: EnsembleSnapshot,
    decision_time: datetime,
) -> Any:
    tz = ZoneInfo(st.timezone)
    day_idx = [i for i, ts in enumerate(ens.hourly_timestamps_utc) if ts.astimezone(tz).date() == ev.local_date]
    day_tr = [[tr[i] for i in day_idx] for tr in ens.member_temps_c]
    raw_ext = [max(tr) if ev.polarity == Polarity.HIGHEST else min(tr) for tr in day_tr]
    return eng.evaluate_premarket_layer2(
        station=st,
        event=ev,
        ensemble=ens,
        day_indices=day_idx,
        day_trajectories=day_tr,
        raw_extremes_c=raw_ext,
        decision_time=decision_time,
        recent_bias_obs=(),
        global_bias_obs=(),
    )


def test_v5_beta1_manifest_defaults_and_live_warmstart_isolation() -> None:
    m_wn3 = v4_6_2b_wn3_model_manifest()
    m_live = v4_6_2b_aicon_wn3_model_manifest()
    m_v5 = v5_beta1_model_manifest()

    assert m_v5.model_version == "emos-phys-ai-v5-beta1"
    assert m_v5.is_active is False
    assert builtin_opt_in_model_manifest("emos-phys-ai-v5-beta1") is not None

    # LIVE warmstart file path is strictly untouched and identical across all WN3 models
    assert m_v5.config_json["wn3_gee_warmstart_path"] == m_live.config_json["wn3_gee_warmstart_path"]
    assert m_v5.config_json["wn3_c2_dtr_warmstart_path"] == "data/models/gee_wn3_0p05deg_dtr_c2_warmstart_2026-12-22.json"

    # Base/LIVE manifests keep all v5-beta1 flags disabled
    for cfg in (V4_6_2B_CANONICAL_CONFIG, m_wn3.config_json, m_live.config_json):
        assert not cfg.get("enable_wn3_tail_guard", False)
        assert not cfg.get("enable_us_midnight_cold_front_anchor_guard", False)
        assert cfg.get("wn3_c2_dtr_warmstart_path") is None

    # v5-beta1 keeps HIGHEST WN3 weight at exact LIVE 0.50 and upgrades LOWEST to 0.62
    assert m_v5.config_json["wn3_gee_weights"] == {"HIGHEST": 0.50, "LOWEST": 0.62}
    assert m_v5.config_json["post_wn3_ar1_phi_by_polarity"] == {"HIGHEST": 0.0, "LOWEST": 0.18}
    assert m_v5.config_json["enable_wn3_tail_guard"] is True
    assert m_v5.config_json["wn3_tail_guard_tau"] == pytest.approx(0.75)
    assert m_v5.config_json["wn3_tail_guard_polarities"] == ["HIGHEST"]
    assert m_v5.config_json["enable_us_midnight_cold_front_anchor_guard"] is True


def test_wn3_one_sided_tail_guard_widens_only_highest_never_compresses_and_nan_fallbacks() -> None:
    st = _jp_station()
    day_d = date(2026, 12, 24)
    ev_hi = _make_c_event(st, day_d, Polarity.HIGHEST, center_c=15)
    ev_lo = _make_c_event(st, day_d, Polarity.LOWEST, center_c=5)
    t_pre = datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc)  # 23:00 JST D-1

    diurnal = lambda h: 10.0 - 5.0 * math.cos(2.0 * math.pi * (h - 5) / 24.0)

    cfg_live = {
        **v4_6_2b_aicon_wn3_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
    }
    cfg_v5 = {
        **v5_beta1_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
        "wn3_c2_dtr_warmstart_path": None,
    }
    eng_live = EnsembleProbabilityEngine.from_model_config(cfg_live)
    eng_v5 = EnsembleProbabilityEngine.from_model_config(cfg_v5)

    # 1. Wide spread (6.0 C -> 0.75 * 6.0 / 2.5631 = 1.7557 C > sigma_M0): widens sigma_c, keeps mu_c identical!
    ens_wide = _make_curve_ensemble(
        ev_hi,
        hourly_local_fn=diurnal,
        wn3_payload=_wn3_payload(day_d, tmax_mean=15.2, tmax_p10=12.2, tmax_p90=18.2),
    )
    l_live_w = _layer2_for(eng_live, st, ev_hi, ens_wide, t_pre)
    l_v5_w = _layer2_for(eng_v5, st, ev_hi, ens_wide, t_pre)
    assert l_v5_w.mu_c == pytest.approx(l_live_w.mu_c, abs=1e-12)
    expected_guard = 0.75 * (6.0 / 2.5631031310892007)
    assert expected_guard > l_live_w.sigma_c
    assert l_v5_w.sigma_c == pytest.approx(expected_guard, abs=1e-9)

    # 2. Calm spread (1.0 C -> 0.29 C < sigma_M0): NEVER compresses, strict bitwise 0-diff!
    ens_calm = _make_curve_ensemble(
        ev_hi,
        hourly_local_fn=diurnal,
        wn3_payload=_wn3_payload(day_d, tmax_mean=15.2, tmax_p10=14.7, tmax_p90=15.7),
    )
    p_live_c = eng_live.compute_probabilities(st, ev_hi, ens_calm, clock=VirtualClock(t_pre))
    p_v5_c = eng_v5.compute_probabilities(st, ev_hi, ens_calm, clock=VirtualClock(t_pre))
    assert [b.fair_probability for b in p_v5_c.buckets] == [b.fair_probability for b in p_live_c.buckets]

    # 3. Missing / NaN p10/p90: strict bitwise 0-diff fallback!
    for bad_payload in (
        _wn3_payload(day_d, tmax_mean=15.2, tmax_p10=None, tmax_p90=None),
        _wn3_payload(day_d, tmax_mean=15.2, tmax_p10=14.0, tmax_p90=float("nan")),
        None,
    ):
        ens_bad = _make_curve_ensemble(ev_hi, hourly_local_fn=diurnal, wn3_payload=bad_payload)
        p_l = eng_live.compute_probabilities(st, ev_hi, ens_bad, clock=VirtualClock(t_pre))
        p_v = eng_v5.compute_probabilities(st, ev_hi, ens_bad, clock=VirtualClock(t_pre))
        assert [b.fair_probability for b in p_v.buckets] == [b.fair_probability for b in p_l.buckets]

    # 4. LOWEST polarity with wide spread (6.0 C): Tail-Guard is HIGHEST ONLY -> sigma_c unchanged vs LIVE!
    ens_lo_wide = _make_curve_ensemble(
        ev_lo,
        hourly_local_fn=diurnal,
        wn3_payload=_wn3_payload(day_d, tmin_mean=5.0, tmin_p10=2.0, tmin_p90=8.0),
    )
    l_live_lo = _layer2_for(eng_live, st, ev_lo, ens_lo_wide, t_pre)
    l_v5_lo = _layer2_for(eng_v5, st, ev_lo, ens_lo_wide, t_pre)
    assert l_v5_lo.sigma_c == pytest.approx(l_live_lo.sigma_c, abs=1e-12)


def test_us_midnight_cold_front_anchor_guard_fires_only_on_true_midnight_drop() -> None:
    st_us = _us_station()
    day_d = date(2026, 12, 24)
    ev_us = _make_c_event(st_us, day_d, Polarity.HIGHEST, center_c=16)
    # 2026-12-24 00:00 EST == 2026-12-24 05:00Z -> test at 04:00Z (23:00 EST D-1)
    t_pre = datetime(2026, 12, 24, 4, 0, tzinfo=timezone.utc)

    cfg_live = {
        **v4_6_2b_aicon_wn3_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
    }
    cfg_v5 = {
        **v5_beta1_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
        "wn3_c2_dtr_warmstart_path": None,
        "enable_wn3_tail_guard": False,  # isolate Cold-Front Guard
    }
    eng_live = EnsembleProbabilityEngine.from_model_config(cfg_live)
    eng_v5 = EnsembleProbabilityEngine.from_model_config(cfg_v5)

    # Case A (KATL Dec 24 cold front): peak @00h local = 17.5C, daytime 09..18 = 7.5C (drop 10C >= 2C).
    # Daytime-only NBP/NWS say 7.2C; hourly 24h LAMP says 17.2C.
    cold_front_curve = lambda h: 17.5 - 0.8 * min(h, 12)
    anchors_cf = {
        "nbp_high_c": 7.2,
        "nbp_high_p50_c": 7.2,
        "nbp_high_p10_c": 5.5,
        "nbp_high_p90_c": 9.0,
        "nws_point_high_c": 7.8,
        "lamp_high_c": 17.2,
    }
    ens_cf = _make_curve_ensemble(ev_us, hourly_local_fn=cold_front_curve, mos_day_anchors=anchors_cf)
    l_live_cf = _layer2_for(eng_live, st_us, ev_us, ens_cf, t_pre)
    l_v5_cf = _layer2_for(eng_v5, st_us, ev_us, ens_cf, t_pre)
    # LIVE gets dragged down ~1C by daytime NBP/NWS; v5-beta1 keeps LAMP and eliminates cold drag!
    assert l_v5_cf.mu_c - l_live_cf.mu_c > 0.70

    # Case B (23h warm front — MUST NOT trigger! NBP/NWS capture evening warmth while short LAMP misses it):
    warm_front_23h = lambda h: 10.0 + 0.35 * h  # peaks at 23h (~18.05C), daytime max @18h = 16.3C
    ens_wf23 = _make_curve_ensemble(
        ev_us,
        hourly_local_fn=warm_front_23h,
        mos_day_anchors={"nbp_high_c": 17.5, "nws_point_high_c": 17.5, "lamp_high_c": 13.5},
    )
    p_live_wf = eng_live.compute_probabilities(st_us, ev_us, ens_wf23, clock=VirtualClock(t_pre))
    p_v5_wf = eng_v5.compute_probabilities(st_us, ev_us, ens_wf23, clock=VirtualClock(t_pre))
    assert [b.fair_probability for b in p_v5_wf.buckets] == [b.fair_probability for b in p_live_wf.buckets]

    # Case C (normal afternoon peak @14h — MUST NOT trigger!):
    normal_curve = lambda h: 12.0 - 5.0 * math.cos(2.0 * math.pi * (h - 5) / 24.0)
    ens_norm = _make_curve_ensemble(ev_us, hourly_local_fn=normal_curve, mos_day_anchors=anchors_cf)
    p_live_n = eng_live.compute_probabilities(st_us, ev_us, ens_norm, clock=VirtualClock(t_pre))
    p_v5_n = eng_v5.compute_probabilities(st_us, ev_us, ens_norm, clock=VirtualClock(t_pre))
    assert [b.fair_probability for b in p_v5_n.buckets] == [b.fair_probability for b in p_live_n.buckets]


def test_isolated_sidecar_dtr_warmstart_and_lesson_c1_intraday_continuity(tmp_path: Path) -> None:
    """Sidecar DTR warmstart works on cold LOWEST station without touching LIVE warmstart; Lesson C-1 holds."""
    st = _jp_station()
    day_d = date(2026, 12, 24)
    ev_lo = _make_c_event(st, day_d, Polarity.LOWEST, center_c=5)
    t_pre = datetime(2026, 12, 23, 14, 55, tzinfo=timezone.utc)   # 23:55 JST D-1
    t_intra = datetime(2026, 12, 23, 15, 5, tzinfo=timezone.utc)  # 00:05 JST D

    # Build temporary isolated sidecar with 45 causal LOWEST rows (strong negative DTR slope)
    obs_rows = []
    for st_k in ("EDDM", "KORD", "NZWN", "RKSI", "ZBAA"):
        for age in range(1, 10):
            ld = day_d - timedelta(days=age)
            dtr = 4.0 + (age % 5) * 3.0
            sp = 2.0 + (age % 3) * 0.8
            err = -0.20 * (dtr - 10.0) - 0.10 * (sp - 2.8)
            obs_rows.append(
                {
                    "station_icao": st_k,
                    "polarity": "LOWEST",
                    "local_date": ld.isoformat(),
                    "err_c": round(err, 4),
                    "dtr_c": dtr,
                    "spread_c": sp,
                    "observed_at_utc": datetime(ld.year, ld.month, ld.day, 14, 59, 59, tzinfo=timezone.utc).isoformat(),
                }
            )
    sidecar = tmp_path / "dtr_sidecar.json"
    sidecar.write_text(json.dumps({"observations": obs_rows}), encoding="utf-8")

    diurnal = lambda h: 10.0 - 5.0 * math.cos(2.0 * math.pi * (h - 5) / 24.0)
    ens = _make_curve_ensemble(
        ev_lo,
        hourly_local_fn=diurnal,
        wn3_payload=_wn3_payload(day_d, tmax_mean=19.0, tmin_mean=3.0, tmin_p10=1.0, tmin_p90=5.0),
    )

    cfg_v5 = {
        **v5_beta1_model_manifest().config_json,
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
        "wn3_gee_warmstart_path": None,
        "wn3_c2_dtr_warmstart_path": str(sidecar),
    }
    cfg_v5_no_sidecar = {**cfg_v5, "wn3_c2_dtr_warmstart_path": None}
    eng_with_sc = EnsembleProbabilityEngine.from_model_config(cfg_v5)
    eng_with_sc.prewarm_warmstart_caches()
    eng_no_sc = EnsembleProbabilityEngine.from_model_config(cfg_v5_no_sidecar)

    # With sidecar (n=45, lambda_prior=200), cold station RJTT gets a genuine well-shrunk negative DTR shift
    l_sc = _layer2_for(eng_with_sc, st, ev_lo, ens, t_pre)
    l_no = _layer2_for(eng_no_sc, st, ev_lo, ens, t_pre)
    assert l_sc.mu_c < l_no.mu_c - 0.08
    assert l_sc.post_blend_shift_c < l_no.post_blend_shift_c - 0.08

    # Lesson C-1 midnight continuity (23:55 -> 00:05 local): no zeroing or doubling of shift!
    p_pre = eng_with_sc.compute_probabilities(st, ev_lo, ens, clock=VirtualClock(t_pre))
    metar_0005 = MetarObservation(
        station_icao="RJTT",
        observed_at_utc=datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 23, 15, 2, tzinfo=timezone.utc),
        raw_report="METAR RJTT 231500Z 00000KT CAVOK 08/02 Q1018",
        whole_temp_c=8,
        temp_c=8.0,
        is_routine=True,
    )
    p_intra = eng_with_sc.compute_probabilities(
        st, ev_lo, ens, intraday_metars=[metar_0005], clock=VirtualClock(t_intra)
    )
    centers = [float(i - 1) for i in range(len(ev_lo.buckets))]
    mu_pre = sum(b.fair_probability * c for b, c in zip(p_pre.buckets, centers))
    mu_intra = sum(b.fair_probability * c for b, c in zip(p_intra.buckets, centers))
    assert abs(mu_intra - mu_pre) < 0.45
