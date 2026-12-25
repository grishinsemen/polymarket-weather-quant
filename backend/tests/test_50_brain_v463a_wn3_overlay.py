"""Unit, isolation, temporal-integrity, and 0-diff parity tests for emos-phys-ai-v4.6.3a+wn3."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.feeds.weathernext import (
    WN3_GEE_COLLECTION_0P05DEG,
    WN3_GEE_COLLECTION_0P1DEG,
    WeatherNextGeeShadowFeed,
)
from weather_quant.probability.engine import (
    GEE_WN3_SLOT_NAME,
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    extract_wn3_gee_extreme_c,
)
from weather_quant.probability.manifests import (
    builtin_opt_in_model_manifest,
    v4_6_3a_model_manifest,
    v4_6_3a_wn3_model_manifest,
)


def _station(icao: str = "KLGA", country: str = "US", tz: str = "America/New_York") -> Station:
    return Station(
        icao=icao,
        name=icao,
        city=icao,
        country=country,
        lat=40.777,
        lon=-73.873,
        elevation_m=7.0,
        timezone=tz,
    )


def _make_event(station: Station, local_day: date, polarity: Polarity = Polarity.HIGHEST) -> WeatherEvent:
    temps = [8, 9, 10, 11, 12, 13, 14]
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
        slug="test-wn3",
        title="Test WN3 Event",
        url="https://polymarket.com/event/test-wn3",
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
        - timedelta(days=1),
    )


def _make_ensemble(
    event: WeatherEvent,
    *,
    wn3_payload: dict[str, Any] | None = None,
) -> EnsembleSnapshot:
    base = datetime(event.local_date.year, event.local_date.month, event.local_date.day, 0, 0, tzinfo=timezone.utc)
    hours = [base + timedelta(hours=h) for h in range(24)]
    ts_iso = [h.isoformat() for h in hours]

    def _curve(peak: float) -> list[float]:
        return [round(peak - 4.0 + 4.0 * (1.0 - abs((h - 14) / 14.0)), 3) for h in range(24)]

    c_e = _curve(11.0)
    c_g = _curve(11.5)
    c_i = _curve(10.8)
    members = [c_e, c_g, c_i, [v + 0.3 for v in c_e], [v - 0.3 for v in c_i]]
    meta: dict[str, Any] = {
        "model_hourly_means_c": {
            "ecmwf_ifs025": c_e,
            "gfs_seamless": c_g,
            "icon_seamless": c_i,
        },
        "shadow_models": {
            "highres_timestamps_utc": ts_iso,
            "highres": {
                "ecmwf_aifs025_single": {"hourly_c": _curve(11.2)},
                "dwd_aicon_global_native": {"hourly_c": _curve(11.1)},
            },
        },
    }
    if wn3_payload is not None:
        meta["weathernext3_gee"] = wn3_payload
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


def _write_warmstart(path: Path, *, station_icao: str, region3: str, target_day: date) -> None:
    obs = []
    # 10 strictly prior days with systematic +0.60C warm bias (actual = wn3 + 0.60)
    for delta in range(1, 11):
        d = target_day - timedelta(days=delta)
        obs.append(
            {
                "station_icao": station_icao,
                "region3": region3,
                "polarity": "HIGHEST",
                "local_date": d.isoformat(),
                "err_c": 0.60,
                "observed_at_utc": datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=timezone.utc).isoformat(),
            }
        )
    # Also include a future date (target_day itself) with extreme +99C error to verify strict causal filter
    obs.append(
        {
            "station_icao": station_icao,
            "region3": region3,
            "polarity": "HIGHEST",
            "local_date": target_day.isoformat(),
            "err_c": 99.0,
            "observed_at_utc": datetime(target_day.year, target_day.month, target_day.day, 23, 59, 59, tzinfo=timezone.utc).isoformat(),
        }
    )
    payload = {
        "schema_version": 1,
        "slot": GEE_WN3_SLOT_NAME,
        "regional_prior_bias_c": {f"{region3}_HIGHEST": 0.40},
        "observations": obs,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_bitwise_zero_diff_when_wn3_weight_zero_or_disabled(tmp_path: Path) -> None:
    st = _station("KLGA", "US", "UTC")
    day = date(2026, 12, 18)
    ev = _make_event(st, day, Polarity.HIGHEST)
    ws_path = tmp_path / "wn3_ws.json"
    _write_warmstart(ws_path, station_icao="KLGA", region3="US", target_day=day)

    wn3_payload = {
        "source": "google_weathernext3_gee",
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "ingestion_time_utc": datetime(2026, 12, 17, 22, 0, tzinfo=timezone.utc).isoformat(),
        "daily_extremes_c": {
            day.isoformat(): {
                "tmax_mean_c": 14.0,
                "tmin_mean_c": 5.0,
                "ingestion_time_utc": datetime(2026, 12, 17, 22, 0, tzinfo=timezone.utc).isoformat(),
            }
        },
    }
    ens = _make_ensemble(ev, wn3_payload=wn3_payload)
    clock = VirtualClock(datetime(2026, 12, 17, 23, 0, tzinfo=timezone.utc))

    base_cfg = dict(v4_6_3a_model_manifest().config_json)
    base_cfg["warmstart_bias_path"] = None
    base_cfg["enable_layer0_warmstart"] = False

    eng_base = EnsembleProbabilityEngine.from_model_config(base_cfg)
    eng_w0 = EnsembleProbabilityEngine.from_model_config(
        {
            **base_cfg,
            "enable_wn3_gee_overlay": True,
            "wn3_gee_weight": 0.0,
            "wn3_gee_warmstart_path": str(ws_path),
        }
    )
    eng_off = EnsembleProbabilityEngine.from_model_config(
        {
            **base_cfg,
            "enable_wn3_gee_overlay": False,
            "wn3_gee_weight": 0.50,
            "wn3_gee_warmstart_path": str(ws_path),
        }
    )

    s_base = eng_base.compute_probabilities(st, ev, ens, clock=clock)
    s_w0 = eng_w0.compute_probabilities(st, ev, ens, clock=clock)
    s_off = eng_off.compute_probabilities(st, ev, ens, clock=clock)

    assert [b.fair_probability for b in s_w0.buckets] == [b.fair_probability for b in s_base.buckets]
    assert [b.fair_probability for b in s_off.buckets] == [b.fair_probability for b in s_base.buckets]


def test_wn3_slot_isolation_and_regional_prior_fallback(tmp_path: Path) -> None:
    st_warm = _station("KLGA", "US", "UTC")
    st_cold = _station("KORD", "US", "UTC")
    day = date(2026, 12, 18)
    ws_path = tmp_path / "wn3_ws.json"
    _write_warmstart(ws_path, station_icao="KLGA", region3="US", target_day=day)

    base_cfg = dict(v4_6_3a_model_manifest().config_json)
    base_cfg["warmstart_bias_path"] = None
    base_cfg["enable_layer0_warmstart"] = False
    eng = EnsembleProbabilityEngine.from_model_config(
        {
            **base_cfg,
            "enable_wn3_gee_overlay": True,
            "wn3_gee_weight": 0.50,
            "wn3_gee_warmstart_path": str(ws_path),
        }
    )

    # Verify base history list is NEVER mutated or polluted with foreign warmstart dates
    base_recent: list[DailyBiasObservation] = []
    base_global: list[DailyBiasObservation] = []
    dec_t = datetime(2026, 12, 17, 23, 0, tzinfo=timezone.utc)

    # Warm station KLGA uses its isolated 10d history (+0.60C) shrunk toward regional median (+0.60C)
    b_warm = eng._compute_wn3_gee_bias_c(
        station=st_warm,
        polarity=Polarity.HIGHEST,
        event_local_date=day,
        decision_time=dec_t,
        recent_bias_obs=base_recent,
        global_bias_obs=base_global,
    )
    assert abs(b_warm - 0.60) < 1e-3  # future +99.0C row was strictly ignored!

    # Cold station KORD (0 station rows) falls back cleanly to causal US regional prior (+0.60C from KLGA rows)
    b_cold = eng._compute_wn3_gee_bias_c(
        station=st_cold,
        polarity=Polarity.HIGHEST,
        event_local_date=day,
        decision_time=dec_t,
        recent_bias_obs=base_recent,
        global_bias_obs=base_global,
    )
    assert abs(b_cold - 0.60) < 1e-3

    # Unknown region with 0 rows falls back to static regional_prior_bias_c or 0.0
    st_eu = _station("EDDM", "DE", "UTC")
    b_eu = eng._compute_wn3_gee_bias_c(
        station=st_eu,
        polarity=Polarity.HIGHEST,
        event_local_date=day,
        decision_time=dec_t,
        recent_bias_obs=base_recent,
        global_bias_obs=base_global,
    )
    assert b_eu == 0.0
    assert base_recent == []
    assert base_global == []


def test_extract_wn3_rejects_future_ingestion_time() -> None:
    st = _station("KLGA", "US", "UTC")
    day = date(2026, 12, 18)
    ev = _make_event(st, day, Polarity.HIGHEST)
    ens = _make_ensemble(
        ev,
        wn3_payload={
            "collection_id": WN3_GEE_COLLECTION_0P05DEG,
            "ingestion_time_utc": datetime(2026, 12, 18, 2, 0, tzinfo=timezone.utc).isoformat(),
            "daily_extremes_c": {
                day.isoformat(): {
                    "tmax_mean_c": 13.5,
                    "ingestion_time_utc": datetime(2026, 12, 18, 2, 0, tzinfo=timezone.utc).isoformat(),
                }
            },
        },
    )
    # Decision at 2026-12-17 23:00Z -> strictly before ingestion_time_utc -> must return None!
    assert (
        extract_wn3_gee_extreme_c(
            ens,
            day,
            "UTC",
            Polarity.HIGHEST,
            decision_time_utc=datetime(2026, 12, 17, 23, 0, tzinfo=timezone.utc),
        )
        is None
    )
    # Decision at 2026-12-18 03:00Z -> after ingestion_time_utc -> returns 13.5
    assert (
        extract_wn3_gee_extreme_c(
            ens,
            day,
            "UTC",
            Polarity.HIGHEST,
            decision_time_utc=datetime(2026, 12, 18, 3, 0, tzinfo=timezone.utc),
        )
        == 13.5
    )


def test_manifests_opt_in_invariants() -> None:
    m_3a = v4_6_3a_model_manifest()
    m_wn3 = builtin_opt_in_model_manifest("emos-phys-ai-v4.6.3a+wn3")
    assert m_wn3 is not None
    assert m_wn3.model_version == "emos-phys-ai-v4.6.3a+wn3"
    assert m_wn3.is_active is False
    assert m_wn3.config_json["enable_wn3_gee_overlay"] is True
    assert m_wn3.config_json["wn3_gee_weight"] == 0.50
    assert m_wn3.config_json["wn3_gee_bias_half_life_days"] == 8.0
    # Base v4.6.3a untouched
    assert not m_3a.config_json.get("enable_wn3_gee_overlay", False)


def test_weathernext_feed_timeout_triggers_cooldown() -> None:
    st = _station("KLGA", "US", "America/New_York")
    clock = VirtualClock(datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc))
    feed = WeatherNextGeeShadowFeed(
        clock=clock,
        enabled=True,
        rpc_timeout_seconds=1.0,
        failure_cooldown_minutes=20,
    )

    def _slow_fetch(*_args: Any, **_kwargs: Any) -> dict[str, dict[str, Any]]:
        time.sleep(1.5)
        return {"KLGA": {"hourly_temp_c": {}}}

    feed.fetch_batch_sync = _slow_fetch  # type: ignore[method-assign]
    res = asyncio.run(feed.get_shadow_payload(st, stations_batch=[st]))
    assert res == {}
    assert feed.enriched_icaos == frozenset()
    assert feed._in_cooldown(feed.collection_id, clock.now())


def test_weathernext_feed_disables_0p1deg_fallback_by_default_and_engine_rejects_non_0p05deg() -> None:
    st = _station("KLGA", "US", "UTC")
    day = date(2026, 12, 18)
    ev = _make_event(st, day, Polarity.HIGHEST)
    clock = VirtualClock(datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc))

    calls: list[str] = []
    feed = WeatherNextGeeShadowFeed(clock=clock, enabled=True, failure_cooldown_minutes=20)
    assert feed.fallback_collection_id is None

    def _empty_fetch(*_args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
        calls.append(str(kwargs.get("collection_id")))
        return {}

    feed.fetch_batch_sync = _empty_fetch  # type: ignore[method-assign]
    res = asyncio.run(feed.get_shadow_payload(st, stations_batch=[st]))
    assert res == {}
    # Strictly 1 RPC call to 0p05deg (no sequential retry on 0p1deg) + immediate 20m negative-TTL cooldown
    assert calls == [WN3_GEE_COLLECTION_0P05DEG]
    assert feed._in_cooldown(WN3_GEE_COLLECTION_0P05DEG, clock.now())

    # extract_wn3_gee_extreme_c strictly rejects 0p1deg or missing collection_id
    for bad_cid in (WN3_GEE_COLLECTION_0P1DEG, None, ""):
        payload: dict[str, Any] = {
            "ingestion_time_utc": datetime(2026, 12, 18, 2, 0, tzinfo=timezone.utc).isoformat(),
            "daily_extremes_c": {day.isoformat(): {"tmax_mean_c": 14.2}},
        }
        if bad_cid is not None:
            payload["collection_id"] = bad_cid
        ens_bad = _make_ensemble(ev, wn3_payload=payload)
        assert (
            extract_wn3_gee_extreme_c(
                ens_bad,
                day,
                "UTC",
                Polarity.HIGHEST,
                decision_time_utc=datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc),
            )
            is None
        )


def test_c1_intraday_midnight_continuity_preserves_wn3_delta_and_zero_diff_v462b(tmp_path: Path) -> None:
    """23:55 -> 00:05 local transition with 1 neutral Routine METAR must neither erase nor double Δ_wn3; v4.6.2b & w=0 stay bitwise 0-diff."""
    from weather_quant.domain.models import MetarObservation
    from weather_quant.probability.manifests import V4_6_2B_CANONICAL_CONFIG

    st = _station("EDDM", "DE", "UTC")
    day = date(2026, 12, 18)
    ev = _make_event(st, day, Polarity.HIGHEST)

    # Strong +4.0C WN3 signal over base (~11.0C -> ~15.0C, so Δ_wn3 ≈ +2.0C at w=0.50)
    wn3_payload = {
        "source": "google_weathernext3_gee",
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "ingestion_time_utc": datetime(2026, 12, 17, 22, 0, tzinfo=timezone.utc).isoformat(),
        "daily_extremes_c": {
            day.isoformat(): {
                "tmax_mean_c": 15.0,
                "tmin_mean_c": 7.0,
                "ingestion_time_utc": datetime(2026, 12, 17, 22, 0, tzinfo=timezone.utc).isoformat(),
            }
        },
    }
    ens_base = _make_ensemble(ev, wn3_payload=None)
    # Add icon_d2 and dwd_icon_d2_eps_ensemble_mean to verify D0 replacement in intraday_nowcast
    base_meta = dict(ens_base.metadata or {})
    sh_hr = dict((base_meta.get("shadow_models") or {}).get("highres") or {})
    sh_hr["icon_d2"] = {"hourly_c": [7.0 + 4.0 * (1.0 - abs((h - 14) / 14.0)) for h in range(24)]}
    sh_hr["dwd_icon_d2_eps_ensemble_mean"] = {
        "hourly_c": [8.2 + 4.0 * (1.0 - abs((h - 14) / 14.0)) for h in range(24)]
    }
    sh_copy = dict(base_meta["shadow_models"])
    sh_copy["highres"] = sh_hr
    base_meta["shadow_models"] = sh_copy
    ens_no_wn3 = ens_base.model_copy(update={"metadata": base_meta})
    ens_with_wn3 = ens_no_wn3.model_copy(
        update={"metadata": {**base_meta, "weathernext3_gee": wn3_payload}}
    )

    # 1 neutral Routine METAR at 00:05 UTC matching the early-morning curve (~9.0C)
    metar_0005 = MetarObservation(
        station_icao="EDDM",
        observed_at_utc=datetime(2026, 12, 18, 0, 5, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 18, 0, 6, tzinfo=timezone.utc),
        temp_c=9.0,
        whole_temp_c=9,
        raw_report="METAR EDDM 180005Z 00000KT CAVOK 09/05 Q1015",
        is_routine=True,
    )
    clock_pre = VirtualClock(datetime(2026, 12, 17, 23, 55, tzinfo=timezone.utc))
    clock_intra = VirtualClock(datetime(2026, 12, 18, 0, 10, tzinfo=timezone.utc))

    def _expected_c(snap: Any) -> float:
        centers = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]
        return sum(b.fair_probability * c for b, c in zip(snap.buckets, centers))

    cfg_3a = {
        **dict(v4_6_3a_model_manifest().config_json),
        "warmstart_bias_path": None,
        "enable_layer0_warmstart": False,
    }
    cfg_3a_wn3 = {
        **cfg_3a,
        "enable_wn3_gee_overlay": True,
        "wn3_gee_weight": 0.50,
        "wn3_gee_warmstart_path": str(tmp_path / "missing_ws.json"),
    }
    cfg_3a_w0 = {**cfg_3a_wn3, "wn3_gee_weight": 0.0}
    cfg_2b = {**dict(V4_6_2B_CANONICAL_CONFIG), "warmstart_bias_path": None}

    eng_3a = EnsembleProbabilityEngine.from_model_config(cfg_3a)
    eng_3a_wn3 = EnsembleProbabilityEngine.from_model_config(cfg_3a_wn3)
    eng_3a_w0 = EnsembleProbabilityEngine.from_model_config(cfg_3a_w0)
    eng_2b = EnsembleProbabilityEngine.from_model_config(cfg_2b)

    # 1) Continuity across 23:55 -> 00:05 local for v4.6.3a+wn3
    p_pre_base = eng_3a.compute_probabilities(st, ev, ens_with_wn3, clock=clock_pre)
    p_pre_wn3 = eng_3a_wn3.compute_probabilities(st, ev, ens_with_wn3, clock=clock_pre)
    p_intra_base = eng_3a.compute_probabilities(
        st, ev, ens_with_wn3, intraday_metars=[metar_0005], clock=clock_intra
    )
    p_intra_wn3 = eng_3a_wn3.compute_probabilities(
        st, ev, ens_with_wn3, intraday_metars=[metar_0005], clock=clock_intra
    )

    pre_shift = _expected_c(p_pre_wn3) - _expected_c(p_pre_base)
    intra_shift = _expected_c(p_intra_wn3) - _expected_c(p_intra_base)
    assert pre_shift > 0.8
    # Intraday shift must retain WN3 signal (no collapse to 0 and no doubling)
    assert intra_shift > 0.5 * pre_shift
    assert intra_shift < 1.35 * pre_shift
    assert abs(_expected_c(p_intra_wn3) - _expected_c(p_pre_wn3)) < 0.75

    # 2) Bitwise 0-diff for v4.6.3a at wn3_gee_weight=0.0 (both premarket and intraday)
    p_pre_w0 = eng_3a_w0.compute_probabilities(st, ev, ens_with_wn3, clock=clock_pre)
    p_intra_w0 = eng_3a_w0.compute_probabilities(
        st, ev, ens_with_wn3, intraday_metars=[metar_0005], clock=clock_intra
    )
    assert [b.fair_probability for b in p_pre_w0.buckets] == [b.fair_probability for b in p_pre_base.buckets]
    assert [b.fair_probability for b in p_intra_w0.buckets] == [b.fair_probability for b in p_intra_base.buckets]

    # 3) Bitwise 0-diff for LIVE v4.6.2b (both premarket and intraday, with or without WN3 + dwd_icon_d2_eps)
    ens_2b_clean = ens_base.model_copy(
        update={
            "metadata": {
                **dict(ens_base.metadata or {}),
                "shadow_models": {
                    **dict((ens_base.metadata or {})["shadow_models"]),
                    "highres": {
                        k: v
                        for k, v in sh_hr.items()
                        if k != "dwd_icon_d2_eps_ensemble_mean"
                    },
                },
            }
        }
    )
    assert [b.fair_probability for b in eng_2b.compute_probabilities(st, ev, ens_2b_clean, clock=clock_pre).buckets] == [
        b.fair_probability for b in eng_2b.compute_probabilities(st, ev, ens_with_wn3, clock=clock_pre).buckets
    ]
    assert [
        b.fair_probability
        for b in eng_2b.compute_probabilities(st, ev, ens_2b_clean, intraday_metars=[metar_0005], clock=clock_intra).buckets
    ] == [
        b.fair_probability
        for b in eng_2b.compute_probabilities(st, ev, ens_with_wn3, intraday_metars=[metar_0005], clock=clock_intra).buckets
    ]


def test_c2_online_wn3_history_uses_local_midnight_not_fetched_at_and_guards_d2_tail() -> None:
    from weather_quant.domain.models import MetarObservation
    from weather_quant.probability.engine import build_daily_bias_observations_from_history

    st = _station("NZWN", "NZ", "Pacific/Auckland")
    hist_day = date(2026, 12, 17)
    target_day = date(2026, 12, 18)
    ev_hist = _make_event(st, hist_day, Polarity.HIGHEST)

    # Local midnight for 2026-12-17 in Pacific/Auckland (UTC+13) is 2026-12-16 11:00Z.
    # Open-Meteo fetched_at_utc = 08:00Z; WN3 was enriched later at 09:30Z (still strictly <= 11:00Z local midnight!).
    base_utc = datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)
    hours_full = [base_utc + timedelta(hours=h) for h in range(24)]
    hourly_wn3_full = {ts.isoformat(): {"mean": 18.0 + (h % 6) * 0.5} for h, ts in enumerate(hours_full)}

    ens_hist = EnsembleSnapshot(
        event_id=ev_hist.event_id,
        station_icao="NZWN",
        fetched_at_utc=datetime(2026, 12, 16, 8, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 16, 9, 35, tzinfo=timezone.utc),
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=3,
        hourly_timestamps_utc=hours_full,
        member_temps_c=[[19.0] * 24, [19.5] * 24, [18.5] * 24],
        metadata={
            "weathernext3_gee": {
                "source": "google_weathernext3_gee",
                "collection_id": WN3_GEE_COLLECTION_0P05DEG,
                "init_time_utc": datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc).isoformat(),
                "ingestion_time_utc": datetime(2026, 12, 16, 9, 30, tzinfo=timezone.utc).isoformat(),
                "hourly_temp_c": hourly_wn3_full,
            }
        },
    )
    metars = [
        MetarObservation(
            station_icao="NZWN",
            observed_at_utc=base_utc + timedelta(hours=h * 2),
            ingested_at_utc=base_utc + timedelta(hours=h * 2, minutes=1),
            temp_c=19.0 + (h % 3),
            whole_temp_c=19 + (h % 3),
            raw_report="METAR NZWN ...",
            is_routine=True,
        )
        for h in range(8)
    ]

    obs_list = build_daily_bias_observations_from_history(
        station=st,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        ensembles=[ens_hist],
        metars=metars,
        before_local_date=target_day,
        window_days=30,
        decision_time_utc=datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc),
        use_shadow_phys_ai=True,
        select_freshest_premarket=True,
        include_wn3_gee_slot=True,
    )
    assert len(obs_list) == 1
    assert obs_list[0].shadow_extremes_c is not None
    assert obs_list[0].shadow_extremes_c[GEE_WN3_SLOT_NAME] == pytest.approx(20.5)

    # 01:00 local (12:00Z <= 13:00Z = 02:00 local day_cutoffs[d]) must be accepted
    ens_01_local = ens_hist.model_copy(
        update={
            "metadata": {
                "weathernext3_gee": {
                    **ens_hist.metadata["weathernext3_gee"],
                    "ingestion_time_utc": datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc).isoformat(),
                }
            }
        }
    )
    obs_01 = build_daily_bias_observations_from_history(
        station=st,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        ensembles=[ens_01_local],
        metars=metars,
        before_local_date=target_day,
        window_days=30,
        decision_time_utc=datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc),
        use_shadow_phys_ai=True,
        select_freshest_premarket=True,
        include_wn3_gee_slot=True,
    )
    assert len(obs_01) == 1
    assert obs_01[0].shadow_extremes_c is not None
    assert obs_01[0].shadow_extremes_c[GEE_WN3_SLOT_NAME] == pytest.approx(20.5)

    # Post-02:00 local ingestion_time_utc (13:30Z > 13:00Z = 02:00 local) must be rejected
    ens_post_02 = ens_hist.model_copy(
        update={
            "metadata": {
                "weathernext3_gee": {
                    **ens_hist.metadata["weathernext3_gee"],
                    "ingestion_time_utc": datetime(2026, 12, 16, 13, 30, tzinfo=timezone.utc).isoformat(),
                }
            }
        }
    )
    obs_post = build_daily_bias_observations_from_history(
        station=st,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        ensembles=[ens_post_02],
        metars=metars,
        before_local_date=target_day,
        window_days=30,
        decision_time_utc=datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc),
        use_shadow_phys_ai=True,
        select_freshest_premarket=True,
        include_wn3_gee_slot=True,
    )
    assert len(obs_post) == 1
    assert GEE_WN3_SLOT_NAME not in (obs_post[0].shadow_extremes_c or {})

    # D+2 tail guard: < 18 local hours OR missing peak/trough core (13..16 / 04..07) must return None
    short_12h = {ts.isoformat(): {"mean": 15.0} for ts in hours_full[:12]}
    ens_short = ens_hist.model_copy(
        update={"metadata": {"weathernext3_gee": {**ens_hist.metadata["weathernext3_gee"], "hourly_temp_c": short_12h}}}
    )
    assert extract_wn3_gee_extreme_c(ens_short, hist_day, st.timezone, Polarity.HIGHEST) is None

    no_peak_18h = {
        hours_full[h].isoformat(): {"mean": 15.0}
        for h in list(range(0, 13)) + list(range(17, 23))  # 19 hours, missing 13..16 peak core!
    }
    ens_no_peak = ens_hist.model_copy(
        update={"metadata": {"weathernext3_gee": {**ens_hist.metadata["weathernext3_gee"], "hourly_temp_c": no_peak_18h}}}
    )
    assert extract_wn3_gee_extreme_c(ens_no_peak, hist_day, st.timezone, Polarity.HIGHEST) is None
    assert extract_wn3_gee_extreme_c(ens_no_peak, hist_day, st.timezone, Polarity.LOWEST) == pytest.approx(15.0)

    no_trough_18h = {
        hours_full[h].isoformat(): {"mean": 15.0}
        for h in list(range(0, 4)) + list(range(8, 23))  # 19 hours, missing 04..07 trough core!
    }
    ens_no_trough = ens_hist.model_copy(
        update={"metadata": {"weathernext3_gee": {**ens_hist.metadata["weathernext3_gee"], "hourly_temp_c": no_trough_18h}}}
    )
    assert extract_wn3_gee_extreme_c(ens_no_trough, hist_day, st.timezone, Polarity.LOWEST) is None
    assert extract_wn3_gee_extreme_c(ens_no_trough, hist_day, st.timezone, Polarity.HIGHEST) == pytest.approx(15.0)


def test_h3_v462b_wn3_opt_in_manifest_invariants() -> None:
    from weather_quant.probability.manifests import V4_6_2B_CANONICAL_CONFIG, v4_6_2b_wn3_model_manifest

    m = builtin_opt_in_model_manifest("emos-phys-ai-v4.6.2b+wn3")
    assert m is not None
    assert m.model_version == "emos-phys-ai-v4.6.2b+wn3"
    assert m.is_active is False
    assert m.config_json["enable_wn3_gee_overlay"] is True
    assert m.config_json["wn3_gee_weight"] == 0.50
    assert m.config_json["wn3_gee_bias_half_life_days"] == 8.0
    assert m.config_json["wn3_gee_bias_shrinkage_days"] == 4.5
    # Strictly on top of canonical v4.6.2b (no v4.6.3a D0/Drop-1 flags enabled)
    assert not m.config_json.get("enable_phase0_drop1_cleanup", False)
    assert not m.config_json.get("enable_phase2_d0_allowlist", False)
    assert not m.config_json.get("enable_layer0_warmstart", False)
    for k, v in V4_6_2B_CANONICAL_CONFIG.items():
        assert m.config_json[k] == v
    assert v4_6_2b_wn3_model_manifest().config_json == m.config_json


def test_v462b_aicon_wn3_opt_in_manifest_invariants() -> None:
    from weather_quant.probability.manifests import v4_6_2b_aicon_wn3_model_manifest

    m = builtin_opt_in_model_manifest("emos-phys-ai-v4.6.2b+aicon+wn3")
    assert m is not None
    assert m.model_version == "emos-phys-ai-v4.6.2b+aicon+wn3"
    assert m.is_active is False
    assert v4_6_2b_aicon_wn3_model_manifest().config_json == m.config_json
    assert m.config_json["enable_wn3_gee_overlay"] is True
    assert m.config_json["enable_asia_aicon_only"] is True
    assert m.config_json["enable_layer0_warmstart"] is True
    assert m.config_json["enable_phase0_drop1_cleanup"] is False
    assert m.config_json["enable_phase2_d0_allowlist"] is False
    assert m.config_json["enable_v4_6_3_shadow_models"] is False

    eng = EnsembleProbabilityEngine.from_model_config(m.config_json)
    forbidden = {"google_weathernext2_ensemble_mean", "dwd_icon_d2_eps_ensemble_mean", "ecmwf_aifs025_ensemble_mean"}
    for reg in ("US", "EU", "ASIA_OTHER"):
        ex = eng._excluded_shadow_models(reg) or frozenset()
        assert forbidden.issubset(ex)
    assert "dwd_aicon_global_native" not in (eng._excluded_shadow_models("ASIA_OTHER") or frozenset())
    assert "dwd_aicon_global_native" in (eng._excluded_shadow_models("US") or frozenset())
    assert "dwd_aicon_global_native" in (eng._excluded_shadow_models("EU") or frozenset())


def test_c3_extract_wn3_daily_cycles_selects_freshest_causal_tick_cycle() -> None:
    st = _station("KLGA", "US", "UTC")
    day = date(2026, 12, 18)
    ev = _make_event(st, day, Polarity.HIGHEST)
    ens = _make_ensemble(
        ev,
        wn3_payload={
            "source": "google_weathernext3_gee",
            "collection_id": WN3_GEE_COLLECTION_0P05DEG,
            "daily_cycles_c": {
                day.isoformat(): [
                    {"ingestion_time_utc": "2026-12-17T06:30:00+00:00", "tmax_mean_c": 11.0, "tmin_mean_c": 3.0},
                    {"ingestion_time_utc": "2026-12-17T12:30:00+00:00", "tmax_mean_c": 12.5, "tmin_mean_c": 4.0},
                    {"ingestion_time_utc": "2026-12-17T18:30:00+00:00", "tmax_mean_c": 14.0, "tmin_mean_c": 5.0},
                ]
            },
        },
    )
    assert (
        extract_wn3_gee_extreme_c(
            ens, day, "UTC", Polarity.HIGHEST, decision_time_utc=datetime(2026, 12, 17, 6, 0, tzinfo=timezone.utc)
        )
        is None
    )
    assert (
        extract_wn3_gee_extreme_c(
            ens, day, "UTC", Polarity.HIGHEST, decision_time_utc=datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)
        )
        == 11.0
    )
    assert (
        extract_wn3_gee_extreme_c(
            ens, day, "UTC", Polarity.HIGHEST, decision_time_utc=datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc)
        )
        == 12.5
    )
    assert (
        extract_wn3_gee_extreme_c(
            ens, day, "UTC", Polarity.HIGHEST, decision_time_utc=datetime(2026, 12, 17, 23, 0, tzinfo=timezone.utc)
        )
        == 14.0
    )


def test_live_intraday_06z_refresh_preserves_day_d_updates_d1_d2_and_survives_parquet_dedupe(tmp_path: Path) -> None:
    """When 06Z arrives (<18h left on day D), day D keeps premarket >=18h extreme while D+1/D+2 get fresh 06Z, pruned to D-1..D+2."""
    from weather_quant.archive.parquet_store import ParquetArchiveStore
    from weather_quant.feeds.weathernext import merge_wn3_shadow_payload

    st = _station("LFPB", "FR", "Europe/Paris")  # UTC+1 in Dec
    day_d = date(2026, 12, 23)
    day_d1 = date(2026, 12, 24)
    ev_d = _make_event(st, day_d, Polarity.HIGHEST)

    # Premarket cycle: init 2026-12-22 18:00Z, ing 2026-12-22 22:30Z (full 24h on Dec 23 and Dec 24)
    def _build_hourly(start_utc: datetime, n_hours: int, peak_c: float, trough_c: float) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for h in range(n_hours):
            ts = start_utc + timedelta(hours=h)
            loc_h = (ts.hour + 1) % 24
            val = peak_c if loc_h == 14 else (trough_c if loc_h == 5 else 0.5 * (peak_c + trough_c))
            out[ts.isoformat()] = {"mean": val}
        return out

    premarket_payload = {
        "source": "google_weathernext3_gee",
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "init_time_utc": "2026-12-22T18:00:00+00:00",
        "ingestion_time_utc": "2026-12-22T22:30:00+00:00",
        "hourly_temp_c": _build_hourly(datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc), 54, peak_c=10.5, trough_c=2.5),
        "daily_extremes_c": {
            # Old D-3 entry must be pruned by sliding window [D-1..D+2]
            "2026-12-20": {
                "tmax_mean_c": 7.0,
                "tmin_mean_c": 1.0,
                "collection_id": WN3_GEE_COLLECTION_0P05DEG,
                "init_time_utc": "2026-12-19T18:00:00+00:00",
                "ingestion_time_utc": "2026-12-19T22:30:00+00:00",
            }
        },
    }
    # Daytime 06Z cycle on Dec 23 (ing 12:30Z): starts at 06:00Z = 07:00 CET -> only 17h (<18h) left on Dec 23, full 24h on Dec 24!
    daytime_06z = {
        "source": "google_weathernext3_gee",
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "init_time_utc": "2026-12-23T06:00:00+00:00",
        "ingestion_time_utc": "2026-12-23T12:30:00+00:00",
        "hourly_temp_c": _build_hourly(datetime(2026, 12, 23, 6, 0, tzinfo=timezone.utc), 48, peak_c=13.0, trough_c=4.0),
    }

    now_u = datetime(2026, 12, 23, 12, 35, tzinfo=timezone.utc)
    merged = merge_wn3_shadow_payload(premarket_payload, daytime_06z, st.timezone, now_u)
    assert "2026-12-20" not in (merged.get("daily_extremes_c") or {})
    assert merged["daily_extremes_c"]["2026-12-23"]["tmax_mean_c"] == pytest.approx(10.5)
    assert merged["daily_extremes_c"]["2026-12-23"]["tmin_mean_c"] == pytest.approx(2.5)
    assert merged["daily_extremes_c"]["2026-12-23"]["ingestion_time_utc"] == "2026-12-22T22:30:00+00:00"
    assert merged["daily_extremes_c"]["2026-12-24"]["tmax_mean_c"] == pytest.approx(13.0)
    assert merged["daily_extremes_c"]["2026-12-24"]["ingestion_time_utc"] == "2026-12-23T12:30:00+00:00"

    ens_pre = _make_ensemble(ev_d, wn3_payload=premarket_payload)
    ens_06z = ens_pre.model_copy(
        update={
            "ingested_at_utc": now_u,
            "metadata": {**(ens_pre.metadata or {}), "weathernext3_gee": merged},
        }
    )
    # Day D keeps premarket >=18h extreme (10.5 / 2.5); Day D+1 immediately uses fresh 06Z (13.0 / 4.0)
    assert extract_wn3_gee_extreme_c(ens_06z, day_d, st.timezone, Polarity.HIGHEST, decision_time_utc=now_u) == pytest.approx(10.5)
    assert extract_wn3_gee_extreme_c(ens_06z, day_d, st.timezone, Polarity.LOWEST, decision_time_utc=now_u) == pytest.approx(2.5)
    assert extract_wn3_gee_extreme_c(ens_06z, day_d1, st.timezone, Polarity.HIGHEST, decision_time_utc=now_u) == pytest.approx(13.0)
    assert extract_wn3_gee_extreme_c(ens_06z, day_d1, st.timezone, Polarity.LOWEST, decision_time_utc=now_u) == pytest.approx(4.0)

    # Round-trip Parquet dedupe_by_station_fetch=True preserves both initial premarket and merged 06Z snapshots
    store = ParquetArchiveStore(tmp_path / "archive")
    store.write_ensemble_snapshots([ens_pre])
    store.write_ensemble_snapshots([ens_06z])
    read_back = store.read_ensemble_snapshots(dedupe_by_station_fetch=True)
    assert len(read_back) == 2
    assert extract_wn3_gee_extreme_c(read_back[-1], day_d, st.timezone, Polarity.HIGHEST, decision_time_utc=now_u) == pytest.approx(10.5)


def test_live_cold_start_after_06z_recovers_day_d_and_d1_ewma_reads_premarket_cache() -> None:
    """Cold start after 06Z recovers day-D daily_extremes_c via 1-shot lookback, and D+1 EWMA reads it causally."""
    from weather_quant.domain.models import MetarObservation
    from weather_quant.probability.engine import build_daily_bias_observations_from_history

    st = _station("RJTT", "JP", "Asia/Tokyo")  # UTC+9
    day_d = date(2026, 12, 23)
    day_d1 = date(2026, 12, 24)
    now_u = datetime(2026, 12, 23, 8, 30, tzinfo=timezone.utc)  # 17:30 JST on Dec 23
    clock = VirtualClock(now_u)
    feed = WeatherNextGeeShadowFeed(clock=clock, enabled=True)

    # Current 02Z cycle only has 12h left on Dec 23 JST (<18h); previous 18Z cycle has full 24h on Dec 23 JST!
    hourly_02z = {
        (datetime(2026, 12, 23, 2, 0, tzinfo=timezone.utc) + timedelta(hours=h)).isoformat(): {"mean": 14.0}
        for h in range(36)
    }
    hourly_prev_18z = {
        (datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc) + timedelta(hours=h)).isoformat(): {
            "mean": 15.5 if h == 17 else (6.5 if h == 8 else 11.0)
        }
        for h in range(42)
    }
    calls: list[datetime] = []

    def _fake_batch(stations, *, collection_id=None, as_of_utc=None, **_kwargs):
        calls.append(as_of_utc)
        if as_of_utc >= datetime(2026, 12, 23, 2, 0, tzinfo=timezone.utc):
            return {
                "RJTT": {
                    "source": "google_weathernext3_gee",
                    "collection_id": WN3_GEE_COLLECTION_0P05DEG,
                    "init_time_utc": "2026-12-23T02:00:00+00:00",
                    "ingestion_time_utc": "2026-12-23T08:20:00+00:00",
                    "fetched_at_utc": now_u.isoformat(),
                    "hourly_temp_c": hourly_02z,
                }
            }
        # Previous premarket cycle (ing 2026-12-22 14:30Z <= 2026-12-22 15:00Z = Dec 23 00:00 JST!)
        return {
            "RJTT": {
                "source": "google_weathernext3_gee",
                "collection_id": WN3_GEE_COLLECTION_0P05DEG,
                "init_time_utc": "2026-12-22T12:00:00+00:00",
                "ingestion_time_utc": "2026-12-22T14:30:00+00:00",
                "fetched_at_utc": now_u.isoformat(),
                "hourly_temp_c": hourly_prev_18z,
            }
        }

    feed.fetch_batch_sync = _fake_batch  # type: ignore[method-assign]
    recovered = asyncio.run(feed.get_shadow_payload(st, stations_batch=[st]))
    assert len(calls) == 2  # initial 02Z + single cold-start lookback
    assert recovered["daily_extremes_c"]["2026-12-23"]["tmax_mean_c"] == pytest.approx(15.5)
    assert recovered["daily_extremes_c"]["2026-12-23"]["tmin_mean_c"] == pytest.approx(6.5)
    assert recovered["daily_extremes_c"]["2026-12-23"]["ingestion_time_utc"] == "2026-12-22T14:30:00+00:00"

    # On day D+1 (Dec 24), build_daily_bias_observations_from_history must extract Dec 23's premarket WN3 extreme
    # from daily_extremes_c[2026-12-23] (even though top-level hourly_temp_c is 02Z with ingestion > local midnight!).
    dec23_jst_mid_utc = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)
    hours_day = [dec23_jst_mid_utc + timedelta(hours=h) for h in range(24)]
    snap_hist = EnsembleSnapshot(
        event_id="ev-rjtt-2026-12-23",
        station_icao="RJTT",
        fetched_at_utc=datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 22, 16, 0, tzinfo=timezone.utc),  # 01:00 JST <= 02:00 JST cutoff
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=3,
        hourly_timestamps_utc=hours_day,
        member_temps_c=[[15.0] * 24, [15.5] * 24, [14.5] * 24],
        metadata={"weathernext3_gee": recovered},
    )
    metars = [
        MetarObservation(
            station_icao="RJTT",
            observed_at_utc=dec23_jst_mid_utc + timedelta(hours=h * 2),
            ingested_at_utc=dec23_jst_mid_utc + timedelta(hours=h * 2, minutes=2),
            temp_c=14.0 + (h % 3),
            whole_temp_c=14 + (h % 3),
            raw_report="METAR RJTT ...",
            is_routine=True,
        )
        for h in range(8)
    ]
    obs_list = build_daily_bias_observations_from_history(
        station=st,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        ensembles=[snap_hist],
        metars=metars,
        before_local_date=day_d1,
        window_days=30,
        decision_time_utc=datetime(2026, 12, 24, 0, 0, tzinfo=timezone.utc),
        use_shadow_phys_ai=True,
        select_freshest_premarket=True,
        include_wn3_gee_slot=True,
    )
    assert len(obs_list) == 1
    assert obs_list[0].shadow_extremes_c is not None
    assert obs_list[0].shadow_extremes_c[GEE_WN3_SLOT_NAME] == pytest.approx(15.5)


def test_wn3_daily_extremes_propagates_p10_p90_across_merge_seed_and_zero_diff_on_v462b_brains(tmp_path: Path) -> None:
    """p10/p90 extremes propagate through extract/merge/seed and cause bitwise 0-diff on existing v4.6.2b+wn3 brains."""
    from weather_quant.feeds.weathernext import (
        extract_valid_wn3_daily_extremes,
        merge_wn3_shadow_payload,
    )
    from weather_quant.probability.manifests import (
        v4_6_2b_aicon_wn3_model_manifest,
        v4_6_2b_wn3_model_manifest,
    )

    st = _station("RJTT", "JP", "Asia/Tokyo")  # UTC+9
    day_d = date(2026, 12, 23)
    day_d1 = date(2026, 12, 24)
    ev_d = _make_event(st, day_d, Polarity.HIGHEST)

    def _build_hourly_q(start_utc: datetime, n_hours: int, peak: float, trough: float, half_sp: float) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for h in range(n_hours):
            ts = start_utc + timedelta(hours=h)
            loc_h = (ts.hour + 9) % 24
            m = peak if loc_h == 14 else (trough if loc_h == 5 else 0.5 * (peak + trough))
            out[ts.isoformat()] = {
                "mean": m,
                "p10": round(m - half_sp, 4),
                "p90": round(m + half_sp, 4),
            }
        return out

    pre_payload = {
        "source": "google_weathernext3_gee",
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "init_time_utc": "2026-12-22T12:00:00+00:00",
        "ingestion_time_utc": "2026-12-22T14:30:00+00:00",
        "hourly_temp_c": _build_hourly_q(datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc), 54, peak=14.0, trough=5.0, half_sp=1.8),
    }
    ext = extract_valid_wn3_daily_extremes(pre_payload, st.timezone)
    assert ext["2026-12-23"]["tmax_mean_c"] == pytest.approx(14.0)
    assert ext["2026-12-23"]["tmax_p10_c"] == pytest.approx(12.2)
    assert ext["2026-12-23"]["tmax_p90_c"] == pytest.approx(15.8)
    assert ext["2026-12-23"]["tmin_mean_c"] == pytest.approx(5.0)
    assert ext["2026-12-23"]["tmin_p10_c"] == pytest.approx(3.2)
    assert ext["2026-12-23"]["tmin_p90_c"] == pytest.approx(6.8)

    # Intraday <18h cycle preserves day-D p10/p90 and updates day-D+1 p10/p90
    intra_payload = {
        "source": "google_weathernext3_gee",
        "collection_id": WN3_GEE_COLLECTION_0P05DEG,
        "init_time_utc": "2026-12-23T02:00:00+00:00",
        "ingestion_time_utc": "2026-12-23T08:20:00+00:00",
        "hourly_temp_c": _build_hourly_q(datetime(2026, 12, 23, 2, 0, tzinfo=timezone.utc), 48, peak=16.0, trough=6.0, half_sp=2.1),
    }
    now_u = datetime(2026, 12, 23, 8, 30, tzinfo=timezone.utc)
    merged = merge_wn3_shadow_payload(pre_payload, intra_payload, st.timezone, now_u)
    assert merged["daily_extremes_c"]["2026-12-23"]["tmax_p10_c"] == pytest.approx(12.2)
    assert merged["daily_extremes_c"]["2026-12-23"]["tmax_p90_c"] == pytest.approx(15.8)
    assert merged["daily_extremes_c"]["2026-12-24"]["tmax_p10_c"] == pytest.approx(13.9)
    assert merged["daily_extremes_c"]["2026-12-24"]["tmax_p90_c"] == pytest.approx(18.1)

    # seed_daily_extremes_from_snapshots preserves p10/p90 on cold start
    ens_with_q = _make_ensemble(ev_d, wn3_payload=merged)
    feed = WeatherNextGeeShadowFeed(clock=VirtualClock(now_u), enabled=True)
    assert feed.seed_daily_extremes_from_snapshots([ens_with_q], now_utc=now_u) == 1
    seeded = feed._daily_extremes_by_icao["RJTT"]
    assert seeded["2026-12-23"]["tmax_p10_c"] == pytest.approx(12.2)
    assert seeded["2026-12-23"]["tmax_p90_c"] == pytest.approx(15.8)
    assert seeded["2026-12-23"]["tmin_p10_c"] == pytest.approx(3.2)
    assert seeded["2026-12-23"]["tmin_p90_c"] == pytest.approx(6.8)

    # Bitwise 0-diff on both v4.6.2b+wn3 and v4.6.2b+aicon+wn3 when p10/p90 are present vs stripped
    ws_path = tmp_path / "wn3_ws.json"
    _write_warmstart(ws_path, station_icao="RJTT", region3="ASIA_OTHER", target_day=day_d)
    merged_no_q = json.loads(json.dumps(merged))
    for d_entry in merged_no_q["daily_extremes_c"].values():
        for qk in ("tmax_p10_c", "tmax_p90_c", "tmin_p10_c", "tmin_p90_c"):
            d_entry.pop(qk, None)
    ens_no_q = _make_ensemble(ev_d, wn3_payload=merged_no_q)
    clk = VirtualClock(now_u)

    for manifest in (v4_6_2b_wn3_model_manifest(), v4_6_2b_aicon_wn3_model_manifest()):
        cfg = {
            **manifest.config_json,
            "warmstart_bias_path": None,
            "enable_layer0_warmstart": False,
            "wn3_gee_warmstart_path": str(ws_path),
        }
        eng = EnsembleProbabilityEngine.from_model_config(cfg)
        p_with = eng.compute_probabilities(st, ev_d, ens_with_q, clock=clk)
        p_without = eng.compute_probabilities(st, ev_d, ens_no_q, clock=clk)
        assert [b.fair_probability for b in p_with.buckets] == [b.fair_probability for b in p_without.buckets]




