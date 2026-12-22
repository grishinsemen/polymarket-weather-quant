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
