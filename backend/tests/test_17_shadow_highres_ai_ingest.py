"""Offline tests for Stage 1 shadow high-res & AI ensemble ingest and v2 invariance."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import Bucket, EnsembleSnapshot, Polarity, Station, WeatherEvent
from weather_quant.feeds.shadow_models import (
    ShadowModelFeedHub,
    parse_shadow_ensemble_payload,
    parse_shadow_highres_payload,
    select_shadow_models_for_station,
)
from weather_quant.probability.engine import EnsembleProbabilityEngine


def test_select_shadow_models_covers_all_stations() -> None:
    from weather_quant.discovery.stations import get_station, list_stations

    us_ens, us_hr, us_m15 = select_shadow_models_for_station(get_station("KLGA"))
    assert us_ens == ("ecmwf_aifs025", "ncep_aigefs025")
    assert "gfs_hrrr" in us_hr and "ncep_nbm_conus" in us_hr
    assert "ecmwf_aifs025_single" in us_hr and "ncep_aigfs025" in us_hr
    assert us_m15 is True

    uk_ens, uk_hr, uk_m15 = select_shadow_models_for_station(get_station("EGLC"))
    assert uk_ens == ("ecmwf_aifs025", "ncep_aigefs025")
    assert "ukmo_uk_deterministic_2km" in uk_hr
    assert "icon_eu" in uk_hr
    assert "ecmwf_aifs025_single" in uk_hr and "ncep_aigfs025" in uk_hr
    assert uk_m15 is False

    de_ens, de_hr, _ = select_shadow_models_for_station(get_station("EDDM"))
    assert de_ens == ("ecmwf_aifs025", "ncep_aigefs025")
    assert "icon_d2" in de_hr and "meteofrance_arpege_europe" in de_hr

    ru_ens, ru_hr, _ = select_shadow_models_for_station(get_station("UUWW"))
    assert ru_ens == ("ecmwf_aifs025", "ncep_aigefs025")
    assert "icon_eu" in ru_hr and len(ru_hr) >= 4

    jp_ens, jp_hr, _ = select_shadow_models_for_station(get_station("RJTT"))
    assert jp_ens == ("ecmwf_aifs025", "ncep_aigefs025")
    assert "jma_msm" in jp_hr and "ecmwf_aifs025_single" in jp_hr

    kr_ens, kr_hr, _ = select_shadow_models_for_station(get_station("RKSI"))
    assert "jma_msm" in kr_hr and "kma_gdps" not in kr_hr and kr_ens == ("ecmwf_aifs025", "ncep_aigefs025")

    ca_ens, ca_hr, _ = select_shadow_models_for_station(get_station("CYYZ"))
    assert "gem_hrdps_continental" in ca_hr

    nz_ens, nz_hr, _ = select_shadow_models_for_station(get_station("NZWN"))
    assert nz_ens == ("ecmwf_aifs025", "ncep_aigefs025")
    assert "ukmo_global_deterministic_10km" in nz_hr

    for st in list_stations():
        ens_m, hr_m, _ = select_shadow_models_for_station(st)
        assert ens_m == ("ecmwf_aifs025", "ncep_aigefs025")
        assert "ecmwf_aifs025_single" in hr_m and "ncep_aigfs025" in hr_m
        assert len(hr_m) >= 4


def test_parse_shadow_ensemble_and_highres_payloads() -> None:
    ens_payload: dict[str, Any] = {
        "hourly": {
            "time": ["2026-12-02T00:00", "2026-12-02T01:00"],
            "temperature_2m_ecmwf_aifs025_ensemble": [10.0, 12.0],
            "temperature_2m_member01_ecmwf_aifs025_ensemble": [12.0, 14.0],
            "temperature_2m_ncep_aigefs025": [11.0, None],
            "temperature_2m_member01_ncep_aigefs025": [13.0, 15.0],
        }
    }
    times, ens_agg = parse_shadow_ensemble_payload(
        ens_payload, ("ecmwf_aifs025", "ncep_aigefs025", "icon_d2")
    )
    assert times == ["2026-12-02T00:00:00+00:00", "2026-12-02T01:00:00+00:00"]
    assert ens_agg["ecmwf_aifs025"]["member_count"] == 2
    assert ens_agg["ecmwf_aifs025"]["hourly_mean_c"] == pytest.approx([11.0, 13.0])
    assert ens_agg["ecmwf_aifs025"]["hourly_std_c"] == pytest.approx([1.0, 1.0])
    assert ens_agg["ncep_aigefs025"]["hourly_mean_c"] == pytest.approx([12.0, 15.0])
    assert ens_agg["ncep_aigefs025"]["hourly_std_c"] == pytest.approx([1.0, 0.0])
    assert "icon_d2" not in ens_agg

    hr_payload: dict[str, Any] = {
        "hourly": {
            "time": ["2026-12-02T12:00", "2026-12-02T13:00"],
            "temperature_2m_gfs_hrrr": [8.1, 9.2],
            "temperature_2m_ncep_nbm_conus": [None, None],
        },
        "minutely_15": {
            # America/New_York is UTC-5 in Dec -> 04:45Z is Dec 1 local, 18:15Z is Dec 2 local
            "time": ["2026-12-02T04:45", "2026-12-02T18:00", "2026-12-02T18:15"],
            "temperature_2m_gfs_hrrr": [4.0, 9.7, 9.1],
            "temperature_2m_ncep_nbm_conus": [None, None, None],
        },
    }
    hr_times, hr_agg = parse_shadow_highres_payload(
        hr_payload, ("gfs_hrrr", "ncep_nbm_conus"), "America/New_York"
    )
    assert len(hr_times) == 2
    assert "ncep_nbm_conus" not in hr_agg
    assert hr_agg["gfs_hrrr"]["hourly_c"] == pytest.approx([8.1, 9.2])
    assert hr_agg["gfs_hrrr"]["minutely_15_daily_max_c"] == {"2026-12-01": 4.0, "2026-12-02": 9.7}
    assert hr_agg["gfs_hrrr"]["minutely_15_daily_min_c"] == {"2026-12-01": 4.0, "2026-12-02": 9.1}


@pytest.mark.asyncio
async def test_shadow_hub_rate_limits_429_cooldown_and_v2_bit_invariance() -> None:
    from weather_quant.discovery.stations import get_station

    now = datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)
    clock = VirtualClock(now)
    eglc = get_station("EGLC")
    klga = get_station("KLGA")
    assert eglc is not None and klga is not None

    calls: list[str] = []
    return_429 = False

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if return_429:
            return httpx.Response(429, headers={"Retry-After": "900"}, json={"error": True})
        if request.url.host == "ensemble-api.open-meteo.com":
            return httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-12-02T00:00", "2026-12-02T12:00"],
                        "temperature_2m_ecmwf_aifs025_ensemble": [10.0, 13.0],
                        "temperature_2m_ncep_aigefs025": [10.5, 13.5],
                        "temperature_2m_icon_eu": [9.8, 12.6],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "hourly": {
                    "time": ["2026-12-02T00:00", "2026-12-02T12:00"],
                    "temperature_2m_ukmo_uk_deterministic_2km": [10.2, 13.4],
                    "temperature_2m_icon_eu": [9.8, 12.6],
                    "temperature_2m_ecmwf_aifs025_single": [10.1, 13.1],
                    "temperature_2m_ncep_aigfs025": [10.4, 13.5],
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = ShadowModelFeedHub(
        clock=clock,
        client=client,
        refresh_minutes=60,
        max_fetches_per_cycle=1,
        inter_request_delay_seconds=0.0,
    )
    hub.begin_cycle()

    # Default (enable_shadow_ensembles=False) makes 1 GET to api.open-meteo.com and 0 to ensemble-api
    p_eglc = await hub.get_shadow_payload(eglc)
    assert p_eglc is not None
    assert p_eglc["ensembles"] == {}
    assert {
        "ukmo_uk_deterministic_2km",
        "icon_eu",
        "ecmwf_aifs025_single",
        "ncep_aigfs025",
    }.issubset(p_eglc["highres"].keys())
    assert calls == ["api.open-meteo.com"]

    assert await hub.get_shadow_payload(klga) is None
    assert len(calls) == 1

    # Next cycle triggers 429 cooldown without raising
    hub.begin_cycle()
    return_429 = True
    assert await hub.get_shadow_payload(klga) is None
    calls_after_429 = len(calls)
    hub.begin_cycle()
    clock.set(now + timedelta(minutes=5))
    assert await hub.get_shadow_payload(klga) is None
    assert len(calls) == calls_after_429  # strictly inside cooldown

    # Verify bit-for-bit invariance on active emos-student-t-v2 probabilities
    t0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
    hours = [t0 + timedelta(hours=h) for h in range(36)]
    base_ens = EnsembleSnapshot(
        event_id="evt-eglc-test",
        station_icao="EGLC",
        fetched_at_utc=t0,
        ingested_at_utc=t0,
        models=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        member_count=6,
        hourly_timestamps_utc=hours,
        member_temps_c=[[10.0 + 0.1 * m + (h % 24) * 0.2 for h in range(36)] for m in range(6)],
        metadata={
            "model_hourly_means_c": {
                "ecmwf_ifs025": [10.0 + (h % 24) * 0.2 for h in range(36)],
                "gfs_seamless": [10.5 + (h % 24) * 0.2 for h in range(36)],
                "icon_seamless": [9.8 + (h % 24) * 0.2 for h in range(36)],
            },
            "mosmix_high_c": 14.1,
            "mosmix_uncertainty_c": 0.65,
        },
    )
    enriched_ens = await hub.enrich_ensemble(base_ens, eglc)
    assert "shadow_models" in enriched_ens.metadata

    ws_path = Path("data/models/emos_warmstart_2026-11-24.json")
    cfg: dict[str, Any] = {
        "distribution_mode": "student_t_cdf",
        "student_t_df": 7.0,
        "use_regional_nwp_weights": True,
        "mos_anchor_weight": 0.30,
        "use_censored_max": True,
    }
    if ws_path.exists():
        cfg["warmstart_bias_path"] = str(ws_path)
    engine = EnsembleProbabilityEngine.from_model_config(cfg)

    buckets = [
        Bucket(bucket_id="b0", market_id="m0", token_id="t0", label="12°C or below", unit="C", lower_bound=None, upper_bound=12.0, outcome_index=0),
        Bucket(bucket_id="b1", market_id="m1", token_id="t1", label="13°C", unit="C", lower_bound=13.0, upper_bound=13.0, outcome_index=1),
        Bucket(bucket_id="b2", market_id="m2", token_id="t2", label="14°C", unit="C", lower_bound=14.0, upper_bound=14.0, outcome_index=2),
        Bucket(bucket_id="b3", market_id="m3", token_id="t3", label="15°C or higher", unit="C", lower_bound=15.0, upper_bound=None, outcome_index=3),
    ]
    event = WeatherEvent(
        event_id="evt-eglc-test",
        slug="eglc-test",
        title="EGLC Test",
        url="https://polymarket.com",
        station=eglc,
        local_date=date(2026, 12, 2),
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="C",
        buckets=buckets,
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=t0,
    )

    snap_before = engine.compute_probabilities(
        station=eglc, event=event, ensemble=base_ens, clock=clock, model_version="emos-student-t-v2"
    )
    snap_after = engine.compute_probabilities(
        station=eglc, event=event, ensemble=enriched_ens, clock=clock, model_version="emos-student-t-v2"
    )
    probs_before = [b.fair_probability for b in snap_before.buckets]
    probs_after = [b.fair_probability for b in snap_after.buckets]
    assert probs_before == probs_after

    await client.aclose()


@pytest.mark.asyncio
async def test_shadow_hub_independent_endpoint_cooldowns() -> None:
    from weather_quant.discovery.stations import get_station

    now = datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)
    clock = VirtualClock(now)
    eglc = get_station("EGLC")
    klga = get_station("KLGA")
    assert eglc is not None and klga is not None

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "ensemble-api.open-meteo.com":
            return httpx.Response(
                429,
                headers={"Retry-After": "900"},
                json={"error": True, "reason": "Daily API request limit exceeded"},
            )
        return httpx.Response(
            200,
            json={
                "hourly": {
                    "time": ["2026-12-02T00:00", "2026-12-02T12:00"],
                    "temperature_2m_ukmo_uk_deterministic_2km": [10.2, 13.4],
                    "temperature_2m_gfs_hrrr": [7.5, 11.2],
                    "temperature_2m_ecmwf_aifs025_single": [10.1, 13.0],
                    "temperature_2m_ncep_aigfs025": [10.4, 13.3],
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = ShadowModelFeedHub(
        clock=clock,
        client=client,
        refresh_minutes=60,
        max_fetches_per_cycle=4,
        inter_request_delay_seconds=0.0,
        enable_shadow_ensembles=True,
    )

    hub.begin_cycle()
    p_eglc = await hub.get_shadow_payload(eglc)
    assert p_eglc is not None
    assert p_eglc["ensembles"] == {}
    assert "ukmo_uk_deterministic_2km" in p_eglc["highres"]
    assert "ecmwf_aifs025_single" in p_eglc["highres"]
    assert calls == ["ensemble-api.open-meteo.com", "api.open-meteo.com"]

    # Next cycle 5 min later: ensemble-api stays in cooldown, api.open-meteo.com still works
    calls.clear()
    hub.begin_cycle()
    clock.set(now + timedelta(minutes=5))
    p_klga = await hub.get_shadow_payload(klga)
    assert p_klga is not None
    assert p_klga["ensembles"] == {}
    assert "gfs_hrrr" in p_klga["highres"]
    assert calls == ["api.open-meteo.com"]

    await client.aclose()


@pytest.mark.asyncio
async def test_shadow_hub_regional_refresh_ttl() -> None:
    from weather_quant.discovery.stations import get_station

    now = datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)
    clock = VirtualClock(now)
    klga = get_station("KLGA")
    eglc = get_station("EGLC")
    assert klga is not None and eglc is not None

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        models = request.url.params.get("models", "")
        calls.append("US" if "gfs_hrrr" in models else "EU")
        if "gfs_hrrr" in models:
            return httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-12-02T00:00"],
                        "temperature_2m_gfs_hrrr": [8.5],
                        "temperature_2m_ecmwf_aifs025_single": [8.4],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "hourly": {
                    "time": ["2026-12-02T00:00"],
                    "temperature_2m_ukmo_uk_deterministic_2km": [10.2],
                    "temperature_2m_ecmwf_aifs025_single": [10.1],
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = ShadowModelFeedHub(
        clock=clock,
        client=client,
        max_fetches_per_cycle=4,
        inter_request_delay_seconds=0.0,
    )

    hub.begin_cycle()
    assert await hub.get_shadow_payload(klga) is not None
    assert await hub.get_shadow_payload(eglc) is not None
    assert calls == ["US", "EU"]

    # +65 min: US (60m TTL) refetches, EU (180m TTL) hits cache
    calls.clear()
    clock.set(now + timedelta(minutes=65))
    hub.begin_cycle()
    assert await hub.get_shadow_payload(klga) is not None
    assert await hub.get_shadow_payload(eglc) is not None
    assert calls == ["US"]

    # +185 min from start: EU (180m TTL) expires and refetches
    calls.clear()
    clock.set(now + timedelta(minutes=185))
    hub.begin_cycle()
    assert await hub.get_shadow_payload(eglc) is not None
    assert calls == ["EU"]

    await client.aclose()


@pytest.mark.asyncio
async def test_shadow_hub_independent_ensemble_and_highres_ttls() -> None:
    from weather_quant.discovery.stations import get_station

    now = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
    clock = VirtualClock(now)
    klga = get_station("KLGA")
    assert klga is not None

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "ensemble-api.open-meteo.com":
            return httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-12-02T00:00", "2026-12-02T12:00"],
                        "temperature_2m_ecmwf_aifs025_ensemble": [9.0, 12.0],
                        "temperature_2m_member01_ecmwf_aifs025_ensemble": [10.0, 13.0],
                        "temperature_2m_ncep_aigefs025": [9.5, 12.5],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "hourly": {
                    "time": ["2026-12-02T00:00", "2026-12-02T12:00"],
                    "temperature_2m_gfs_hrrr": [9.2, 12.8],
                    "temperature_2m_ecmwf_aifs025_single": [9.1, 12.4],
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hub = ShadowModelFeedHub(
        clock=clock,
        client=client,
        refresh_minutes_us=60,
        refresh_minutes_global=180,
        ensemble_refresh_minutes=360,
        max_fetches_per_cycle=4,
        inter_request_delay_seconds=0.0,
        enable_shadow_ensembles=True,
    )

    # t=0: fetches BOTH ensemble-api (6h) and api.open-meteo.com (1h US)
    hub.begin_cycle()
    p0 = await hub.get_shadow_payload(klga)
    assert p0 is not None
    assert set(p0["ensembles"].keys()) == {"ecmwf_aifs025", "ncep_aigefs025"}
    assert "gfs_hrrr" in p0["highres"]
    assert calls == ["ensemble-api.open-meteo.com", "api.open-meteo.com"]

    # t=+65m: highres (60m) refetches, ensemble (360m) stays cached & preserved in payload!
    calls.clear()
    clock.set(now + timedelta(minutes=65))
    hub.begin_cycle()
    p1 = await hub.get_shadow_payload(klga)
    assert p1 is not None
    assert set(p1["ensembles"].keys()) == {"ecmwf_aifs025", "ncep_aigefs025"}
    assert "gfs_hrrr" in p1["highres"]
    assert calls == ["api.open-meteo.com"]

    # t=+365m: both highres and ensemble (360m) expire and refetch
    calls.clear()
    clock.set(now + timedelta(minutes=365))
    hub.begin_cycle()
    p2 = await hub.get_shadow_payload(klga)
    assert p2 is not None
    assert calls == ["ensemble-api.open-meteo.com", "api.open-meteo.com"]

    await client.aclose()


def test_parse_shadow_ensemble_daily_extreme_dispersion_and_quantiles() -> None:
    # 2026-12-02 05:00Z..2026-12-03 04:00Z = full 24h local day 2026-12-02 in America/New_York (UTC-5),
    # plus 2 trailing hours on 2026-12-03 (< 12h) which must be excluded from daily stats.
    start_utc = datetime(2026, 12, 2, 5, 0, tzinfo=timezone.utc)
    times = [(start_utc + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(26)]

    # 3 members with staggered peaks on local 2026-12-02:
    # m0: min=2.0, max=10.0; m1: min=4.0, max=14.0; m2: min=5.0, max=18.0
    m0 = [2.0 if h == 2 else (10.0 if h == 13 else 6.0) for h in range(26)]
    m1 = [4.0 if h == 3 else (14.0 if h == 14 else 6.0) for h in range(26)]
    m2 = [5.0 if h == 4 else (18.0 if h == 15 else 6.0) for h in range(26)]

    payload = {
        "hourly": {
            "time": times,
            "temperature_2m_ecmwf_aifs025_ensemble": m0,
            "temperature_2m_member01_ecmwf_aifs025_ensemble": m1,
            "temperature_2m_member02_ecmwf_aifs025_ensemble": m2,
        }
    }
    _, agg = parse_shadow_ensemble_payload(
        payload,
        ("ecmwf_aifs025",),
        station_timezone="America/New_York",
        min_daily_hours=12,
    )
    aifs = agg["ecmwf_aifs025"]
    assert aifs["member_count"] == 3
    assert set(aifs["daily_max_std_c"].keys()) == {"2026-12-02"}
    assert aifs["daily_max_std_c"]["2026-12-02"] == pytest.approx(3.266, abs=1e-3)
    assert aifs["daily_max_p10_c"]["2026-12-02"] == pytest.approx(10.8, abs=1e-3)
    assert aifs["daily_max_p90_c"]["2026-12-02"] == pytest.approx(17.2, abs=1e-3)
    assert aifs["daily_min_std_c"]["2026-12-02"] == pytest.approx(1.247, abs=1e-3)
    assert aifs["daily_min_p10_c"]["2026-12-02"] == pytest.approx(2.4, abs=1e-3)
    assert aifs["daily_min_p90_c"]["2026-12-02"] == pytest.approx(4.8, abs=1e-3)
