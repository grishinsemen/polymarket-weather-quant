"""Regression tests for Tier 0 production fixes across feeds, probability engine, strategy, and WS."""

from __future__ import annotations

import json
import tempfile
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi import FastAPI

from weather_quant.api.runtime import AutonomousRuntime
from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.clob.orderbook_ws import ClobOrderBookStream
from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    MetarObservation,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    WeatherEvent,
)
from weather_quant.feeds.nws_point import parse_nws_forecast_periods
from weather_quant.feeds.shadow_models import ShadowModelFeedHub, parse_shadow_highres_payload
from weather_quant.probability.calibration import build_synthetic_degree_buckets
from weather_quant.probability.engine import (
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    build_daily_bias_observations_from_history,
)
from weather_quant.probability.ensemble_fetcher import _extract_hourly_trajectories
from weather_quant.probability.student_t_emos import compute_debiased_family_var
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyEngine,
    v3_multi_kelly_strict_manifest,
    v6_1_1_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def test_ensemble_fetcher_resolves_open_meteo_member_and_alias_keys() -> None:
    """_extract_hourly_trajectories maps real Open-Meteo suffixes/aliases to canonical Old3 keys."""
    payload = {
        "hourly": {
            "time": ["2026-12-02T00:00", "2026-12-02T12:00"],
            "temperature_2m_member01_ecmwf_ifs025_ensemble": [10.0, 14.0],
            "temperature_2m_member02_ecmwf_ifs025_ensemble": [10.2, 14.4],
            "temperature_2m_ncep_gefs_seamless": [9.0, 12.0],
            "temperature_2m_member01_ncep_gefs_seamless": [9.4, 12.6],
            "temperature_2m_member01_icon_seamless_eps": [11.0, 16.0],
            "temperature_2m_member02_icon_seamless_eps": [11.2, 16.4],
        }
    }
    _, trajs, discovered, meta = _extract_hourly_trajectories(
        payload,
        requested_models=("ecmwf_ifs025", "gfs_seamless", "icon_seamless"),
    )
    assert len(trajs) == 6
    assert set(discovered) == {"ecmwf_ifs025", "gfs_seamless", "icon_seamless"}
    assert "model_0" not in meta["model_extremes_c"]
    assert meta["model_extremes_c"]["ecmwf_ifs025"] == pytest.approx(14.2)
    assert meta["model_extremes_c"]["gfs_seamless"] == pytest.approx(12.3)
    assert meta["model_extremes_c"]["icon_seamless"] == pytest.approx(16.2)
    assert meta["model_spread_c"] > 1.0


def test_debiased_family_var_retains_all_stations_in_global_bias_obs() -> None:
    """global_bias_obs must not collapse multiple stations sharing one local_date into a single row."""
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    target_date = date(2026, 12, 1)
    past_date = date(2026, 11, 29)
    # 10 different stations all sharing local_date = 2026-11-29:
    # 1st station has ai bias +10C, remaining 9 have ai bias 0C -> true median is 0C (old code kept only +10C!).
    global_obs = [
        DailyBiasObservation(
            local_date=past_date,
            forecast_extreme_c=15.0,
            observed_extreme_c=15.0 if idx > 0 else 25.0,
            observed_at_utc=t0 - timedelta(days=1),
            is_routine=True,
            old3_extreme_c=15.0,
            highres_extreme_c=15.0,
            ai_extreme_c=15.0,
        )
        for idx in range(10)
    ]
    # No local station obs; if global_obs kept all 10 stations, median bias for all 3 families is ~0 -> fam_var ~ 0.
    # If deduped to 1st row, ai gets shrunk bias from +10C -> non-zero fam_var!
    fv = compute_debiased_family_var(
        mu_old3=15.0,
        mu_hr=15.0,
        mu_ai=15.0,
        recent_bias_obs=(),
        global_bias_obs=global_obs,
        event_local_date=target_date,
        decision_time=t0,
        strict_temporal=True,
    )
    assert fv is not None and fv < 0.01


def test_history_bias_builder_uses_het_std_and_basis_aligned_guards_weighted_active() -> None:
    """build_daily_bias_observations_from_history uses het_std; basis_aligned checks weighted_active."""
    station = get_station("EGLC")
    assert station is not None
    day1 = date(2026, 11, 28)
    day2 = date(2026, 11, 29)
    t_day1 = datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc)

    # Tiny member spread (0.05C) -> raw_std ~ 0.03C, but het_std must stay ~0.77..1.0C!
    timestamps = [t_day1 + timedelta(hours=h) for h in range(24)]
    trajs = [[10.0 + 4.0 * max(0.0, 1.0 - abs(h - 14) / 7.0) + (m - 2) * 0.02 for h in range(24)] for m in range(5)]
    snap_with_old3 = EnsembleSnapshot(
        event_id="evt-eglc",
        station_icao="EGLC",
        fetched_at_utc=t_day1 - timedelta(hours=4),
        ingested_at_utc=t_day1 - timedelta(hours=4),
        hourly_timestamps_utc=timestamps,
        member_temps_c=trajs,
        model_names=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        metadata={
            "model_hourly_means_c": {
                "ecmwf_ifs025": trajs[2],
                "gfs_seamless": trajs[2],
                "icon_seamless": trajs[2],
            },
            "shadow_models": {
                "highres_timestamps_utc": [ts.isoformat() for ts in timestamps],
                "highres": {"icon_eu": {"hourly_c": trajs[2]}},
            },
        },
    )
    metars = [
        MetarObservation(
            station_icao="EGLC",
            raw_report=f"METAR EGLC 28{h:02d}20Z AUTO",
            observed_at_utc=t_day1 + timedelta(hours=h, minutes=20),
            ingested_at_utc=t_day1 + timedelta(hours=h, minutes=21),
            temp_c=14.0 if h == 14 else 11.0,
            whole_temp_c=14 if h == 14 else 11,
            is_routine=True,
        )
        for h in range(8, 18)
    ]
    obs_list = build_daily_bias_observations_from_history(
        station=station,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        ensembles=[snap_with_old3],
        metars=metars,
        before_local_date=day2,
        decision_time_utc=datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc),
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
        use_family_variance=True,
    )
    assert len(obs_list) == 1
    assert obs_list[0].forecast_std_c is not None and obs_list[0].forecast_std_c > 0.75

    # Broken model_0 snapshot with shadow_active=True must fall back to raw_forecast_extreme_c (basis_aligned=False)
    t_day2 = datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc)
    ts2 = [t_day2 + timedelta(hours=h) for h in range(24)]
    snap_model0 = EnsembleSnapshot(
        event_id="evt-eglc-d2",
        station_icao="EGLC",
        fetched_at_utc=t_day2 - timedelta(hours=2),
        ingested_at_utc=t_day2 - timedelta(hours=2),
        hourly_timestamps_utc=ts2,
        member_temps_c=trajs,
        model_names=["model_0"],
        metadata={
            "model_hourly_means_c": {"model_0": trajs[2]},
            "shadow_models": {
                "highres_timestamps_utc": [ts.isoformat() for ts in ts2],
                "highres": {"icon_eu": {"hourly_c": trajs[2]}},
            },
        },
    )
    event2 = WeatherEvent(
        event_id="evt-eglc-d2",
        slug="eglc-d2",
        title="London Dec 29",
        url="https://polymarket.com",
        station=station,
        local_date=day2,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="C",
        buckets=build_synthetic_degree_buckets(14, event_id="evt-eglc-d2"),
        discovered_at_utc=t_day2 - timedelta(hours=6),
    )
    # Give recent_bias_obs where forecast_extreme_c differs sharply from raw_forecast_extreme_c (+5C vs 0C)
    bias_pair = DailyBiasObservation(
        local_date=day1,
        forecast_extreme_c=14.0,
        raw_forecast_extreme_c=9.0,
        observed_extreme_c=14.0,
        forecast_std_c=1.0,
        observed_at_utc=t_day1 + timedelta(hours=20),
        is_routine=True,
    )
    eng = EnsembleProbabilityEngine(
        distribution_mode="student_t_cdf",
        use_regional_nwp_weights=True,
        use_shadow_phys_ai=True,
        align_warmstart_bias_basis=True,
    )
    l2 = eng.evaluate_premarket_layer2(
        station=station,
        event=event2,
        ensemble=snap_model0,
        day_indices=list(range(24)),
        day_trajectories=trajs,
        raw_extremes_c=[max(tr) for tr in trajs],
        decision_time=t_day2 - timedelta(hours=1),
        recent_bias_obs=[bias_pair],
        strict_temporal=True,
    )
    # Since weighted_active=False (model_0), it must use raw_forecast_extreme_c (5.0 / (1 + 6) = 0.7143C)
    assert l2.bias_c == pytest.approx(5.0 / 7.0, abs=1e-6)


def test_nws_tonight_overnight_low_attributed_to_next_local_day() -> None:
    """Tonight period (18:00 D, isDaytime=False) belongs to D+1, not D."""
    station = get_station("KDEN")
    assert station is not None
    payload = {
        "properties": {
            "updateTime": "2026-12-01T18:00:00+00:00",
            "periods": [
                {"startTime": "2026-12-01T18:00:00-07:00", "endTime": "2026-12-02T06:00:00-07:00", "isDaytime": False, "temperature": 38, "temperatureUnit": "F"},
                {"startTime": "2026-12-02T06:00:00-07:00", "endTime": "2026-12-02T18:00:00-07:00", "isDaytime": True, "temperature": 55, "temperatureUnit": "F"},
                {"startTime": "2026-12-02T18:00:00-07:00", "endTime": "2026-12-03T06:00:00-07:00", "isDaytime": False, "temperature": 31, "temperatureUnit": "F"},
            ],
        }
    }
    res_dec2 = parse_nws_forecast_periods(payload, station=station, target_local_date=date(2026, 12, 2))
    assert res_dec2 is not None
    assert res_dec2.predicted_high_c == pytest.approx((55.0 - 32.0) * 5.0 / 9.0, abs=0.05)
    assert res_dec2.predicted_low_c == pytest.approx((38.0 - 32.0) * 5.0 / 9.0, abs=0.05)


@pytest.mark.asyncio
async def test_shadow_hub_past_days_cloud_cover_and_runtime_unfrozen() -> None:
    """ShadowModelFeedHub uses past_days=1, fetches cloud_cover, filters partial m15, and runtime refreshes."""
    station = get_station("KLGA")
    assert station is not None
    t0 = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)

    seen_params: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        return httpx.Response(
            200,
            json={
                "model": "gfs_hrrr",
                "hourly": {
                    "time": ["2026-12-02T00:00", "2026-12-02T12:00"],
                    "temperature_2m_gfs_hrrr": [7.0, 12.0],
                    "cloud_cover_gfs_hrrr": [80.0, 40.0],
                },
                "minutely_15": {
                    # Dec 1 has only 2 points (< 48 -> must be dropped); Dec 2 has 48 points
                    "time": [
                        "2026-12-02T04:30",
                        "2026-12-02T04:45",
                        *[
                            (datetime(2026, 12, 2, 6, 0) + timedelta(minutes=15 * i)).strftime("%Y-%m-%dT%H:%M")
                            for i in range(48)
                        ],
                    ],
                    "temperature_2m_gfs_hrrr": [2.0, 2.5, *[11.5 if i != 20 else 13.1 for i in range(48)]],
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        hub = ShadowModelFeedHub(clock=clock, client=client, refresh_minutes_us=60, enable_shadow_ensembles=False)
        snap = EnsembleSnapshot(
            event_id="evt-klga",
            station_icao="KLGA",
            fetched_at_utc=t0,
            ingested_at_utc=t0,
            hourly_timestamps_utc=[
                datetime(2026, 12, 2, 5, 0, tzinfo=timezone.utc) + timedelta(hours=h)
                for h in range(24)
            ],
            member_temps_c=[[10.0] * 24],
            model_names=["ecmwf_ifs025"],
        )
        enriched_1 = await hub.enrich_ensemble(snap, station)
        assert seen_params[0]["past_days"] == "1"
        assert "cloud_cover" in seen_params[0]["hourly"]
        assert enriched_1.metadata["cloud_cover"] == [80.0, 40.0]
        m15_max = enriched_1.metadata["shadow_models"]["highres"]["gfs_hrrr"]["minutely_15_daily_max_c"]
        assert "2026-12-01" not in m15_max
        assert m15_max["2026-12-02"] == pytest.approx(13.1)

        # Runtime must call shadow_hub again after 65m even though cached snapshot already has had_shadow=True
        app = FastAPI()
        rt = AutonomousRuntime(app=app, ensemble_refresh_minutes=180)
        tmp_dir = tempfile.mkdtemp(prefix="wq_tier0_")
        archive = ParquetArchiveStore(base_dir=tmp_dir)
        event = WeatherEvent(
            event_id="evt-klga",
            slug="klga-dec2",
            title="NYC Dec 2",
            url="https://polymarket.com",
            station=station,
            local_date=date(2026, 12, 2),
            polarity=Polarity.HIGHEST,
            remark_tenths_enabled=True,
            unit="F",
            buckets=build_synthetic_degree_buckets(12, event_id="evt-klga"),
            discovered_at_utc=t0 - timedelta(hours=6),
        )
        rt._ensemble_cache["KLGA"] = enriched_1
        clock.advance(timedelta(minutes=65))
        refreshed = await rt._ensure_event_ensemble(
            event,
            fetcher=None,  # type: ignore[arg-type]
            archive=archive,
            now_utc=clock.now(),
            shadow_hub=hub,
            allow_network_fetch=False,
        )
        assert refreshed is not None
        assert len(seen_params) == 2
        assert refreshed.metadata["shadow_models"]["fetched_at_utc"] == clock.now().isoformat()


@pytest.mark.asyncio
async def test_strategy_place_sized_entry_isolates_cash_from_other_strategies_and_ws_handles_bad_json() -> None:
    """Active strategy cash must not be drained by prior strategies; malformed CLOB WS JSON returns []."""
    clock = VirtualClock(datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc))
    db = Database(":memory:")
    await db.initialize()
    try:
        executor = PaperExecutor(db=db, clock=clock)
        old_manifest = v3_multi_kelly_strict_manifest(clock.now())
        v6_manifest = v6_1_1_multi_kelly_strict_manifest(clock.now())
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=v6_manifest)
        await engine.initialize()
        await engine.store.register_strategy_version(old_manifest.model_copy(update={"is_active": False}))

        station = get_station("LFPB")
        assert station is not None
        event = WeatherEvent(
            event_id="evt-lfpb-iso",
            slug="lfpb-iso",
            title="Paris Isolation Test",
            url="https://polymarket.com",
            station=station,
            local_date=date(2026, 12, 2),
            polarity=Polarity.HIGHEST,
            remark_tenths_enabled=True,
            unit="C",
            buckets=[
                Bucket(
                    bucket_id="b0",
                    market_id="m0",
                    token_id="tok-0",
                    label="10°C or below",
                    lower_bound=None,
                    upper_bound=10.0,
                    unit="C",
                    outcome_index=0,
                ),
                Bucket(
                    bucket_id="b1",
                    market_id="m1",
                    token_id="tok-1",
                    label="11°C or higher",
                    lower_bound=11.0,
                    upper_bound=None,
                    unit="C",
                    outcome_index=1,
                ),
            ],
            discovered_at_utc=clock.now() - timedelta(hours=2),
        )
        await db.upsert_weather_event(event)

        # Simulate $95 realized loss under old strategy v3 — must NOT drain v6.1.1 cash!
        await db.conn.execute(
            "INSERT OR IGNORE INTO model_versions (model_version, model_type, description, feature_schema_hash, config_json, is_active, created_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("emos-phys-ai-v4", "emos_student_t", "test", "h", "{}", 1, clock.now().isoformat()),
        )
        await db.conn.execute(
            "INSERT OR IGNORE INTO model_versions (model_version, model_type, description, feature_schema_hash, config_json, is_active, created_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("emos-student-t-v2", "emos_student_t", "test", "h", "{}", 0, clock.now().isoformat()),
        )
        await db.conn.execute(
            """
            INSERT INTO positions (
                position_id, event_id, station_icao, bucket_id, bucket_label,
                shares, avg_entry_price, cost_basis_usd, mark_price,
                unrealized_pnl_usd, realized_pnl_usd, status, model_version, strategy_version,
                updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "pos-old-loss", "evt-lfpb-iso", "LFPB", "b0", "10°C",
                0.0, 0.5, 0.0, 0.0, 0.0, -95.0, "CLOSED",
                "emos-student-t-v2", old_manifest.strategy_version,
                clock.now().isoformat(),
            ),
        )
        await db.conn.commit()

        probs = EventProbabilitySnapshot(
            event_id="evt-lfpb-iso",
            station_icao="LFPB",
            model_version="emos-phys-ai-v4",
            computed_at_utc=clock.now() - timedelta(seconds=10),
            buckets=[
                BucketFairProbability(
                    event_id="evt-lfpb-iso",
                    bucket_id="b0",
                    label="10°C or below",
                    fair_probability=0.05,
                    model_version="emos-phys-ai-v4",
                ),
                BucketFairProbability(
                    event_id="evt-lfpb-iso",
                    bucket_id="b1",
                    label="11°C or higher",
                    fair_probability=0.95,
                    model_version="emos-phys-ai-v4",
                ),
            ],
            probability_sum=1.0,
        )
        books = {
            "b0": OrderBookSnapshot(
                event_id="evt-lfpb-iso",
                bucket_id="b0",
                token_id="tok-0",
                bids=[OrderLevel(price=0.20, size=100.0)],
                asks=[OrderLevel(price=0.22, size=100.0)],
                best_bid=0.20,
                best_ask=0.22,
                midpoint=0.21,
                spread=0.02,
                tick_size=0.01,
                ingested_at_utc=clock.now(),
            ),
            "b1": OrderBookSnapshot(
                event_id="evt-lfpb-iso",
                bucket_id="b1",
                token_id="tok-1",
                bids=[OrderLevel(price=0.78, size=100.0)],
                asks=[OrderLevel(price=0.80, size=100.0)],
                best_bid=0.78,
                best_ask=0.80,
                midpoint=0.79,
                spread=0.02,
                tick_size=0.01,
                ingested_at_utc=clock.now(),
            ),
        }
        res = await engine.tick_event(event, probs, books)
        assert len(res.placed) == 1
        assert res.placed[0].strategy_version == v6_manifest.strategy_version
    finally:
        await db.close()

    # WS malformed JSON resilience check
    ws_stream = ClobOrderBookStream(clock=clock)
    assert ws_stream.handle_raw_message("{bad json") == []
    assert ws_stream.handle_raw_message(b"Expecting value malformed") == []
