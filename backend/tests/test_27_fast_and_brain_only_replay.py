"""TDD tests for Fast Replay, Brain-Only Replay, DiskProbabilityCache, and Promote blocking."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from weather_quant.api.app import create_app
from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    ModelVersionRecord,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    WeatherEvent,
)
from weather_quant.replay.prob_cache import DiskProbabilityCache
from weather_quant.replay.runner import (
    execute_replay_isolated,
    promote_versions,
    run_experiment_replay,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import default_strategy_manifest


def _make_fixture_stream(tmp_path: Path):
    station = get_station("KLGA")
    assert station is not None
    local_day = date(2026, 12, 4)
    tz = ZoneInfo(station.timezone)
    day_start_utc = datetime(2026, 12, 4, 0, 0, tzinfo=tz).astimezone(timezone.utc)
    pm_ts = day_start_utc - timedelta(hours=3)
    mid_ts = datetime(2026, 12, 4, 11, 30, tzinfo=tz).astimezone(timezone.utc)
    end_utc = day_start_utc + timedelta(hours=26)

    event = WeatherEvent(
        event_id="ev-klga-fast-test",
        slug="klga-fast-test",
        title="Highest temp in NYC?",
        url="https://polymarket.com/event/klga-fast-test",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="F",
        buckets=[
            Bucket(
                bucket_id="b0",
                market_id="m0",
                token_id="tok-y0",
                no_token_id="tok-n0",
                label="40°F or below",
                lower_bound=None,
                upper_bound=40.0,
                unit="F",
                outcome_index=0,
            ),
            Bucket(
                bucket_id="b1",
                market_id="m1",
                token_id="tok-y1",
                no_token_id="tok-n1",
                label="41-43°F",
                lower_bound=41.0,
                upper_bound=43.0,
                unit="F",
                outcome_index=1,
            ),
            Bucket(
                bucket_id="b2",
                market_id="m2",
                token_id="tok-y2",
                no_token_id="tok-n2",
                label="44°F or higher",
                lower_bound=44.0,
                upper_bound=None,
                unit="F",
                outcome_index=2,
            ),
        ],
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=pm_ts - timedelta(hours=2),
    )

    timestamps = [(day_start_utc + timedelta(hours=h)) for h in range(30)]
    ens = EnsembleSnapshot(
        event_id=event.event_id,
        station_icao="KLGA",
        fetched_at_utc=pm_ts - timedelta(hours=1),
        ingested_at_utc=pm_ts - timedelta(hours=1),
        models=["ecmwf_ifs025"],
        member_count=4,
        hourly_timestamps_utc=timestamps,
        member_temps_c=[[5.5 + 0.3 * i] * 30 for i in range(4)],
    )

    metars = [
        MetarObservation(
            station_icao="KLGA",
            observed_at_utc=day_start_utc + timedelta(hours=h),
            ingested_at_utc=day_start_utc + timedelta(hours=h, minutes=2),
            raw_report=f"METAR KLGA 04{h:02d}00Z 00000KT CAVOK 06/00 A3000 RMK T00600000",
            temp_c=5.5 + (0.2 if h == 13 else 0.0),  # ~42.3F -> b1
            whole_temp_c=6,
            is_routine=True,
            has_remark_tenths=True,
        )
        for h in (2, 6, 10, 13, 18, 22)
    ]

    books: list[OrderBookSnapshot] = []
    for ts in (pm_ts, mid_ts):
        for i, b in enumerate(event.buckets):
            bid, ask = ((0.19, 0.21), (0.54, 0.56), (0.24, 0.26))[i]
            books.append(
                OrderBookSnapshot(
                    event_id=event.event_id,
                    bucket_id=b.bucket_id,
                    token_id=b.token_id,
                    bids=[OrderLevel(price=bid, size=100.0)],
                    asks=[OrderLevel(price=ask, size=100.0)],
                    best_bid=bid,
                    best_ask=ask,
                    midpoint=round(0.5 * (bid + ask), 4),
                    spread=0.02,
                    tick_size=0.01,
                    ingested_at_utc=ts,
                    is_stale=False,
                )
            )

    model_rec = ModelVersionRecord(
        model_version="ensemble-3layer-v1",
        model_type="ensemble",
        description="test",
        feature_schema_hash="v1",
        is_active=True,
        created_at_utc=pm_ts - timedelta(days=1),
    )
    strat_rec = default_strategy_manifest(pm_ts - timedelta(days=1))
    return event, ens, metars, books, model_rec, strat_rec, pm_ts - timedelta(hours=2), end_utc


@pytest.mark.asyncio
async def test_fast_and_brain_only_modes_and_disk_cache(tmp_path: Path) -> None:
    """Fast mode persists DiskProbabilityCache & matches full mode; Brain-Only scores Contour 1 with 0 trades."""
    event, ens, metars, books, model_rec, strat_rec, start_utc, end_utc = _make_fixture_stream(tmp_path)
    cache_dir = tmp_path / "prob_cache"

    res_full = await execute_replay_isolated(
        events=[event],
        model_rec=model_rec,
        strategy_rec=strat_rec,
        books=books,
        ensembles=[ens],
        metars=metars,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        decision_times=None,
        strict_temporal=True,
        mos_model=None,
        recent_bias_by_station={"KLGA": []},
        replay_mode="full",
    )
    res_fast = await execute_replay_isolated(
        events=[event],
        model_rec=model_rec,
        strategy_rec=strat_rec,
        books=books,
        ensembles=[ens],
        metars=metars,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        decision_times=None,
        strict_temporal=True,
        mos_model=None,
        recent_bias_by_station={"KLGA": []},
        replay_mode="fast",
        prob_cache_dir=cache_dir,
    )
    res_brain = await execute_replay_isolated(
        events=[event],
        model_rec=model_rec,
        strategy_rec=strat_rec,
        books=books,
        ensembles=[ens],
        metars=metars,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        decision_times=None,
        strict_temporal=True,
        mos_model=None,
        recent_bias_by_station={"KLGA": []},
        replay_mode="brain_only",
        prob_cache_dir=cache_dir,
    )

    assert res_full.summary.diagnostics["replay_mode"] == "full"
    assert res_fast.summary.diagnostics["replay_mode"] == "fast"
    assert res_brain.summary.diagnostics["replay_mode"] == "brain_only"
    assert res_full.summary.run_id != res_fast.summary.run_id
    assert res_fast.summary.run_id != res_brain.summary.run_id

    # Disk probability cache was created and populated
    disk_cache = DiskProbabilityCache(model_rec, cache_dir=cache_dir)
    assert disk_cache.load() >= 1

    # Brain-Only computes real Premarket & Intraday metrics with zero trades
    assert res_brain.summary.trade_count == 0
    assert res_brain.summary.net_pnl_usd == 0.0
    assert res_brain.summary.diagnostics["premarket"]["market_sample_count"] == 1
    assert res_brain.summary.diagnostics["decision_entry"]["market_sample_count"] == 1
    assert res_brain.summary.log_loss is not None
    assert res_fast.summary.brier_score == pytest.approx(res_full.summary.brier_score, abs=1e-4)


def test_api_replay_fast_and_brain_only_block_promote(tmp_path: Path) -> None:
    """POST /api/replay/run supports fast & brain_only, and POST /api/replay/promote rejects both with 400."""
    event, ens, metars, books, model_rec, strat_rec, start_utc, end_utc = _make_fixture_stream(tmp_path)
    archive = ParquetArchiveStore(tmp_path / "archive")
    archive.write_ensemble_snapshots([ens])
    archive.write_metar_observations(metars)
    archive.write_orderbook_snapshots(books)

    app = create_app(
        db_path=":memory:",
        archive_dir=str(tmp_path / "archive"),
        clock=VirtualClock(end_utc),
    )
    with TestClient(app) as client:
        assert client.portal is not None
        client.portal.call(app.state.db.upsert_weather_event, event)

        r_fast = client.post(
            "/api/replay/run",
            json={
                "model_version": model_rec.model_version,
                "strategy_version": strat_rec.strategy_version,
                "dataset_start_utc": start_utc.isoformat(),
                "dataset_end_utc": end_utc.isoformat(),
                "replay_mode": "fast",
            },
        )
        assert r_fast.status_code == 200, r_fast.text
        fast_run_id = r_fast.json()["run"]["run_id"]
        assert r_fast.json()["run"]["diagnostics"]["replay_mode"] == "fast"

        r_brain = client.post(
            "/api/replay/run",
            json={
                "model_version": model_rec.model_version,
                "strategy_version": strat_rec.strategy_version,
                "dataset_start_utc": start_utc.isoformat(),
                "dataset_end_utc": end_utc.isoformat(),
                "replay_mode": "brain_only",
            },
        )
        assert r_brain.status_code == 200, r_brain.text
        brain_run_id = r_brain.json()["run"]["run_id"]
        assert r_brain.json()["run"]["diagnostics"]["replay_mode"] == "brain_only"
        assert r_brain.json()["run"]["trade_count"] == 0

        # Promote MUST be blocked (HTTP 400) for both fast and brain_only runs
        p_fast = client.post(
            "/api/replay/promote",
            json={
                "model_version": model_rec.model_version,
                "strategy_version": strat_rec.strategy_version,
                "run_id": fast_run_id,
            },
        )
        assert p_fast.status_code == 400

        p_brain = client.post(
            "/api/replay/promote",
            json={
                "model_version": model_rec.model_version,
                "strategy_version": strat_rec.strategy_version,
                "run_id": brain_run_id,
            },
        )
        assert p_brain.status_code == 400

        # Full replay run CAN still be promoted (HTTP 200)
        r_full = client.post(
            "/api/replay/run",
            json={
                "model_version": model_rec.model_version,
                "strategy_version": strat_rec.strategy_version,
                "dataset_start_utc": start_utc.isoformat(),
                "dataset_end_utc": end_utc.isoformat(),
                "replay_mode": "full",
            },
        )
        assert r_full.status_code == 200, r_full.text
        full_run_id = r_full.json()["run"]["run_id"]
        p_full = client.post(
            "/api/replay/promote",
            json={
                "model_version": model_rec.model_version,
                "strategy_version": strat_rec.strategy_version,
                "run_id": full_run_id,
            },
        )
        assert p_full.status_code == 200
