"""Regression tests for live runtime infra fixes (P0-1, P0-2, P0-3, P1).

Covers:
1. P0-1: DirectNwpShadowFeed, ShadowModelFeedHub, and ExternalMosFeedHub negative-TTL cooldowns;
   AutonomousRuntime calls enrichment hubs at most once per station per cycle and forwards
   active_events to direct_nwp_feed.get_shadow_payload.
2. P0-2: AutonomousRuntime.archive_orderbooks_once writes Parquet snapshots even while _cycle_lock
   is held by a slow run_cycle().
3. P0-3: idx_signals_event_bucket_side_ts eliminates full table scan in latest_entry_fair;
   _maybe_save_prob_snapshot suppresses micro-drift (<0.005) within the 60m heartbeat window.
4. P1: _build_terminal_views executes sum() over open positions and resting orders cleanly.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from weather_quant.api.routes_replay import _build_terminal_views
from weather_quant.api.runtime import AutonomousRuntime
from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.feeds.direct_nwp import DirectNwpShadowFeed
from weather_quant.feeds.hub import ExternalMosFeedHub
from weather_quant.feeds.shadow_models import ShadowModelFeedHub
from weather_quant.discovery.stations import get_station
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import StrategyEngine


class _OfflineClobStream:
    last_ws_message_at_utc = None
    last_error = None

    def register_events(self, _events: Any) -> None:
        return None

    def stale_token_ids(self, _token_ids: Any, **_kwargs: Any) -> list[str]:
        return []

    def max_staleness_seconds(self, _token_ids: Any, **_kwargs: Any) -> float | None:
        return 0.0

    def get_snapshot(self, _token_id: str, **_kwargs: Any) -> OrderBookSnapshot | None:
        return None

    def request_reconnect(self) -> None:
        return None


class _NoNetworkEnsembleFetcher:
    async def fetch_ensemble(self, *_args: Any, **_kwargs: Any) -> EnsembleSnapshot:
        raise AssertionError("Test must remain offline and never hit live Open-Meteo")


def _make_event(station: Station, local_day: date, event_id: str) -> WeatherEvent:
    return WeatherEvent(
        event_id=event_id,
        slug=f"highest-temp-{station.icao.lower()}-{local_day.isoformat()}",
        title=f"Highest temp in {station.city} on {local_day.isoformat()}?",
        url="https://polymarket.com",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        unit="C",
        buckets=[
            Bucket(
                bucket_id=f"{event_id}-b0",
                market_id=f"{event_id}-m0",
                token_id=f"{event_id}-t0",
                label="10°C",
                lower_bound=9.5,
                upper_bound=10.5,
                unit="C",
                outcome_index=0,
            ),
            Bucket(
                bucket_id=f"{event_id}-b1",
                market_id=f"{event_id}-m1",
                token_id=f"{event_id}-t1",
                label="11°C or higher",
                lower_bound=10.5,
                upper_bound=None,
                unit="C",
                outcome_index=1,
            ),
        ],
        discovered_at_utc=datetime(2026, 12, 19, 0, 0, tzinfo=timezone.utc),
    )


def _make_ensemble(
    station: Station,
    event_id: str,
    start_utc: datetime,
    hours: int = 72,
    *,
    fetched_at_utc: datetime | None = None,
) -> EnsembleSnapshot:
    ts = [start_utc + timedelta(hours=h) for h in range(hours)]
    members = [[10.0 + 0.1 * m for _ in range(hours)] for m in range(5)]
    fetched = fetched_at_utc if fetched_at_utc is not None else start_utc
    return EnsembleSnapshot(
        event_id=event_id,
        station_icao=station.icao,
        fetched_at_utc=fetched,
        ingested_at_utc=fetched,
        models=["ecmwf_ifs025"],
        member_count=5,
        hourly_timestamps_utc=ts,
        member_temps_c=members,
        metadata={},
    )


def _make_prob_snap(event: WeatherEvent, mv: str, p0: float, ts: datetime, imp0: bool = False) -> EventProbabilitySnapshot:
    return EventProbabilitySnapshot(
        event_id=event.event_id,
        station_icao=event.station.icao,
        model_version=mv,
        computed_at_utc=ts,
        buckets=[
            BucketFairProbability(
                event_id=event.event_id,
                bucket_id=event.buckets[0].bucket_id,
                label=event.buckets[0].label,
                fair_probability=p0,
                is_impossible=imp0,
                model_version=mv,
            ),
            BucketFairProbability(
                event_id=event.event_id,
                bucket_id=event.buckets[1].bucket_id,
                label=event.buckets[1].label,
                fair_probability=round(1.0 - p0, 6),
                is_impossible=False,
                model_version=mv,
            ),
        ],
        probability_sum=1.0,
    )


@pytest.mark.asyncio
async def test_direct_nwp_negative_ttl_prevents_retry_storm() -> None:
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    us_st = get_station("KLGA")
    intl_st = get_station("EGLC")
    assert us_st is not None and intl_st is not None

    feed = DirectNwpShadowFeed(clock=clock, enabled=True, enable_grib2_decode=True, failure_cooldown_minutes=20)
    calls = {"aifs_probe": 0, "aifs_grib": 0, "s3_probe": 0, "s3_grib": 0, "nws": 0}

    async def _fail_aifs_probe() -> dict[str, Any]:
        calls["aifs_probe"] += 1
        return {"cycle_init_utc": "2026-12-20T06:00:00+00:00"}

    async def _fail_aifs_grib(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["aifs_grib"] += 1
        raise httpx.ReadTimeout("boom")

    async def _none_dwd() -> None:
        return None

    async def _ok_s3_probe(model: str) -> dict[str, Any]:
        calls["s3_probe"] += 1
        return {"cycle_init_utc": "2026-12-20T09:00:00+00:00"}

    async def _fail_s3_grib(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["s3_grib"] += 1
        return {}

    async def _fail_nws(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["nws"] += 1
        raise httpx.ConnectTimeout("timeout")

    feed._ecmwf_aifs.probe_latest_cycle = _fail_aifs_probe  # type: ignore[method-assign]
    feed._ecmwf_aifs.fetch_cycle_step_temps = _fail_aifs_grib  # type: ignore[method-assign]
    feed._dwd_icon_d2.probe_latest_cycle = _none_dwd  # type: ignore[method-assign]
    feed._s3_probe.probe_latest_cycle = _ok_s3_probe  # type: ignore[method-assign]
    feed._s3_grib.fetch_cycle_hourly_temps = _fail_s3_grib  # type: ignore[method-assign]
    feed._nws_hourly.fetch_hourly = _fail_nws  # type: ignore[method-assign]
    feed._nws_hourly.fetch_wfo_minmax = _fail_nws  # type: ignore[method-assign]

    # First call attempts each failing source once
    await feed.get_shadow_payload(intl_st)
    await feed.get_shadow_payload(us_st)
    assert calls["aifs_grib"] == 1
    assert calls["s3_grib"] == 3  # hrrr, hrrr_subh, nbm
    assert calls["nws"] == 2

    # Second call 2 minutes later MUST hit negative-TTL cache (zero retries!)
    clock.advance(timedelta(minutes=2))
    await feed.get_shadow_payload(intl_st)
    await feed.get_shadow_payload(us_st)
    assert calls["aifs_grib"] == 1
    assert calls["s3_grib"] == 3
    assert calls["nws"] == 2

    # After 21 minutes cooldown expires and retry is allowed again
    clock.advance(timedelta(minutes=19))
    await feed.get_shadow_payload(intl_st)
    assert calls["aifs_grib"] == 2


@pytest.mark.asyncio
async def test_direct_nwp_nws_hourly_partial_failure_cooldown_and_pruning() -> None:
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    us_st = get_station("KLGA")
    assert us_st is not None

    feed = DirectNwpShadowFeed(clock=clock, enabled=True, enable_grib2_decode=False, failure_cooldown_minutes=20)
    calls = {"hourly": 0, "wfo": 0}

    async def _fail_hourly(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["hourly"] += 1
        return {}

    async def _ok_wfo(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["wfo"] += 1
        return {"2026-12-20": {"high_c": 12.0}}

    async def _none_s3(*_args: Any, **_kwargs: Any) -> None:
        return None

    feed._nws_hourly.fetch_hourly = _fail_hourly  # type: ignore[method-assign]
    feed._nws_hourly.fetch_wfo_minmax = _ok_wfo  # type: ignore[method-assign]
    feed._s3_probe.probe_latest_cycle = _none_s3  # type: ignore[method-assign]

    # Seed an already-expired failure key to verify pruning on new failure writes
    feed._failure_until["aifs_grib:2026-12-19T00:00:00+00:00"] = t0 - timedelta(minutes=1)

    p1 = await feed.get_shadow_payload(us_st)
    assert calls == {"hourly": 1, "wfo": 1}
    assert p1["nws_wfo_minmax"] == {"2026-12-20": {"high_c": 12.0}}
    assert "aifs_grib:2026-12-19T00:00:00+00:00" not in feed._failure_until
    assert "nws_hourly:KLGA" in feed._failure_until

    # 2 minutes later: fetch_hourly failed earlier -> must stay in 20m cooldown even though wfo_minmax succeeded
    clock.advance(timedelta(minutes=2))
    p2 = await feed.get_shadow_payload(us_st)
    assert calls == {"hourly": 1, "wfo": 1}
    assert p2["nws_wfo_minmax"] == {"2026-12-20": {"high_c": 12.0}}

    # After 21 minutes cooldown expires -> retry happens
    clock.advance(timedelta(minutes=19))
    await feed.get_shadow_payload(us_st)
    assert calls == {"hourly": 2, "wfo": 2}


@pytest.mark.asyncio
async def test_shadow_and_mos_hub_negative_ttl() -> None:
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    eglc = get_station("EGLC")
    assert eglc is not None
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("simulated timeout")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        shadow_hub = ShadowModelFeedHub(
            clock=clock,
            client=client,
            enabled=True,
            failure_cooldown_minutes=15,
            inter_request_delay_seconds=0.0,
        )
        shadow_hub.begin_cycle()
        assert await shadow_hub.get_shadow_payload(eglc) is None
        assert attempts == 1

        shadow_hub.begin_cycle()
        clock.advance(timedelta(minutes=5))
        assert await shadow_hub.get_shadow_payload(eglc) is None
        assert attempts == 1  # negative TTL blocks retry

        clock.advance(timedelta(minutes=11))
        shadow_hub.begin_cycle()
        assert await shadow_hub.get_shadow_payload(eglc) is None
        assert attempts == 2

        mos_attempts = 0

        def mos_handler(_request: httpx.Request) -> httpx.Response:
            nonlocal mos_attempts
            mos_attempts += 1
            raise httpx.ConnectTimeout("mos down")

        mos_client = httpx.AsyncClient(transport=httpx.MockTransport(mos_handler))
        try:
            mos_hub = ExternalMosFeedHub(
                clock=clock,
                client=mos_client,
                enabled=True,
                refresh_minutes=60,
                failure_cooldown_minutes=20,
            )
            assert await mos_hub.get_anchors(eglc, date(2026, 12, 21)) == {}
            first_calls = mos_attempts
            assert first_calls > 0
            clock.advance(timedelta(minutes=10))
            assert await mos_hub.get_anchors(eglc, date(2026, 12, 21)) == {}
            assert mos_attempts == first_calls  # cached failure
            clock.advance(timedelta(minutes=11))
            assert await mos_hub.get_anchors(eglc, date(2026, 12, 21)) == {}
            assert mos_attempts > first_calls  # retries after 20m, NOT 60m
        finally:
            await mos_client.aclose()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_runtime_enriches_once_per_station_and_forwards_active_events(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        eglc = get_station("EGLC")
        assert eglc is not None
        ev1 = _make_event(eglc, date(2026, 12, 20), "ev-eglc-1")
        ev2 = _make_event(eglc, date(2026, 12, 21), "ev-eglc-2")
        ev3 = _make_event(eglc, date(2026, 12, 22), "ev-eglc-3")
        for ev in (ev1, ev2, ev3):
            await db.upsert_weather_event(ev)

        app = FastAPI()
        app.state.db = db
        app.state.clock = clock
        app.state.archive_dir = str(tmp_path / "archive")
        archive = ParquetArchiveStore(base_dir=app.state.archive_dir)
        app.state.parquet_archive = archive

        class _FakeRadar:
            latest_speci_alerts: dict[str, Any] = {}

            async def sync_once(self) -> Any:
                return await self.get_state()

            async def get_state(self) -> Any:
                class _Entry:
                    def __init__(self, e: WeatherEvent) -> None:
                        self.event = e

                class _State:
                    stations = [_Entry(ev1), _Entry(ev2), _Entry(ev3)]

                return _State()

            async def broadcast_live_tick(self, _min: float) -> None:
                return None

            async def broadcast_state(self, _state: Any) -> None:
                return None

        app.state.radar_service = _FakeRadar()
        app.state.clob_stream = _OfflineClobStream()
        app.state.ensemble_fetcher = _NoNetworkEnsembleFetcher()

        hub_calls = {"mos": 0, "shadow": 0, "direct": 0}
        seen_active_len: list[int] = []

        class _SpyMos:
            async def enrich_ensemble_for_dates(self, snap: EnsembleSnapshot, *_args: Any, **_kwargs: Any) -> EnsembleSnapshot:
                hub_calls["mos"] += 1
                return snap

        class _SpyShadow:
            def begin_cycle(self) -> None:
                return None

            async def enrich_ensemble(self, snap: EnsembleSnapshot, *_args: Any, **_kwargs: Any) -> EnsembleSnapshot:
                hub_calls["shadow"] += 1
                return snap

        class _SpyDirect:
            async def get_shadow_payload(self, _st: Station, *, active_events: Any = ()) -> dict[str, Any]:
                hub_calls["direct"] += 1
                seen_active_len.append(len(list(active_events)))
                return {"probe": 1}

        rt = AutonomousRuntime(app, ensemble_refresh_minutes=180, orderbook_archive_interval_seconds=0)
        rt._get_mos_feed_hub = lambda: _SpyMos()  # type: ignore[method-assign]
        rt._get_shadow_feed_hub = lambda: _SpyShadow()  # type: ignore[method-assign]
        rt._get_direct_nwp_shadow_feed = lambda: _SpyDirect()  # type: ignore[method-assign]
        rt._ensemble_warmed_from_archive = True
        fetched_ts = t0 - timedelta(minutes=10)
        rt._ensemble_cache["EGLC"] = _make_ensemble(
            eglc,
            ev1.event_id,
            datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc),
            hours=120,
            fetched_at_utc=fetched_ts,
        )
        rt._archived_ensemble_keys.add(("EGLC", fetched_ts.isoformat()))

        await rt.run_cycle()
        assert hub_calls == {"mos": 1, "shadow": 1, "direct": 1}
        assert seen_active_len == [3]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_orderbook_archive_runs_while_cycle_lock_held(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        eglc = get_station("EGLC")
        assert eglc is not None
        ev = _make_event(eglc, date(2026, 12, 20), "ev-ob-1")
        await db.upsert_weather_event(ev)

        app = FastAPI()
        app.state.db = db
        app.state.clock = clock
        archive = ParquetArchiveStore(base_dir=tmp_path / "archive")
        app.state.parquet_archive = archive

        snap = OrderBookSnapshot(
            event_id=ev.event_id,
            market_id=ev.buckets[0].market_id,
            bucket_id=ev.buckets[0].bucket_id,
            token_id=ev.buckets[0].token_id,
            best_bid=0.40,
            best_ask=0.42,
            midpoint=0.41,
            spread=0.02,
            bids=[OrderLevel(price=0.40, size=10.0)],
            asks=[OrderLevel(price=0.42, size=10.0)],
            timestamp_utc=t0,
            ingested_at_utc=t0,
            is_stale=False,
        )

        class _FakeStream:
            def get_snapshot(self, token_id: str, **_kwargs: Any) -> OrderBookSnapshot | None:
                return snap if token_id == ev.buckets[0].token_id else None

        app.state.clob_stream = _FakeStream()
        rt = AutonomousRuntime(app, orderbook_archive_interval_seconds=60)
        rt._reactive_events_by_id = {ev.event_id: ev}

        async with rt._cycle_lock:
            written = await asyncio.wait_for(rt.archive_orderbooks_once(), timeout=2.0)
        assert written == 1
        reloaded = archive.read_orderbook_snapshots()
        assert len(reloaded) == 1
        assert reloaded[0].token_id == ev.buckets[0].token_id
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_signals_index_and_prediction_snapshot_dedupe() -> None:
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    db = Database(":memory:")
    await db.initialize()
    try:
        async with db.conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT fair_probability FROM signals
            WHERE event_id = ? AND bucket_id = ? AND side = 'BUY' AND outcome_side = ?
            ORDER BY created_at_utc DESC, rowid DESC LIMIT 1
            """,
            ("e1", "b1", "YES"),
        ) as cur:
            plan = [str(r[3]) for r in await cur.fetchall()]
        assert any("idx_signals_event_bucket_side_ts" in line for line in plan), plan

        eglc = get_station("EGLC")
        assert eglc is not None
        ev = _make_event(eglc, date(2026, 12, 20), "ev-pred-1")
        await db.upsert_weather_event(ev)
        mv = (await db.get_active_model_version()).model_version
        app = FastAPI()
        app.state.db = db
        rt = AutonomousRuntime(
            app,
            prediction_save_min_delta=0.005,
            prediction_save_heartbeat_minutes=60,
        )

        # Initial save persists
        assert await rt._maybe_save_prob_snapshot(db, _make_prob_snap(ev, mv, 0.5000, t0), t0) is True
        # Micro-drift (0.002 < 0.005) within 60m is skipped
        assert (
            await rt._maybe_save_prob_snapshot(db, _make_prob_snap(ev, mv, 0.5020, t0 + timedelta(minutes=10)), t0 + timedelta(minutes=10))
            is False
        )
        # Material drift (0.006 >= 0.005) persists immediately
        assert (
            await rt._maybe_save_prob_snapshot(db, _make_prob_snap(ev, mv, 0.5060, t0 + timedelta(minutes=15)), t0 + timedelta(minutes=15))
            is True
        )
        # Impossibility flip persists immediately even if probability identical
        assert (
            await rt._maybe_save_prob_snapshot(
                db, _make_prob_snap(ev, mv, 0.5060, t0 + timedelta(minutes=16), imp0=True), t0 + timedelta(minutes=16)
            )
            is True
        )
        # Heartbeat at +61m persists
        assert (
            await rt._maybe_save_prob_snapshot(
                db, _make_prob_snap(ev, mv, 0.5060, t0 + timedelta(minutes=77), imp0=True), t0 + timedelta(minutes=77)
            )
            is True
        )
        async with db.conn.execute("SELECT COUNT(*) FROM predictions") as cur:
            total = (await cur.fetchone())[0]
        assert total == 8  # 4 saves * 2 buckets
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_build_terminal_views_no_list_iterator_error() -> None:
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    db = Database(":memory:")
    await db.initialize()
    try:
        eglc = get_station("EGLC")
        assert eglc is not None
        ev = _make_event(eglc, date(2026, 12, 20), "ev-tv-1")
        await db.upsert_weather_event(ev)
        model_versions = await db.list_model_versions()
        strategy_versions = await db.list_strategy_versions()
        mv = model_versions[0].model_version
        sv = strategy_versions[0].strategy_version

        screener, xrays = _build_terminal_views(
            now=t0,
            events=[ev],
            model_versions=model_versions,
            strategy_versions=strategy_versions,
            selected_mv=mv,
            selected_sv=sv,
            probs_by_event={ev.event_id: _make_prob_snap(ev, mv, 0.5, t0)},
            books_by_event={},
            ensembles_by_event={},
            metars_by_station={},
            orders=[],
            fills=[],
            positions=[],
            audit_items=[],
        )
        assert len(screener) == 1
        assert ev.event_id in xrays
    finally:
        await db.close()


def test_ws_stream_swallows_send_after_close_runtime_error() -> None:
    """Client disconnect between accept() and send_json() raises WebSocketDisconnected(RuntimeError)."""
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnected

    from weather_quant.api.app import create_app

    app = create_app(db_path=":memory:", enable_background_poll=False)
    orig_get_state = app.state.radar_service.get_state

    async def _boom() -> Any:
        raise WebSocketDisconnected('Cannot call "send" once a close message has been sent.')

    app.state.radar_service.get_state = _boom
    try:
        with TestClient(app) as client:
            with client.websocket_connect("/ws/stream"):
                pass
    finally:
        app.state.radar_service.get_state = orig_get_state


@pytest.mark.asyncio
async def test_runtime_skips_expired_events_without_open_positions_or_orders(tmp_path: Path) -> None:
    """run_cycle passes only active events + expired events that still have open positions/orders."""
    from weather_quant.domain.models import PositionRecord

    t0 = datetime(2026, 12, 20, 14, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        eglc = get_station("EGLC")
        assert eglc is not None
        ev_old_clean = _make_event(eglc, date(2026, 12, 15), "ev-old-clean")
        ev_old_open = _make_event(eglc, date(2026, 12, 18), "ev-old-open")
        ev_live = _make_event(eglc, date(2026, 12, 21), "ev-live")
        for ev in (ev_old_clean, ev_old_open, ev_live):
            await db.upsert_weather_event(ev)

        app = FastAPI()
        app.state.db = db
        app.state.clock = clock
        app.state.archive_dir = str(tmp_path / "archive")
        app.state.parquet_archive = ParquetArchiveStore(base_dir=app.state.archive_dir)

        class _FakeRadar:
            latest_speci_alerts: dict[str, Any] = {}

            async def sync_once(self) -> Any:
                return await self.get_state()

            async def get_state(self) -> Any:
                class _Entry:
                    def __init__(self, e: WeatherEvent) -> None:
                        self.event = e

                class _State:
                    stations = [_Entry(ev_old_clean), _Entry(ev_old_open), _Entry(ev_live)]

                return _State()

            async def broadcast_live_tick(self, _min: float) -> None:
                return None

            async def broadcast_state(self, _state: Any) -> None:
                return None

        app.state.radar_service = _FakeRadar()
        app.state.clob_stream = _OfflineClobStream()
        app.state.ensemble_fetcher = _NoNetworkEnsembleFetcher()

        rt = AutonomousRuntime(app, ensemble_refresh_minutes=180, orderbook_archive_interval_seconds=0)
        rt._ensemble_warmed_from_archive = True
        rt._ensemble_cache["EGLC"] = _make_ensemble(eglc, ev_live.event_id, t0 - timedelta(minutes=10), hours=96)
        rt._archived_ensemble_keys.add(("EGLC", (t0 - timedelta(minutes=10)).isoformat()))

        eng = await rt._get_strategy_engine()
        active_mv = (await db.get_active_model_version()).model_version
        active_sv = (await db.get_active_strategy_version()).strategy_version
        # Seed an OPEN position on expired ev_old_open (with no METAR so settle_expired_events leaves it OPEN).
        await eng.store.upsert_position(
            PositionRecord(
                position_id="pos-exp-open",
                event_id=ev_old_open.event_id,
                station_icao="EGLC",
                bucket_id=ev_old_open.buckets[0].bucket_id,
                bucket_label=ev_old_open.buckets[0].label,
                outcome_side="NO",
                shares=6.0,
                avg_entry_price=0.75,
                cost_basis_usd=4.5,
                mark_price=0.75,
                unrealized_pnl_usd=0.0,
                realized_pnl_usd=0.0,
                status="OPEN",
                model_version=active_mv,
                strategy_version=active_sv,
                updated_at_utc=t0 - timedelta(days=1),
            )
        )
        await db.conn.commit()

        seen_event_ids: list[str] = []
        orig_run_cycle = eng.run_cycle

        async def _spy_run_cycle(events_arg: Any, *args: Any, **kwargs: Any) -> Any:
            seen_event_ids.extend(e.event_id for e in events_arg)
            return await orig_run_cycle(events_arg, *args, **kwargs)

        eng.run_cycle = _spy_run_cycle  # type: ignore[method-assign]
        await rt.run_cycle()

        assert "ev-live" in seen_event_ids
        assert "ev-old-open" in seen_event_ids
        assert "ev-old-clean" not in seen_event_ids
        assert "ev-old-clean" not in rt._reactive_events_by_id
        assert "ev-live" in rt._reactive_events_by_id
        assert "ev-old-open" in rt._reactive_events_by_id
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_metar_fetcher_isolates_partial_batch_timeout() -> None:
    import httpx
    from weather_quant.metar.fetcher import HttpWorldFeed

    def _handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params.get("ids", "")
        if "KLGA" in ids:
            raise httpx.ReadTimeout("simulated aviationweather timeout", request=request)
        return httpx.Response(200, text="METAR EGLC 230450Z 25008KT 9999 FEW030 08/05 Q1015\n")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        feed = HttpWorldFeed(client=client, backfill_batch_size=1)
        lines = await feed.fetch_metar_reports(["EGLC", "KLGA"])
        assert len(lines) == 1
        assert "EGLC" in lines[0]
        assert "EGLC" in feed._backfilled_icaos
        assert "KLGA" not in feed._backfilled_icaos
    finally:
        await client.aclose()
