"""TDD tests for Phase P0 integrity fixes (full-day coverage, shadow dedupe, honest maker CLV)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
import pytest

from weather_quant.api.runtime import _ensemble_covers_event_date
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.feeds.shadow_models import ShadowModelFeedHub
from weather_quant.probability.engine import (
    build_daily_bias_observations_from_history,
)
from weather_quant.probability.ensemble_fetcher import OpenMeteoEnsembleFetcher
from weather_quant.replay.runner import _select_freshest_ensemble


def _make_kdal_station() -> Station:
    return Station(
        icao="KDAL",
        name="Dallas Love Field",
        city="Dallas",
        lat=32.8471,
        lon=-96.8518,
        elevation_m=148.0,
        timezone="America/Chicago",
        country="US",
    )


def _make_kdal_event(local_day: date) -> WeatherEvent:
    station = _make_kdal_station()
    return WeatherEvent(
        event_id="ev-kdal-p0",
        slug="kdal-highest-p0",
        title="Highest temperature in Dallas?",
        url="https://polymarket.com/event/kdal-highest-p0",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="F",
        buckets=[
            Bucket(
                bucket_id="b0",
                market_id="m0",
                token_id="tok-yes-0",
                no_token_id="tok-no-0",
                label="65°F or below",
                lower_bound=None,
                upper_bound=65.0,
                unit="F",
                outcome_index=0,
            ),
            Bucket(
                bucket_id="b1",
                market_id="m1",
                token_id="tok-yes-1",
                no_token_id="tok-no-1",
                label="66°F or higher",
                lower_bound=66.0,
                upper_bound=None,
                unit="F",
                outcome_index=1,
            ),
        ],
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc),
    )


def _make_hourly_ensemble(
    *,
    station: Station,
    event_id: str,
    local_day: date,
    n_hours: int,
    ingested_at_utc: datetime,
    temp_c: float = 18.0,
) -> EnsembleSnapshot:
    tz = ZoneInfo(station.timezone)
    start_local = datetime(local_day.year, local_day.month, local_day.day, 0, 0, tzinfo=tz)
    timestamps = [
        (start_local + timedelta(hours=h)).astimezone(timezone.utc) for h in range(n_hours)
    ]
    return EnsembleSnapshot(
        event_id=event_id,
        station_icao=station.icao,
        fetched_at_utc=ingested_at_utc,
        ingested_at_utc=ingested_at_utc,
        models=["ecmwf_ifs025"],
        member_count=2,
        hourly_timestamps_utc=timestamps,
        member_temps_c=[[temp_c] * n_hours, [temp_c + 0.5] * n_hours],
    )


@pytest.mark.asyncio
async def test_ensemble_fetcher_and_shadow_hub_request_five_forecast_days() -> None:
    """Both Open-Meteo ensemble and shadow hubs must request forecast_days >= 5 so D+2 local days are never truncated."""
    captured_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_params.append(dict(request.url.params))
        payload = {
            "hourly": {
                "time": ["2026-12-04T00:00", "2026-12-04T01:00"],
                "temperature_2m_member01_ecmwf_ifs025": [10.0, 11.0],
                "temperature_2m_gfs_hrrr": [10.0, 11.0],
            }
        }
        return httpx.Response(200, text=json.dumps(payload))

    station = _make_kdal_station()
    clock = VirtualClock(datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = OpenMeteoEnsembleFetcher(clock=clock, client=client)
        await fetcher.fetch_ensemble(station, event_id="ev-1")

        shadow_hub = ShadowModelFeedHub(clock=clock, client=client, enabled=True)
        await shadow_hub.get_shadow_payload(station)

    assert len(captured_params) >= 2
    for params in captured_params:
        assert int(params.get("forecast_days", "0")) >= 5


def test_partial_day_ensemble_is_rejected_across_runtime_replay_and_bias() -> None:
    """Truncated local-day ensembles (e.g. 18h 00:00..17:00) must be rejected; 23h DST & 24h days accepted."""
    station = _make_kdal_station()
    local_day = date(2026, 12, 6)
    event = _make_kdal_event(local_day)
    tz = ZoneInfo(station.timezone)
    ingested = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    truncated_18h = _make_hourly_ensemble(
        station=station,
        event_id=event.event_id,
        local_day=local_day,
        n_hours=18,
        ingested_at_utc=ingested,
    )
    dst_23h = _make_hourly_ensemble(
        station=station,
        event_id=event.event_id,
        local_day=local_day,
        n_hours=23,
        ingested_at_utc=ingested,
    )
    full_24h = _make_hourly_ensemble(
        station=station,
        event_id=event.event_id,
        local_day=local_day,
        n_hours=24,
        ingested_at_utc=ingested,
    )

    assert _ensemble_covers_event_date(truncated_18h, event) is False
    assert _ensemble_covers_event_date(dst_23h, event) is True
    assert _ensemble_covers_event_date(full_24h, event) is True

    # Replay selector must never fall back to a truncated ensemble when no full-day ensemble exists
    assert _select_freshest_ensemble(event, truncated_18h, truncated_18h, tz) is None
    assert _select_freshest_ensemble(event, truncated_18h, full_24h, tz) is not None

    # Historical bias builder must ignore truncated ensembles for a prior day
    prior_day = date(2026, 12, 5)
    prior_truncated = _make_hourly_ensemble(
        station=station,
        event_id="ev-prior",
        local_day=prior_day,
        n_hours=18,
        ingested_at_utc=datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc),
    )
    prior_metars = [
        MetarObservation(
            station_icao=station.icao,
            raw_report=f"METAR KDAL 05{h:02d}53Z 00000KT 10SM CLR 18/05 A3000",
            observed_at_utc=datetime(2026, 12, 5, h, 53, tzinfo=tz).astimezone(timezone.utc),
            ingested_at_utc=datetime(2026, 12, 5, h, 55, tzinfo=tz).astimezone(timezone.utc),
            temp_c=18.0,
            whole_temp_c=18,
            is_routine=True,
        )
        for h in range(8, 16)
    ]
    obs = build_daily_bias_observations_from_history(
        station=station,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        ensembles=[prior_truncated],
        metars=prior_metars,
        before_local_date=local_day,
        window_days=30,
        decision_time_utc=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc),
        select_freshest_premarket=True,
    )
    assert obs == []


def test_parquet_dedupe_preserves_later_shadow_enrichment_and_hourly_updates(tmp_path) -> None:
    """dedupe_by_station_fetch must keep shadow enrichment and hourly HRRR updates while dropping exact duplicates."""
    from weather_quant.archive.parquet_store import ParquetArchiveStore

    store = ParquetArchiveStore(tmp_path / "archive")
    station = _make_kdal_station()
    local_day = date(2026, 12, 5)
    base_fetch = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    # 1. First write: raw ensemble without shadow_models (e.g. skipped by per-cycle shadow cap)
    snap_raw = _make_hourly_ensemble(
        station=station,
        event_id="ev-1",
        local_day=local_day,
        n_hours=24,
        ingested_at_utc=base_fetch,
    )
    # 2. Second write (5m later): same base fetched_at_utc, now enriched with shadow_models
    snap_sh1 = snap_raw.model_copy(
        update={
            "event_id": "ev-1",
            "ingested_at_utc": base_fetch + timedelta(minutes=5),
            "metadata": {
                "shadow_models": {
                    "fetched_at_utc": (base_fetch + timedelta(minutes=5)).isoformat(),
                    "highres": {"gfs_hrrr": {"hourly_c": [18.0] * 24}},
                }
            },
        }
    )
    # 3. Duplicate of snap_sh1 for another event_id of same station -> should be deduped
    snap_sh1_dup = snap_sh1.model_copy(update={"event_id": "ev-2"})
    # 4. Third write (1h later): fresh hourly HRRR update on same cached base ensemble
    snap_sh2 = snap_raw.model_copy(
        update={
            "event_id": "ev-1",
            "ingested_at_utc": base_fetch + timedelta(hours=1, minutes=5),
            "metadata": {
                "shadow_models": {
                    "fetched_at_utc": (base_fetch + timedelta(hours=1, minutes=5)).isoformat(),
                    "highres": {"gfs_hrrr": {"hourly_c": [19.0] * 24}},
                }
            },
        }
    )

    store.write_ensemble_snapshots([snap_raw])
    store.write_ensemble_snapshots([snap_sh1, snap_sh1_dup])
    store.write_ensemble_snapshots([snap_sh2])

    # Full read with dedupe_by_station_fetch=True must retain BOTH shadow updates and drop the duplicate
    loaded = store.read_ensemble_snapshots(dedupe_by_station_fetch=True)
    shadow_ts = [
        (s.metadata or {}).get("shadow_models", {}).get("fetched_at_utc")
        for s in loaded
        if isinstance((s.metadata or {}).get("shadow_models"), dict)
    ]
    assert len(shadow_ts) == 2
    assert (base_fetch + timedelta(minutes=5)).isoformat() in shadow_ts
    assert (base_fetch + timedelta(hours=1, minutes=5)).isoformat() in shadow_ts

    # Temporal integrity: at 12:30Z, only <= 12:30Z shadow snapshot may be visible
    loaded_before = store.read_ensemble_snapshots(
        decision_time=base_fetch + timedelta(minutes=30),
        dedupe_by_station_fetch=True,
    )
    shadow_before = [
        (s.metadata or {}).get("shadow_models", {}).get("fetched_at_utc")
        for s in loaded_before
        if isinstance((s.metadata or {}).get("shadow_models"), dict)
    ]
    assert shadow_before == [(base_fetch + timedelta(minutes=5)).isoformat()]


def test_read_latest_ensemble_station_day_preserves_asian_premarket_snapshot(tmp_path) -> None:
    """read_latest_ensemble_snapshots(dedupe_by='station_day', keep='latest') must not drop 14:30Z premarket for Asia/Tokyo."""
    from weather_quant.archive.parquet_store import ParquetArchiveStore

    store = ParquetArchiveStore(tmp_path / "archive")
    rjtt = Station(
        icao="RJTT",
        name="Tokyo Haneda",
        city="Tokyo",
        lat=35.5533,
        lon=139.7811,
        elevation_m=6.0,
        timezone="Asia/Tokyo",
        country="JP",
    )
    target_day = date(2026, 12, 4)
    # 14:30 UTC Dec 3 == 23:30 JST Dec 3 (freshest premarket before Dec 4 02:00 JST!)
    premarket_snap = _make_hourly_ensemble(
        station=rjtt,
        event_id="ev-rjtt-pre",
        local_day=target_day,
        n_hours=24,
        ingested_at_utc=datetime(2026, 12, 3, 14, 30, tzinfo=timezone.utc),
    )
    # 23:30 UTC Dec 3 == 08:30 JST Dec 4 (already daytime in Tokyo, rejected by <= 02:00 JST cutoff!)
    daytime_snap = _make_hourly_ensemble(
        station=rjtt,
        event_id="ev-rjtt-day",
        local_day=target_day,
        n_hours=24,
        ingested_at_utc=datetime(2026, 12, 3, 23, 30, tzinfo=timezone.utc),
    )
    store.write_ensemble_snapshots([premarket_snap, daytime_snap])

    latest_snaps = store.read_latest_ensemble_snapshots(
        dedupe_by="station_day",
        keep="latest",
    )
    ingested_times = {s.ingested_at_utc for s in latest_snaps}
    assert datetime(2026, 12, 3, 14, 30, tzinfo=timezone.utc) in ingested_times


@pytest.mark.asyncio
async def test_runtime_shadow_enrichment_advances_ingested_at_utc(tmp_path) -> None:
    """When AutonomousRuntime attaches fresher shadow_models to a cached ensemble, archived ingested_at_utc must advance to now_utc."""
    from fastapi import FastAPI
    from weather_quant.api.runtime import AutonomousRuntime
    from weather_quant.archive.parquet_store import ParquetArchiveStore

    app = FastAPI()
    rt = AutonomousRuntime(app)
    archive = ParquetArchiveStore(tmp_path / "archive")
    station = _make_kdal_station()
    event = _make_kdal_event(date(2026, 12, 5))

    t0 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 4, 13, 0, tzinfo=timezone.utc)
    cached_base = _make_hourly_ensemble(
        station=station,
        event_id=event.event_id,
        local_day=event.local_date,
        n_hours=24,
        ingested_at_utc=t0,
    )
    rt._ensemble_cache[station.icao] = cached_base
    rt._archived_ensemble_keys.add((station.icao, t0.isoformat()))

    class _FakeShadowHub:
        async def enrich_ensemble(self, snap: EnsembleSnapshot, _st: Station) -> EnsembleSnapshot:
            meta = dict(snap.metadata or {})
            meta["shadow_models"] = {"fetched_at_utc": t1.isoformat(), "highres": {}}
            return snap.model_copy(update={"metadata": meta})

    class _UnusedFetcher:
        async def fetch_ensemble(self, *args, **kwargs):
            raise AssertionError("Should use cached ensemble within refresh interval")

    out = await rt._ensure_event_ensemble(
        event,
        _UnusedFetcher(),  # type: ignore[arg-type]
        archive,
        t1,
        shadow_hub=_FakeShadowHub(),  # type: ignore[arg-type]
    )
    assert out is not None
    assert out.ingested_at_utc == t1

    archived = archive.read_ensemble_snapshots(dedupe_by_station_fetch=False)
    assert len(archived) == 1
    assert archived[0].ingested_at_utc == t1
    assert archived[0].metadata["shadow_models"]["fetched_at_utc"] == t1.isoformat()


@pytest.mark.asyncio
async def test_paper_executor_records_pre_fill_midpoint_for_passive_maker_sweep() -> None:
    """Passive maker fills swept by an adverse book move must stamp pre-fill midpoint, not post-sweep midpoint."""
    from weather_quant.domain.models import OrderBookSnapshot, OrderLevel
    from weather_quant.storage.database import Database
    from weather_quant.strategy.engine import StrategyStore
    from weather_quant.strategy.paper_executor import PaperExecutor

    t0 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        from weather_quant.strategy.engine import StrategyEngine, v6_1_2_multi_kelly_strict_manifest

        store = StrategyStore(db)
        event = _make_kdal_event(date(2026, 12, 5))
        await db.upsert_weather_event(event)
        executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=False)
        executor.register_event(event)
        await StrategyEngine(
            db=db,
            executor=executor,
            clock=clock,
            manifest=v6_1_2_multi_kelly_strict_manifest(t0),
        ).initialize()

        # Initial two-sided book before order placement: bid=0.50, ask=0.52 -> mid=0.51
        book_before = OrderBookSnapshot(
            event_id=event.event_id,
            bucket_id="b0",
            token_id="tok-yes-0",
            bids=[OrderLevel(price=0.50, size=100.0)],
            asks=[OrderLevel(price=0.52, size=100.0)],
            best_bid=0.50,
            best_ask=0.52,
            midpoint=0.51,
            spread=0.02,
            tick_size=0.01,
            ingested_at_utc=t0,
            is_stale=False,
        )
        await executor.on_book(book_before)

        from weather_quant.domain.models import MakerOrder

        order = await executor.place_order(
            MakerOrder(
                order_id="ord-p0-maker-1",
                event_id=event.event_id,
                station_icao=event.station.icao,
                bucket_id="b0",
                token_id="tok-yes-0",
                side="BUY",
                outcome_side="YES",
                limit_price=0.50,
                size_shares=10.0,
                size_usd=5.0,
                post_only=True,
                phase="PREMARKET_ENTRY",
                expected_edge=0.08,
                model_version="ensemble-3layer-v1",
                strategy_version="kelly-multi-strict-v6.1.2",
                status="OPEN",
                created_at_utc=t0,
                updated_at_utc=t0,
            ),
        )
        assert order.status == "OPEN"

        # Informed trader sweeps the book down to bid=0.41, ask=0.45 (post-sweep mid=0.43)
        clock.advance(timedelta(minutes=2))
        t1 = clock.now()
        book_sweep = OrderBookSnapshot(
            event_id=event.event_id,
            bucket_id="b0",
            token_id="tok-yes-0",
            bids=[OrderLevel(price=0.41, size=100.0)],
            asks=[OrderLevel(price=0.45, size=100.0)],
            best_bid=0.41,
            best_ask=0.45,
            midpoint=0.43,
            spread=0.04,
            tick_size=0.01,
            ingested_at_utc=t1,
            is_stale=False,
        )
        fills = await executor.on_book(book_sweep)
        assert len(fills) == 1
        assert fills[0].is_maker is True
        assert fills[0].fill_price == pytest.approx(0.50)
        # Must record pre-sweep midpoint (0.51), NOT post-sweep midpoint (0.43)!
        assert fills[0].entry_midpoint == pytest.approx(0.51)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_taker_buy_rejects_one_sided_book_with_missing_best_bid() -> None:
    """_evaluate_taker_buy must reject one-sided books where best_bid is None instead of bypassing taker_max_spread."""
    from weather_quant.domain.models import OrderBookSnapshot, OrderLevel
    from weather_quant.storage.database import Database
    from weather_quant.strategy.engine import (
        StrategyEngine,
        StrategyParams,
        StrategyStore,
        v6_1_2_multi_kelly_strict_manifest,
    )
    from weather_quant.strategy.paper_executor import PaperExecutor

    t0 = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        store = StrategyStore(db)
        executor = PaperExecutor(db=db, store=store, clock=clock)
        manifest = v6_1_2_multi_kelly_strict_manifest(t0)
        manifest = manifest.model_copy(
            update={
                "config_json": {
                    **manifest.config_json,
                    "enable_selective_taker": True,
                    "taker_min_net_edge": 0.05,
                    "taker_max_spread": 0.10,
                }
            }
        )
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest)
        event = _make_kdal_event(date(2026, 12, 5))

        one_sided_book = OrderBookSnapshot(
            event_id=event.event_id,
            bucket_id="b0",
            token_id="tok-no-0",
            bids=[],
            asks=[OrderLevel(price=0.55, size=100.0)],
            best_bid=None,
            best_ask=0.55,
            midpoint=None,
            spread=None,
            tick_size=0.01,
            ingested_at_utc=t0,
            is_stale=False,
        )
        assert (
            engine._evaluate_taker_buy(
                one_sided_book,
                fair=0.80,
                event=event,
                min_price=0.45,
                max_price=0.70,
            )
            is None
        )

        two_sided_book = one_sided_book.model_copy(
            update={
                "bids": [OrderLevel(price=0.50, size=100.0)],
                "best_bid": 0.50,
                "midpoint": 0.525,
                "spread": 0.05,
            }
        )
        res = engine._evaluate_taker_buy(
            two_sided_book,
            fair=0.80,
            event=event,
            min_price=0.45,
            max_price=0.70,
        )
        assert res is not None
        assert res[0] == pytest.approx(0.55)
    finally:
        await db.close()


