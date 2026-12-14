"""Tests for Points 3 & 4: targeted reprice fix, SELL hysteresis, premarket lead cap & cheap FLB BUY NO."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EventProbabilitySnapshot,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    WeatherEvent,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    SYNOPTIC_CLUSTER_BY_STATION,
    StrategyEngine,
    v6_3_6_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_event(icao: str = "EDDM", local_date: date = date(2026, 12, 14), polarity: Polarity = Polarity.HIGHEST) -> WeatherEvent:
    st = get_station(icao)
    assert st is not None
    return WeatherEvent(
        event_id=f"evt-{icao}-{local_date.isoformat()}",
        slug=f"highest-temperature-in-{icao.lower()}",
        title=f"Highest temperature in {st.city}?",
        url="https://polymarket.com/event/test",
        station=st,
        local_date=local_date,
        polarity=polarity,
        remark_tenths_enabled=False,
        unit="C",
        buckets=[
            Bucket(bucket_id="b0", market_id="m0", token_id="t0", no_token_id="tn0", label="4°C", lower_bound=4.0, upper_bound=4.0, unit="C", outcome_index=0),
            Bucket(bucket_id="b1", market_id="m1", token_id="t1", no_token_id="tn1", label="5°C", lower_bound=5.0, upper_bound=5.0, unit="C", outcome_index=1),
            Bucket(bucket_id="b2", market_id="m2", token_id="t2", no_token_id="tn2", label="6°C", lower_bound=6.0, upper_bound=6.0, unit="C", outcome_index=2),
        ],
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc),
    )


def _make_book(event_id: str, bucket_id: str, token_id: str, now: datetime, bid: float | None, ask: float | None) -> OrderBookSnapshot:
    bids = [OrderLevel(price=bid, size=100.0)] if bid is not None else []
    asks = [OrderLevel(price=ask, size=100.0)] if ask is not None else []
    mid = round((bid + ask) / 2.0, 4) if (bid is not None and ask is not None) else None
    spr = round(ask - bid, 4) if (bid is not None and ask is not None) else None
    return OrderBookSnapshot(
        event_id=event_id,
        bucket_id=bucket_id,
        token_id=token_id,
        bids=bids,
        asks=asks,
        best_bid=bid,
        best_ask=ask,
        midpoint=mid,
        spread=spr,
        tick_size=0.01,
        ingested_at_utc=now,
        is_stale=False,
    )


def test_15_new_stations_mapped_in_synoptic_cluster_table() -> None:
    for icao in ("FACT", "MPMG", "OEJN", "OPKC", "RCSS", "RPLL", "WMKK", "ZBAA", "ZGGG", "ZGSZ", "ZHHH", "ZSPD", "ZSQD", "ZUCK", "ZUUU"):
        assert icao in SYNOPTIC_CLUSTER_BY_STATION


@pytest.mark.asyncio
async def test_fix_reprice_pass_params_eliminates_modal_cancel_replace_loop(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
    clock = VirtualClock(now)
    db = Database(str(tmp_path / "reprice.db"))
    await db.initialize()
    try:
        ev = _make_event("EDDM", date(2026, 12, 14), Polarity.HIGHEST)
        await db.upsert_weather_event(ev)

        base_m = v6_3_6_multi_kelly_strict_manifest(now)
        manifest = base_m.model_copy(
            update={
                "strategy_version": "kelly-test-reprice-fix",
                "config_json": {
                    **base_m.config_json,
                    "fix_reprice_pass_params": True,
                    "spread_inside_reprice_ticks": 2,
                },
            }
        )
        # b1 is modal bucket (fair YES=0.35 -> fair NO=0.65, modal req_edge=0.12 -> max NO limit=0.53)
        # Use b1 with fair YES=0.20 (fair NO=0.80 -> large Kelly size > 6 shares) and modal_no_kelly_multiplier=1.0
        manifest = base_m.model_copy(
            update={
                "strategy_version": "kelly-test-reprice-fix",
                "config_json": {
                    **base_m.config_json,
                    "fix_reprice_pass_params": True,
                    "spread_inside_reprice_ticks": 2,
                    "modal_no_kelly_multiplier": 1.0,
                },
            }
        )
        executor = PaperExecutor(db=db, clock=clock)
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest)
        await engine.initialize()

        probs = EventProbabilitySnapshot(
            event_id=ev.event_id,
            station_icao="EDDM",
            model_version="m-test",
            computed_at_utc=now,
            buckets=[
                BucketFairProbability(event_id=ev.event_id, bucket_id="b0", label="4°C", fair_probability=0.40, model_version="m-test"),
                BucketFairProbability(event_id=ev.event_id, bucket_id="b1", label="5°C", fair_probability=0.20, model_version="m-test"),
                BucketFairProbability(event_id=ev.event_id, bucket_id="b2", label="6°C", fair_probability=0.40, model_version="m-test"),
            ],
            probability_sum=1.0,
        )
        books = {
            "b0": _make_book(ev.event_id, "b0", "t0", now, bid=0.38, ask=0.42),
            "b1": _make_book(ev.event_id, "b1", "t1", now, bid=None, ask=0.52),  # NO bid=0.48, ask=None
            "b2": _make_book(ev.event_id, "b2", "t2", now, bid=0.38, ask=0.42),
        }

        r1 = await engine.tick_event(ev, probs, books)
        assert len(r1.placed) >= 1
        # Tick 2 (10s later, unchanged book): fix_reprice_pass_params must NOT cancel & replace the resting order!
        clock.advance(timedelta(seconds=10))
        books2 = {k: v.model_copy(update={"ingested_at_utc": clock.now()}) for k, v in books.items()}
        r2 = await engine.tick_event(ev, probs, books2)
        assert r2.cancelled == []
        assert r2.placed == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_premarket_lead_cap_and_cheap_flb_buy_no(tmp_path: Path) -> None:
    # Event local_date = Dec 15; now = Dec 13 18:00Z -> ~29h before Dec 15 00:00 Europe/Berlin (23:00Z Dec 14)
    now_far = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
    clock = VirtualClock(now_far)
    db = Database(str(tmp_path / "flb.db"))
    await db.initialize()
    try:
        ev = _make_event("EDDM", date(2026, 12, 15), Polarity.HIGHEST)
        await db.upsert_weather_event(ev)

        base_m = v6_3_6_multi_kelly_strict_manifest(now_far)
        manifest = base_m.model_copy(
            update={
                "strategy_version": "kelly-test-lead-flb",
                "config_json": {
                    **base_m.config_json,
                    "max_premarket_lead_hours": 24.0,
                    "require_two_sided_buy_no": True,
                    "max_buy_no_spread": 0.15,
                    "enable_cheap_flb_buy_no": True,
                    "cheap_flb_min_buy_no_price": 0.15,
                    "cheap_flb_max_hours_to_peak": 12.0,
                    "cheap_flb_min_edge": 0.08,
                    "modal_no_min_edge": 0.08,
                    "modal_no_kelly_multiplier": 1.0,
                    "forbid_intraday_buy_no": False,
                },
            }
        )
        executor = PaperExecutor(db=db, clock=clock)
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest)
        await engine.initialize()

        probs_far = EventProbabilitySnapshot(
            event_id=ev.event_id,
            station_icao="EDDM",
            model_version="m-test",
            computed_at_utc=now_far,
            buckets=[
                BucketFairProbability(event_id=ev.event_id, bucket_id="b0", label="4°C", fair_probability=0.16, model_version="m-test"),
                BucketFairProbability(event_id=ev.event_id, bucket_id="b1", label="5°C", fair_probability=0.58, model_version="m-test"),
                BucketFairProbability(event_id=ev.event_id, bucket_id="b2", label="6°C", fair_probability=0.26, model_version="m-test"),
            ],
            probability_sum=1.0,
        )
        books_far = {
            "b0": _make_book(ev.event_id, "b0", "t0", now_far, bid=0.33, ask=0.37),
            "b1": _make_book(ev.event_id, "b1", "t1", now_far, bid=0.45, ask=0.49),
            "b2": _make_book(ev.event_id, "b2", "t2", now_far, bid=0.16, ask=0.20),
        }
        # > 24h before local_date start -> blocked by max_premarket_lead_hours
        r_far = await engine.tick_event(ev, probs_far, books_far)
        assert r_far.placed == []

        # Advance to ~5.5h before Dec 15 15:00 local (08:30Z Dec 15, outside blackout): overheated YES at 0.72-0.76 -> NO at 0.24-0.28!
        now_near = datetime(2026, 12, 15, 8, 30, tzinfo=timezone.utc)
        clock.set(now_near)
        probs_near = probs_far.model_copy(update={"computed_at_utc": now_near})
        books_near = {
            "b0": _make_book(ev.event_id, "b0", "t0", now_near, bid=0.10, ask=0.14),
            "b1": _make_book(ev.event_id, "b1", "t1", now_near, bid=0.72, ask=0.76),
            "b2": _make_book(ev.event_id, "b2", "t2", now_near, bid=0.12, ask=0.16),
        }
        r_near = await engine.tick_event(ev, probs_near, books_near)
        assert any(o.bucket_id == "b1" and o.outcome_side == "NO" and 0.15 <= o.limit_price < 0.45 for o in r_near.placed)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_exit_reprice_hysteresis_keeps_resting_sell_within_band(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 10, 30, tzinfo=timezone.utc)
    clock = VirtualClock(now)
    db = Database(str(tmp_path / "exit_hyst.db"))
    await db.initialize()
    try:
        ev = _make_event("EDDM", date(2026, 12, 14), Polarity.HIGHEST)
        await db.upsert_weather_event(ev)
        base_m = v6_3_6_multi_kelly_strict_manifest(now)
        manifest = base_m.model_copy(
            update={
                "strategy_version": "kelly-test-exit-hyst",
                "config_json": {
                    **base_m.config_json,
                    "exit_reprice_hysteresis_ticks": 3,
                },
            }
        )
        executor = PaperExecutor(db=db, clock=clock)
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest)
        await engine.initialize()

        # Seed an open NO position bought at 0.60, now converged so profit-take SELL NO rests at 0.78
        from weather_quant.domain.models import PositionRecord

        pos = PositionRecord(
            position_id="pos-hyst-1",
            event_id=ev.event_id,
            station_icao="EDDM",
            bucket_id="b1",
            bucket_label="5°C",
            outcome_side="NO",
            shares=8.0,
            avg_entry_price=0.60,
            cost_basis_usd=4.80,
            mark_price=0.75,
            unrealized_pnl_usd=1.20,
            realized_pnl_usd=0.0,
            status="OPEN",
            model_version="m-test",
            strategy_version=manifest.strategy_version,
            updated_at_utc=now,
        )
        await engine.store.ensure_model_version("m-test", now)
        await engine.store.upsert_position(pos)

        probs = EventProbabilitySnapshot(
            event_id=ev.event_id,
            station_icao="EDDM",
            model_version="m-test",
            computed_at_utc=now,
            buckets=[
                BucketFairProbability(event_id=ev.event_id, bucket_id="b0", label="4°C", fair_probability=0.39, model_version="m-test"),
                BucketFairProbability(event_id=ev.event_id, bucket_id="b1", label="5°C", fair_probability=0.22, model_version="m-test"),
                BucketFairProbability(event_id=ev.event_id, bucket_id="b2", label="6°C", fair_probability=0.39, model_version="m-test"),
            ],
            probability_sum=1.0,
        )
        # YES bid=0.20 ask=0.24 => NO bid=0.76 ask=0.80 -> passive SELL NO = 0.79 (residual = 0.78 - 0.79 <= 0.015)
        books1 = {
            "b0": _make_book(ev.event_id, "b0", "t0", now, bid=0.38, ask=0.40),
            "b1": _make_book(ev.event_id, "b1", "t1", now, bid=0.20, ask=0.24),
            "b2": _make_book(ev.event_id, "b2", "t2", now, bid=0.38, ask=0.40),
        }
        r1 = await engine.tick_event(ev, probs, books1)
        sell_orders = [o for o in r1.placed if o.side == "SELL" and o.outcome_side == "NO"]
        assert len(sell_orders) == 1
        orig_oid = sell_orders[0].order_id
        orig_px = sell_orders[0].limit_price

        # Book shifts by 1 tick (within 3-tick hysteresis): SELL must NOT be cancelled/replaced!
        clock.advance(timedelta(seconds=10))
        books2 = {
            "b0": _make_book(ev.event_id, "b0", "t0", clock.now(), bid=0.38, ask=0.40),
            "b1": _make_book(ev.event_id, "b1", "t1", clock.now(), bid=0.21, ask=0.25),
            "b2": _make_book(ev.event_id, "b2", "t2", clock.now(), bid=0.38, ask=0.40),
        }
        r2 = await engine.tick_event(ev, probs, books2)
        assert orig_oid not in r2.cancelled
        assert [o for o in r2.placed if o.side == "SELL"] == []
        assert abs(orig_px - 0.79) < 0.02
    finally:
        await db.close()
