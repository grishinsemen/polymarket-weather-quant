"""Unit tests for kelly-multi-strict-v6.3.4 (Premarket-First Pure Maker BUY NO & LOWEST premarket cap)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EventProbabilitySnapshot,
    MetarObservation,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    WeatherEvent,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    R_INTRADAY_NO_GUARD,
    R_NO_PRICE_BOUNDS,
    StrategyEngine,
    StrategyStore,
    v6_3_3_multi_kelly_strict_manifest,
    v6_3_4_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_event(polarity: Polarity, local_day: date, event_id: str) -> WeatherEvent:
    station = get_station("CYYZ")
    assert station is not None
    return WeatherEvent(
        event_id=event_id,
        slug=event_id,
        title=f"{polarity.value} temp in Toronto?",
        url=f"https://polymarket.com/event/{event_id}",
        station=station,
        local_date=local_day,
        polarity=polarity,
        remark_tenths_enabled=False,
        unit="C",
        discovered_at_utc=datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc),
        buckets=[
            Bucket(
                bucket_id="b0",
                market_id="m0",
                token_id="tok-yes-0",
                no_token_id="tok-no-0",
                label="6°C or below",
                lower_bound=None,
                upper_bound=6.0,
                unit="C",
                outcome_index=0,
            ),
            Bucket(
                bucket_id="b1",
                market_id="m1",
                token_id="tok-yes-1",
                no_token_id="tok-no-1",
                label="7°C",
                lower_bound=7.0,
                upper_bound=7.0,
                unit="C",
                outcome_index=1,
            ),
            Bucket(
                bucket_id="b2",
                market_id="m2",
                token_id="tok-yes-2",
                no_token_id="tok-no-2",
                label="8°C or higher",
                lower_bound=8.0,
                upper_bound=None,
                unit="C",
                outcome_index=2,
            ),
        ],
    )


def _book(event_id: str, bucket_id: str, token_id: str, bid: float, ask: float, now: datetime) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        event_id=event_id,
        bucket_id=bucket_id,
        token_id=token_id,
        bids=[OrderLevel(price=bid, size=200.0)],
        asks=[OrderLevel(price=ask, size=200.0)],
        best_bid=bid,
        best_ask=ask,
        midpoint=round((bid + ask) / 2.0, 4),
        spread=round(ask - bid, 4),
        tick_size=0.01,
        ingested_at_utc=now - timedelta(seconds=1),
        is_stale=False,
    )


def _probs(ev: WeatherEvent, p0: float, p1: float, p2: float, now: datetime) -> EventProbabilitySnapshot:
    return EventProbabilitySnapshot(
        event_id=ev.event_id,
        station_icao=ev.station.icao,
        local_date=ev.local_date,
        polarity=ev.polarity,
        model_version="emos-phys-ai-v4.6.1",
        computed_at_utc=now - timedelta(seconds=2),
        p10_c=5.5,
        p50_c=6.2,
        p90_c=7.8,
        buckets=[
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b0", label="6°C or below",
                raw_probability=p0, bias_corrected_probability=p0, fair_probability=p0,
                is_impossible=False, model_version="emos-phys-ai-v4.6.1",
            ),
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b1", label="7°C",
                raw_probability=p1, bias_corrected_probability=p1, fair_probability=p1,
                is_impossible=False, model_version="emos-phys-ai-v4.6.1",
            ),
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b2", label="8°C or higher",
                raw_probability=p2, bias_corrected_probability=p2, fair_probability=p2,
                is_impossible=False, model_version="emos-phys-ai-v4.6.1",
            ),
        ],
    )


@pytest.mark.asyncio
async def test_v6_3_4_blocks_intraday_buy_no_and_cancels_resting_premarket_no() -> None:
    db = Database(":memory:")
    await db.initialize()
    try:
        local_day = date(2026, 12, 5)
        # CYYZ is America/Toronto (UTC-5 in Dec):
        # 2026-12-05T03:20Z -> 2026-12-04 22:20 local (PREMARKET, outside blackout)
        # 2026-12-05T15:20Z -> 2026-12-05 10:20 local (INTRADAY, outside blackout)
        t_pre = datetime(2026, 12, 5, 3, 20, tzinfo=timezone.utc)
        t_intra = datetime(2026, 12, 5, 15, 35, tzinfo=timezone.utc)
        clock = VirtualClock(t_pre)
        store = StrategyStore(db)
        manifest = v6_3_4_multi_kelly_strict_manifest(t_pre)
        executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
        engine = StrategyEngine(db=db, store=store, clock=clock, manifest=manifest, executor=executor)
        await engine.initialize()

        event = _make_event(Polarity.HIGHEST, local_day, "ev-cyyz-high")
        executor.register_event(event)

        # b2 (non-neighbor of modal b0): YES bid=0.33, ask=0.35 -> NO bid=0.65, ask=0.67; fair_yes=0.17 -> fair_no=0.83
        books_pre = {
            "b0": _book(event.event_id, "b0", "tok-yes-0", 0.55, 0.57, t_pre),
            "b1": _book(event.event_id, "b1", "tok-yes-1", 0.09, 0.11, t_pre),
            "b2": _book(event.event_id, "b2", "tok-yes-2", 0.33, 0.35, t_pre),
        }
        res_pre = await engine.tick_event(
            event,
            _probs(event, 0.73, 0.10, 0.17, t_pre),
            books_pre,
            latest_metar=None,
        )
        assert len(res_pre.placed) == 1
        assert res_pre.placed[0].outcome_side == "NO"
        resting_order_id = res_pre.placed[0].order_id

        # Move into INTRADAY (with a Routine METAR on local_day):
        # resting Premarket BUY NO must be cancelled and no new Intraday BUY NO placed.
        clock.set(t_intra)
        metar_intra = MetarObservation(
            station_icao="CYYZ",
            observed_at_utc=datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc),
            ingested_at_utc=datetime(2026, 12, 5, 15, 2, tzinfo=timezone.utc),
            raw_report="METAR CYYZ 051500Z 18008KT 15SM FEW030 06/03 A3006",
            temp_c=6.0,
            whole_temp_c=6,
            is_routine=True,
            has_remark_tenths=False,
        )
        books_intra = {
            "b0": _book(event.event_id, "b0", "tok-yes-0", 0.55, 0.57, t_intra),
            "b1": _book(event.event_id, "b1", "tok-yes-1", 0.09, 0.11, t_intra),
            "b2": _book(event.event_id, "b2", "tok-yes-2", 0.33, 0.35, t_intra),
        }
        res_intra = await engine.tick_event(
            event,
            _probs(event, 0.73, 0.10, 0.17, t_intra),
            books_intra,
            latest_metar=metar_intra,
        )
        assert resting_order_id in res_intra.cancelled
        assert res_intra.placed == []
        assert R_INTRADAY_NO_GUARD in res_intra.skipped.get("b2", [])
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_v6_3_4_widens_lowest_premarket_no_cap_to_075_only() -> None:
    db = Database(":memory:")
    await db.initialize()
    try:
        local_day = date(2026, 12, 5)
        t_pre = datetime(2026, 12, 5, 3, 20, tzinfo=timezone.utc)
        clock = VirtualClock(t_pre)
        store = StrategyStore(db)
        base = v6_3_4_multi_kelly_strict_manifest(t_pre)
        manifest = base.model_copy(
            update={
                "strategy_version": "kelly-multi-strict-v6.3.4-test-cap75",
                "config_json": {**base.config_json, "lowest_premarket_max_buy_no_price": 0.75},
            }
        )
        executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
        engine = StrategyEngine(db=db, store=store, clock=clock, manifest=manifest, executor=executor)
        await engine.initialize()

        # b2 (non-neighbor of modal b0): YES bid=0.25, ask=0.27 -> NO bid=0.73, ask=0.75; fair_yes=0.10 -> fair_no=0.90
        ev_low = _make_event(Polarity.LOWEST, local_day, "ev-cyyz-low")
        executor.register_event(ev_low)
        books_low = {
            "b0": _book(ev_low.event_id, "b0", "tok-yes-0", 0.68, 0.70, t_pre),
            "b1": _book(ev_low.event_id, "b1", "tok-yes-1", 0.04, 0.06, t_pre),
            "b2": _book(ev_low.event_id, "b2", "tok-yes-2", 0.25, 0.27, t_pre),
        }
        res_low = await engine.tick_event(
            ev_low,
            _probs(ev_low, 0.82, 0.08, 0.10, t_pre),
            books_low,
            latest_metar=None,
        )
        assert len(res_low.placed) == 1
        assert res_low.placed[0].outcome_side == "NO"
        assert 0.70 < res_low.placed[0].limit_price <= 0.75

        # Same book on HIGHEST Premarket must still be rejected by max_buy_no_price=0.70
        ev_high = _make_event(Polarity.HIGHEST, local_day, "ev-cyyz-high-cap")
        executor.register_event(ev_high)
        books_high = {
            "b0": _book(ev_high.event_id, "b0", "tok-yes-0", 0.68, 0.70, t_pre),
            "b1": _book(ev_high.event_id, "b1", "tok-yes-1", 0.04, 0.06, t_pre),
            "b2": _book(ev_high.event_id, "b2", "tok-yes-2", 0.25, 0.27, t_pre),
        }
        res_high = await engine.tick_event(
            ev_high,
            _probs(ev_high, 0.82, 0.08, 0.10, t_pre),
            books_high,
            latest_metar=None,
        )
        assert res_high.placed == []
        assert R_NO_PRICE_BOUNDS in res_high.skipped.get("b2", [])
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_intraday_buy_no_extra_edge_blocks_marginal_intraday_entry() -> None:
    db = Database(":memory:")
    await db.initialize()
    try:
        local_day = date(2026, 12, 5)
        t_intra = datetime(2026, 12, 5, 15, 35, tzinfo=timezone.utc)
        clock = VirtualClock(t_intra)
        store = StrategyStore(db)
        base = v6_3_3_multi_kelly_strict_manifest(t_intra)
        manifest = base.model_copy(
            update={
                "strategy_version": "kelly-multi-strict-v6.3.4-test-extra",
                "config_json": {**base.config_json, "intraday_buy_no_extra_edge": 0.05},
            }
        )
        executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
        engine = StrategyEngine(db=db, store=store, clock=clock, manifest=manifest, executor=executor)
        await engine.initialize()

        event = _make_event(Polarity.HIGHEST, local_day, "ev-cyyz-extra")
        executor.register_event(event)

        # b2 NO bid=0.60, ask=0.62; fair_yes=0.31 -> fair_no=0.69 -> after 0.15 intl shrinkage edge ~ 0.075 (< 0.10)
        metar_intra = MetarObservation(
            station_icao="CYYZ",
            observed_at_utc=datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc),
            ingested_at_utc=datetime(2026, 12, 5, 15, 2, tzinfo=timezone.utc),
            raw_report="METAR CYYZ 051500Z 18008KT 15SM FEW030 06/03 A3006",
            temp_c=6.0,
            whole_temp_c=6,
            is_routine=True,
            has_remark_tenths=False,
        )
        books = {
            "b0": _book(event.event_id, "b0", "tok-yes-0", 0.54, 0.56, t_intra),
            "b1": _book(event.event_id, "b1", "tok-yes-1", 0.05, 0.07, t_intra),
            "b2": _book(event.event_id, "b2", "tok-yes-2", 0.38, 0.40, t_intra),
        }
        res = await engine.tick_event(
            event,
            _probs(event, 0.62, 0.07, 0.31, t_intra),
            books,
            latest_metar=metar_intra,
        )
        assert res.placed == []
        assert R_INTRADAY_NO_GUARD in res.skipped.get("b2", [])
    finally:
        await db.close()


def test_v6_3_6_manifest_combines_v6_3_5_and_forbid_intraday_buy_no() -> None:
    from weather_quant.strategy.engine import v6_3_6_multi_kelly_strict_manifest

    m = v6_3_6_multi_kelly_strict_manifest()
    assert m.strategy_version == "kelly-multi-strict-v6.3.6"
    assert m.config_json["forbid_intraday_buy_no"] is True
    assert m.config_json["use_log_opinion_market_shrinkage"] is True
    assert m.config_json["fix_passive_limit_and_modal_quote"] is True
    assert m.config_json["fix_multi_kelly_event_cap"] is True
    assert m.config_json["profit_take_min_profit"] == 0.02
    assert m.config_json["enable_selective_taker"] is False

