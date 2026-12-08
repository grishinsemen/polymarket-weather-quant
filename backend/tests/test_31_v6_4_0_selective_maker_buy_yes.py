"""TDD tests for kelly-multi-strict-v6.4.0 selective passive Maker BUY YES (LOWEST + Post-Peak Lock)."""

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
    Station,
    WeatherEvent,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyEngine,
    StrategyStore,
    v6_3_3_multi_kelly_strict_manifest,
    v6_4_0_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_event(station: Station, local_day: date, polarity: Polarity) -> WeatherEvent:
    return WeatherEvent(
        event_id=f"ev-v640-{polarity.value.lower()}",
        slug=f"ev-v640-{polarity.value.lower()}",
        title=f"{polarity.value} temp in Toronto?",
        url="https://polymarket.com/event/ev-v640",
        station=station,
        local_date=local_day,
        polarity=polarity,
        remark_tenths_enabled=False,
        unit="C",
        buckets=[
            Bucket(
                bucket_id="b0",
                market_id="m0",
                token_id="tok-yes-0",
                no_token_id="tok-no-0",
                label="4°C or below",
                lower_bound=None,
                upper_bound=4.0,
                unit="C",
                outcome_index=0,
            ),
            Bucket(
                bucket_id="b1",
                market_id="m1",
                token_id="tok-yes-1",
                no_token_id="tok-no-1",
                label="5°C",
                lower_bound=5.0,
                upper_bound=5.0,
                unit="C",
                outcome_index=1,
            ),
            Bucket(
                bucket_id="b2",
                market_id="m2",
                token_id="tok-yes-2",
                no_token_id="tok-no-2",
                label="6°C or higher",
                lower_bound=6.0,
                upper_bound=None,
                unit="C",
                outcome_index=2,
            ),
        ],
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 4, 18, 0, tzinfo=timezone.utc),
    )


def _book(ev_id: str, b_id: str, tok: str, bid: float, ask: float, ts: datetime) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        event_id=ev_id,
        bucket_id=b_id,
        token_id=tok,
        bids=[OrderLevel(price=bid, size=100.0)],
        asks=[OrderLevel(price=ask, size=100.0)],
        best_bid=bid,
        best_ask=ask,
        midpoint=round((bid + ask) / 2.0, 4),
        spread=round(ask - bid, 4),
        tick_size=0.01,
        ingested_at_utc=ts,
    )


@pytest.mark.asyncio
async def test_v6_4_0_enables_passive_buy_yes_on_lowest_sweet_spot_only() -> None:
    """v6.4.0 places passive Post-Only BUY YES on LOWEST inside [0.20, 0.55], rejecting <0.20 and >0.55."""
    st = get_station("CYYZ")
    assert st is not None
    ev = _make_event(st, date(2026, 12, 5), Polarity.LOWEST)
    now = datetime(2026, 12, 5, 8, 15, tzinfo=timezone.utc)  # 03:15 local (outside :00Z METAR blackout)

    probs = EventProbabilitySnapshot(
        event_id=ev.event_id,
        station_icao="CYYZ",
        local_date=date(2026, 12, 5),
        polarity=Polarity.LOWEST,
        model_version="emos-phys-ai-v4.6",
        computed_at_utc=now - timedelta(seconds=2),
        p10_c=4.0,
        p50_c=5.0,
        p90_c=6.0,
        buckets=[
            # b0: cheap tail (0.14 mid < 0.20 min_price) -> must be skipped
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b0", label="4°C or below",
                raw_probability=0.25, bias_corrected_probability=0.25, fair_probability=0.25,
                is_impossible=False, model_version="emos-phys-ai-v4.6",
            ),
            # b1: sweet spot (0.35 mid in [0.20, 0.55], model=0.50 -> shrunk=0.4775, limit=0.35, edge=+12.75c)
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b1", label="5°C",
                raw_probability=0.50, bias_corrected_probability=0.50, fair_probability=0.50,
                is_impossible=False, model_version="emos-phys-ai-v4.6",
            ),
            # b2: overvalued by crowd (mid 0.51 vs model 0.25) -> NOT a YES buy
            BucketFairProbability(
                event_id=ev.event_id, bucket_id="b2", label="6°C or higher",
                raw_probability=0.25, bias_corrected_probability=0.25, fair_probability=0.25,
                is_impossible=False, model_version="emos-phys-ai-v4.6",
            ),
        ],
    )
    books = {
        "b0": _book(ev.event_id, "b0", "tok-yes-0", 0.13, 0.15, now - timedelta(seconds=1)),
        "b1": _book(ev.event_id, "b1", "tok-yes-1", 0.34, 0.36, now - timedelta(seconds=1)),
        "b2": _book(ev.event_id, "b2", "tok-yes-2", 0.50, 0.52, now - timedelta(seconds=1)),
    }

    async def _run(manifest):
        db = Database(":memory:")
        await db.initialize()
        try:
            clock = VirtualClock(now)
            store = StrategyStore(db)
            ex = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
            eng = StrategyEngine(db=db, executor=ex, clock=clock, manifest=manifest, store=store)
            await eng.initialize()
            ex.register_event(ev)
            res = await eng.tick_event(ev, probs, books, latest_metar=None)
            return res.placed
        finally:
            await db.close()

    placed_633 = await _run(v6_3_3_multi_kelly_strict_manifest())
    assert not any(o.outcome_side == "YES" for o in placed_633)

    placed_640 = await _run(v6_4_0_multi_kelly_strict_manifest())
    yes_orders = [o for o in placed_640 if o.outcome_side == "YES"]
    assert len(yes_orders) == 1
    assert yes_orders[0].bucket_id == "b1"
    assert yes_orders[0].post_only is True
    assert 0.20 <= yes_orders[0].limit_price <= 0.55


@pytest.mark.asyncio
async def test_v6_4_0_blocks_pre_peak_highest_yes_and_unlocks_post_peak_lock_yes() -> None:
    """v6.4.0 forbids BUY YES on midday HIGHEST, but unlocks passive Maker BUY YES on Post-Peak Lock (>=16:30 local)."""
    st = get_station("CYYZ")
    assert st is not None
    ev = _make_event(st, date(2026, 12, 5), Polarity.HIGHEST)

    async def _eval_at(now_utc: datetime, b0_impossible: bool, raw_b1: float, bid_b1: float, ask_b1: float):
        metar = MetarObservation(
            station_icao="CYYZ",
            observed_at_utc=now_utc - timedelta(minutes=15),
            ingested_at_utc=now_utc - timedelta(minutes=13),
            raw_report="METAR CYYZ 052200Z 27006KT 15SM FEW040 05/01 A3010",
            temp_c=5.0,
            whole_temp_c=5,
            is_routine=True,
            has_remark_tenths=False,
        )
        probs = EventProbabilitySnapshot(
            event_id=ev.event_id,
            station_icao="CYYZ",
            local_date=date(2026, 12, 5),
            polarity=Polarity.HIGHEST,
            model_version="emos-phys-ai-v4.6",
            computed_at_utc=now_utc - timedelta(seconds=2),
            p10_c=4.8,
            p50_c=5.1,
            p90_c=5.4,
            buckets=[
                BucketFairProbability(
                    event_id=ev.event_id, bucket_id="b0", label="4°C or below",
                    raw_probability=0.0 if b0_impossible else 0.10,
                    bias_corrected_probability=0.0 if b0_impossible else 0.10,
                    fair_probability=0.0 if b0_impossible else 0.10,
                    is_impossible=b0_impossible, model_version="emos-phys-ai-v4.6",
                ),
                BucketFairProbability(
                    event_id=ev.event_id, bucket_id="b1", label="5°C",
                    raw_probability=raw_b1, bias_corrected_probability=raw_b1, fair_probability=raw_b1,
                    is_impossible=False, model_version="emos-phys-ai-v4.6",
                ),
                BucketFairProbability(
                    event_id=ev.event_id, bucket_id="b2", label="6°C or higher",
                    raw_probability=round(1.0 - raw_b1 - (0.0 if b0_impossible else 0.10), 4),
                    bias_corrected_probability=round(1.0 - raw_b1 - (0.0 if b0_impossible else 0.10), 4),
                    fair_probability=round(1.0 - raw_b1 - (0.0 if b0_impossible else 0.10), 4),
                    is_impossible=False, model_version="emos-phys-ai-v4.6",
                ),
            ],
        )
        mid_b1 = round((bid_b1 + ask_b1) / 2.0, 2)
        rem = round(max(0.02, 1.0 - mid_b1 - (0.01 if b0_impossible else 0.10)), 2)
        books = {
            "b0": _book(ev.event_id, "b0", "tok-yes-0", 0.01 if b0_impossible else 0.09, 0.02 if b0_impossible else 0.11, now_utc - timedelta(seconds=1)),
            "b1": _book(ev.event_id, "b1", "tok-yes-1", bid_b1, ask_b1, now_utc - timedelta(seconds=1)),
            "b2": _book(ev.event_id, "b2", "tok-yes-2", max(0.01, round(rem - 0.01, 2)), min(0.99, round(rem + 0.01, 2)), now_utc - timedelta(seconds=1)),
        }
        db = Database(":memory:")
        await db.initialize()
        try:
            clock = VirtualClock(now_utc)
            store = StrategyStore(db)
            ex = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
            eng = StrategyEngine(db=db, executor=ex, clock=clock, manifest=v6_4_0_multi_kelly_strict_manifest(), store=store)
            await eng.initialize()
            ex.register_event(ev)
            res = await eng.tick_event(ev, probs, books, latest_metar=metar)
            return [o for o in res.placed if o.outcome_side == "YES"]
        finally:
            await db.close()

    # 1) Midday HIGHEST (12:15 EST = 17:15 UTC): must NOT buy YES even with high edge
    midday_yes = await _eval_at(datetime(2026, 12, 5, 17, 15, tzinfo=timezone.utc), True, 0.80, 0.65, 0.67)
    assert midday_yes == []

    # 2) Post-Peak Lock HIGHEST (17:15 EST = 22:15 UTC, b0 is_impossible=True, raw=0.80, mkt=0.66): MUST place passive Post-Only BUY YES!
    post_peak_yes = await _eval_at(datetime(2026, 12, 5, 22, 15, tzinfo=timezone.utc), True, 0.80, 0.65, 0.67)
    assert len(post_peak_yes) == 1
    assert post_peak_yes[0].bucket_id == "b1"
    assert post_peak_yes[0].post_only is True
    assert post_peak_yes[0].limit_price == 0.66
