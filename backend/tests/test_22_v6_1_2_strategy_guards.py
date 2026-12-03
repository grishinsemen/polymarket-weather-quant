"""Unit tests for kelly-multi-strict-v6.1.2 strategy guards (Variants A, B, A+B, and Bug #3 fee fix)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EventProbabilitySnapshot,
    FillRecord,
    MakerOrder,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    WeatherEvent,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    R_MODAL_NO_GUARD,
    R_NO_PRICE_BOUNDS,
    R_PROFIT_TAKE,
    StrategyEngine,
    StrategyParams,
    StrategyStore,
    v6_1_1_multi_kelly_strict_manifest,
    v6_1_2_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_event_and_books(
    t_now: datetime,
    *,
    probs: list[float],
    yes_mids: list[float],
) -> tuple[WeatherEvent, EventProbabilitySnapshot, dict[str, OrderBookSnapshot]]:
    station = get_station("EGLC")
    assert station is not None
    event_id = "evt-v612-test"
    buckets: list[Bucket] = []
    prob_rows: list[BucketFairProbability] = []
    books: dict[str, OrderBookSnapshot] = {}
    for idx, (p_fair, y_mid) in enumerate(zip(probs, yes_mids)):
        temp = 13 + idx
        bid = f"b-{temp}"
        buckets.append(
            Bucket(
                bucket_id=bid,
                event_id=event_id,
                market_id=f"mkt-{temp}",
                label=f"{temp}C",
                lower_bound=float(temp),
                upper_bound=float(temp),
                unit="C",
                token_id=f"tok-y-{temp}",
                no_token_id=f"tok-n-{temp}",
                outcome_index=idx,
            )
        )
        prob_rows.append(
            BucketFairProbability(
                event_id=event_id,
                bucket_id=bid,
                label=f"{temp}C",
                fair_probability=p_fair,
                raw_ensemble_probability=p_fair,
                is_impossible=False,
                model_version="emos-phys-ai-v4.2",
            )
        )
        y_bid = round(max(0.01, y_mid - 0.01), 2)
        y_ask = round(min(0.99, y_mid + 0.01), 2)
        books[bid] = OrderBookSnapshot(
            event_id=event_id,
            bucket_id=bid,
            token_id=f"tok-y-{temp}",
            bids=[OrderLevel(price=y_bid, size=200.0)],
            asks=[OrderLevel(price=y_ask, size=200.0)],
            best_bid=y_bid,
            best_ask=y_ask,
            midpoint=round((y_bid + y_ask) / 2.0, 4),
            spread=round(y_ask - y_bid, 4),
            tick_size=0.01,
            ingested_at_utc=t_now - timedelta(seconds=5),
            is_stale=False,
        )
    event = WeatherEvent(
        event_id=event_id,
        slug=event_id,
        title="EGLC Test",
        url="https://polymarket.com",
        station=station,
        local_date=date(2026, 12, 4),
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        unit="C",
        buckets=buckets,
        fees_enabled=True,
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=t_now - timedelta(hours=6),
    )
    prob_snap = EventProbabilitySnapshot(
        event_id=event_id,
        station_icao="EGLC",
        model_version="emos-phys-ai-v4.2",
        computed_at_utc=t_now - timedelta(seconds=5),
        buckets=prob_rows,
        probability_sum=sum(probs),
    )
    return event, prob_snap, books


async def _setup_db_and_model(db: Database, strategy_rec) -> tuple[StrategyStore, PaperExecutor, StrategyEngine, VirtualClock]:
    await db.initialize()
    t_now = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t_now)
    await db.conn.execute(
        """
        INSERT OR IGNORE INTO model_versions (
            model_version, model_type, description, feature_schema_hash,
            train_start_utc, train_end_utc, config_json, is_active, created_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "emos-phys-ai-v4.2",
            "emos_student_t",
            "test",
            "test",
            t_now.isoformat(),
            t_now.isoformat(),
            "{}",
            0,
            t_now.isoformat(),
        ),
    )
    store = StrategyStore(db)
    executor = PaperExecutor(db=db, clock=clock, store=store, strict_maker_fills=True)
    engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=strategy_rec)
    await engine.initialize()
    return store, executor, engine, clock


@pytest.mark.asyncio
async def test_variant_a_modal_guard_blocks_small_edge_and_scales_kelly() -> None:
    """Variant A requires modal_no_min_edge on modal bucket and scales modal Kelly size by 0.5x."""
    t_now = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)
    # 14C is the mode (p_fair=0.35, market mid=0.43 => fair_no=0.65, bid_no+1t=0.57 => edge=0.08)
    # 0.08 clears base min_edge (0.05) on v6.1.1, but fails modal_no_min_edge (0.11) on Variant A.
    event, prob_snap, books = _make_event_and_books(
        t_now,
        probs=[0.20, 0.35, 0.25, 0.20],
        yes_mids=[0.19, 0.43, 0.23, 0.15],
    )

    base_manifest = v6_1_1_multi_kelly_strict_manifest(t_now).model_copy(
        update={
            "strategy_version": "test-v6.1.2-a",
            "config_json": {
                **v6_1_1_multi_kelly_strict_manifest(t_now).config_json,
                "enable_market_shrinkage": False,
                "enable_multi_kelly": False,
                "modal_no_min_edge": 0.11,
                "modal_no_kelly_multiplier": 0.5,
            },
        }
    )

    db = Database(":memory:")
    try:
        _, _, engine, _ = await _setup_db_and_model(db, base_manifest)
        await db.upsert_weather_event(event)
        res = await engine.tick_event(event, prob_snap, books, latest_metar=None)
        assert not any(o.bucket_id == "b-14" for o in res.placed)
        assert R_MODAL_NO_GUARD in res.skipped.get("b-14", ())
    finally:
        await db.close()

    # Give modal bucket b-14 edge +0.15 (yes_mid=0.51 -> limit_no=0.50, uncapped Kelly=$6.0)
    # Use max_bucket_usd=10.0 so both 1.0x ($6.0 = 12sh) and 0.5x ($3.0 = 6sh) clear min_entry_shares=6 without clamping.
    event2, prob_snap2, books2 = _make_event_and_books(
        t_now,
        probs=[0.15, 0.35, 0.25, 0.25],
        yes_mids=[0.15, 0.51, 0.24, 0.10],
    )
    m_full = base_manifest.model_copy(
        update={
            "strategy_version": "test-full-k",
            "max_bucket_usd": 10.0,
            "config_json": {**base_manifest.config_json, "modal_no_kelly_multiplier": 1.0},
        }
    )
    m_half = base_manifest.model_copy(
        update={
            "strategy_version": "test-half-k",
            "max_bucket_usd": 10.0,
            "config_json": {**base_manifest.config_json, "modal_no_kelly_multiplier": 0.5},
        }
    )
    db_full, db_half = Database(":memory:"), Database(":memory:")
    try:
        _, _, eng_full, _ = await _setup_db_and_model(db_full, m_full)
        _, _, eng_half, _ = await _setup_db_and_model(db_half, m_half)
        await db_full.upsert_weather_event(event2)
        await db_half.upsert_weather_event(event2)
        res_full = await eng_full.tick_event(event2, prob_snap2, books2, latest_metar=None)
        res_half = await eng_half.tick_event(event2, prob_snap2, books2, latest_metar=None)
        ord_full = next(o for o in res_full.placed if o.bucket_id == "b-14")
        ord_half = next(o for o in res_half.placed if o.bucket_id == "b-14")
        assert ord_half.size_usd == pytest.approx(ord_full.size_usd * 0.5, abs=0.05)
    finally:
        await db_full.close()
        await db_half.close()


@pytest.mark.asyncio
async def test_variant_b_min_buy_no_price_blocks_cheap_modal_no() -> None:
    """Variant B (min_buy_no_price=0.50) blocks cheap NO (<50c) against market favorites."""
    t_now = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)
    # b-14 has yes_mid=0.60 -> NO bid ~0.39, ask ~0.41 -> passive NO limit=0.40 (< 0.50)
    # b-15 has yes_mid=0.42 -> NO bid ~0.57, ask ~0.59 -> passive NO limit=0.58 (>= 0.50)
    event, prob_snap, books = _make_event_and_books(
        t_now,
        probs=[0.08, 0.45, 0.30, 0.17],
        yes_mids=[0.08, 0.60, 0.42, 0.05],
    )
    manifest_b = v6_1_1_multi_kelly_strict_manifest(t_now).model_copy(
        update={
            "strategy_version": "test-v6.1.2-b",
            "config_json": {
                **v6_1_1_multi_kelly_strict_manifest(t_now).config_json,
                "enable_market_shrinkage": False,
                "enable_multi_kelly": False,
                "min_buy_no_price": 0.50,
            },
        }
    )
    db = Database(":memory:")
    try:
        _, _, engine, _ = await _setup_db_and_model(db, manifest_b)
        await db.upsert_weather_event(event)
        res = await engine.tick_event(event, prob_snap, books, latest_metar=None)
        assert not any(o.bucket_id == "b-14" for o in res.placed)
        assert R_NO_PRICE_BOUNDS in res.skipped.get("b-14", ())
        assert any(o.bucket_id == "b-15" for o in res.placed)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_bug3_entry_fee_per_share_prevents_losing_profit_take() -> None:
    """Bug #3 fix: taker BUY fee per share + profit_take_min_profit gates R_PROFIT_TAKE."""
    t_now = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)
    # Open NO position at 0.43 with taker fee $0.285 over 11.62 shares (~0.0245/sh -> breakeven ~0.4545)
    # Current NO best_bid=0.45, best_ask=0.46 -> passive_sell=0.45 (> 0.43, < 0.4545)
    # Fair NO = 0.45 (residual = 0.0 <= convergence_edge=0.02).
    event, prob_snap, books = _make_event_and_books(
        t_now,
        probs=[0.10, 0.55, 0.25, 0.10],
        yes_mids=[0.10, 0.545, 0.25, 0.10],  # yes_bid=0.54 -> no_ask=0.46, yes_ask=0.55 -> no_bid=0.45
    )
    # Explicit NO book bounds via YES book: yes_bid=0.54, yes_ask=0.55 => NO best_bid=0.45, best_ask=0.46
    books["b-14"] = books["b-14"].model_copy(
        update={
            "bids": [OrderLevel(price=0.54, size=200.0)],
            "asks": [OrderLevel(price=0.55, size=200.0)],
            "best_bid": 0.54,
            "best_ask": 0.55,
            "midpoint": 0.545,
            "spread": 0.01,
        }
    )

    manifest_legacy = v6_1_1_multi_kelly_strict_manifest(t_now)
    manifest_fee_fix = v6_1_1_multi_kelly_strict_manifest(t_now).model_copy(
        update={
            "strategy_version": "test-fee-fix",
            "config_json": {
                **manifest_legacy.config_json,
                "enable_market_shrinkage": False,
                "profit_take_min_profit": 0.02,
                "account_entry_fee_in_profit_take": True,
            },
        }
    )

    async def _run_with_taker_pos(manifest) -> tuple[bool, float]:
        db = Database(":memory:")
        try:
            store, _, engine, _ = await _setup_db_and_model(db, manifest)
            await db.upsert_weather_event(event)
            # Simulate previous closed cycle whose fee shouldn't leak + current taker cycle
            for oid, side, post_only, px, sh, usd, ts in (
                ("o-old", "BUY", False, 0.50, 10.0, 5.0, t_now - timedelta(hours=3)),
                ("o-old-s", "SELL", True, 0.60, 10.0, 6.0, t_now - timedelta(hours=2)),
                ("o-new", "BUY", False, 0.43, 11.62, 4.9966, t_now - timedelta(hours=1)),
            ):
                await store.insert_order(
                    MakerOrder(
                        order_id=oid,
                        event_id=event.event_id,
                        station_icao="EGLC",
                        bucket_id="b-14",
                        token_id="tok-n-14",
                        side=side,
                        outcome_side="NO",
                        limit_price=px,
                        size_shares=sh,
                        size_usd=usd,
                        post_only=post_only,
                        phase="PREMARKET_ENTRY",
                        status="FILLED",
                        model_version="emos-phys-ai-v4.2",
                        strategy_version=manifest.strategy_version,
                        created_at_utc=ts,
                        updated_at_utc=ts,
                    )
                )
            await store.record_fill(
                FillRecord(
                    fill_id="f-old-buy",
                    order_id="o-old",
                    event_id=event.event_id,
                    station_icao="EGLC",
                    bucket_id="b-14",
                    side="BUY",
                    outcome_side="NO",
                    fill_price=0.50,
                    fill_shares=10.0,
                    fill_usd=5.0,
                    fee_usd=1.0,
                    is_maker=False,
                    model_version="emos-phys-ai-v4.2",
                    strategy_version=manifest.strategy_version,
                    filled_at_utc=t_now - timedelta(hours=3),
                ),
                "14C",
            )
            await store.record_fill(
                FillRecord(
                    fill_id="f-old-sell",
                    order_id="o-old-s",
                    event_id=event.event_id,
                    station_icao="EGLC",
                    bucket_id="b-14",
                    side="SELL",
                    outcome_side="NO",
                    fill_price=0.60,
                    fill_shares=10.0,
                    fill_usd=6.0,
                    fee_usd=0.0,
                    is_maker=True,
                    model_version="emos-phys-ai-v4.2",
                    strategy_version=manifest.strategy_version,
                    filled_at_utc=t_now - timedelta(hours=2),
                ),
                "14C",
            )
            await store.record_fill(
                FillRecord(
                    fill_id="f-new-buy",
                    order_id="o-new",
                    event_id=event.event_id,
                    station_icao="EGLC",
                    bucket_id="b-14",
                    side="BUY",
                    outcome_side="NO",
                    fill_price=0.43,
                    fill_shares=11.62,
                    fill_usd=4.9966,
                    fee_usd=0.285,
                    is_maker=False,
                    model_version="emos-phys-ai-v4.2",
                    strategy_version=manifest.strategy_version,
                    filled_at_utc=t_now - timedelta(hours=1),
                ),
                "14C",
            )
            fee_ps = await store.entry_fee_per_share(event.event_id, "b-14", outcome_side="NO")
            res = await engine.tick_event(event, prob_snap, books, latest_metar=None)
            sold = any(
                s.side == "SELL" and s.bucket_id == "b-14" and R_PROFIT_TAKE in s.reason_codes
                for s in res.signals
            )
            return sold, fee_ps
        finally:
            await db.close()

    legacy_sold, fee_ps = await _run_with_taker_pos(manifest_legacy)
    fixed_sold, _ = await _run_with_taker_pos(manifest_fee_fix)

    assert fee_ps == pytest.approx(0.285 / 11.62, abs=1e-5)
    assert legacy_sold is True
    assert fixed_sold is False


def test_v6_1_2_manifest_parameters() -> None:
    p = StrategyParams.from_manifest(v6_1_2_multi_kelly_strict_manifest())
    assert p.min_buy_no_price == pytest.approx(0.45)
    assert p.max_buy_no_price == pytest.approx(0.70)
    assert p.modal_no_min_edge == pytest.approx(0.11)
    assert p.modal_no_kelly_multiplier == pytest.approx(0.5)
    assert p.profit_take_min_profit == pytest.approx(0.04)
    assert p.account_entry_fee_in_profit_take is True
