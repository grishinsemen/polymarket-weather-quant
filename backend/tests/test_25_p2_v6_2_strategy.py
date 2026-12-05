"""TDD tests for Phase P2 (kelly-multi-strict-v6.2): S1 anti-selection fix, S3 NO band, S4 Kelly fee pricing."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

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
from weather_quant.strategy.engine import StrategyEngine, StrategyStore
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_us_3bucket_event(
    t_now: datetime,
    *,
    probs: list[float],
    yes_mids: list[float],
    spread: float = 0.02,
) -> tuple[WeatherEvent, EventProbabilitySnapshot, dict[str, OrderBookSnapshot]]:
    station = get_station("KLGA")
    assert station is not None
    local_day = (t_now + timedelta(days=1)).date()
    buckets: list[Bucket] = []
    prob_rows: list[BucketFairProbability] = []
    books: dict[str, OrderBookSnapshot] = {}

    for i, (p_val, y_mid) in enumerate(zip(probs, yes_mids)):
        bid_id = f"b{i}"
        buckets.append(
            Bucket(
                bucket_id=bid_id,
                market_id=f"m{i}",
                token_id=f"tok-yes-{i}",
                no_token_id=f"tok-no-{i}",
                label=f"{40 + 2 * i}-{41 + 2 * i}°F",
                lower_bound=float(40 + 2 * i) if i > 0 else None,
                upper_bound=float(41 + 2 * i) if i < len(probs) - 1 else None,
                unit="F",
                outcome_index=i,
            )
        )
        prob_rows.append(
            BucketFairProbability(
                event_id="ev-klga-p2",
                bucket_id=bid_id,
                label=f"{40 + 2 * i}-{41 + 2 * i}°F",
                raw_probability=p_val,
                bias_corrected_probability=p_val,
                fair_probability=p_val,
                is_impossible=False,
                model_version="emos-phys-ai-v4.3",
            )
        )
        half = spread / 2.0
        y_bid = round(max(0.01, y_mid - half), 2)
        y_ask = round(min(0.99, y_mid + half), 2)
        books[bid_id] = OrderBookSnapshot(
            event_id="ev-klga-p2",
            bucket_id=bid_id,
            token_id=f"tok-yes-{i}",
            bids=[OrderLevel(price=y_bid, size=100.0)],
            asks=[OrderLevel(price=y_ask, size=100.0)],
            best_bid=y_bid,
            best_ask=y_ask,
            midpoint=round(0.5 * (y_bid + y_ask), 4),
            spread=round(y_ask - y_bid, 4),
            tick_size=0.01,
            ingested_at_utc=t_now,
            is_stale=False,
        )

    event = WeatherEvent(
        event_id="ev-klga-p2",
        slug="klga-p2-test",
        title="Highest temperature in NYC?",
        url="https://polymarket.com/event/klga-p2-test",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="F",
        buckets=buckets,
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=t_now - timedelta(hours=2),
    )
    snap = EventProbabilitySnapshot(
        event_id=event.event_id,
        station_icao=station.icao,
        local_date=local_day,
        model_version="emos-phys-ai-v4.3",
        computed_at_utc=t_now,
        p10_c=4.0,
        p50_c=5.5,
        p90_c=7.0,
        buckets=prob_rows,
    )
    return event, snap, books


def test_v6_2_manifest_fixes_s1_s3_s4_parameters() -> None:
    """v6.2 manifest must restore NO [0.58, 0.86], align US shrinkage/anomaly/taker thresholds, and enable S1/S4 guards."""
    from weather_quant.strategy.engine import v6_2_multi_kelly_strict_manifest

    t0 = datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)
    m = v6_2_multi_kelly_strict_manifest(t0)
    cfg = m.config_json
    assert m.strategy_version == "kelly-multi-strict-v6.2"
    assert cfg["min_buy_no_price"] == pytest.approx(0.58)
    assert cfg["max_buy_no_price"] == pytest.approx(0.86)
    assert cfg["require_valid_market_shrinkage_for_taker"] is True
    assert cfg["account_fees_in_kelly"] is True
    assert cfg["taker_max_spread"] == pytest.approx(0.05)
    assert cfg["taker_min_net_edge"] == pytest.approx(0.09)
    assert cfg["max_anomaly_divergence"] == pytest.approx(0.24)
    assert cfg["market_shrinkage_us"] == pytest.approx(0.25)
    # Must satisfy mathematical feasibility on clean liquid US books:
    # (1 - market_shrinkage_us) * max_anomaly_divergence - 0.025 (peak fee) - 0.01 (half-spread) > taker_min_net_edge
    max_feasible_edge = (1.0 - cfg["market_shrinkage_us"]) * cfg["max_anomaly_divergence"] - 0.035
    assert max_feasible_edge > cfg["taker_min_net_edge"] + 0.02


@pytest.mark.asyncio
async def test_s1_v6_2_blocks_taker_on_distorted_book_but_allows_clean_liquid_us_book() -> None:
    """S1 fix: v6.2 must NOT let Taker fire when market shrinkage aborts on a distorted book, but MUST allow clean liquid US books."""
    from weather_quant.strategy.engine import v6_2_multi_kelly_strict_manifest

    t0 = datetime(2026, 12, 4, 14, 0, tzinfo=timezone.utc)
    clock = VirtualClock(t0)
    db = Database(":memory:")
    await db.initialize()
    try:
        manifest = v6_2_multi_kelly_strict_manifest(t0)
        store = StrategyStore(db)
        executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
        engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest)
        await engine.initialize()

        # Case 1: Distorted book where sum(yes_mids) = 1.24 > 1.08 -> shrinkage aborts!
        # Bucket 0 has raw_fair_yes=0.14, yes_mid=0.34 (no_ask=0.67, raw edge=0.19)
        ev_bad, snap_bad, books_bad = _make_us_3bucket_event(
            t0, probs=[0.14, 0.72, 0.14], yes_mids=[0.34, 0.56, 0.34], spread=0.02
        )
        await db.upsert_weather_event(ev_bad)
        executor.register_event(ev_bad)
        res_bad = await engine.tick_event(ev_bad, snap_bad, books_bad, latest_metar=None)
        taker_orders_bad = [o for o in res_bad.placed if not o.post_only]
        assert taker_orders_bad == []

        # Case 2: Clean liquid US book (sum(yes_mids)=1.00, spread=0.02):
        # Bucket 0: raw_fair_yes=0.14, yes_mid=0.34 -> shrunk_yes = 0.75*0.14 + 0.25*0.34 = 0.19 -> fair_no = 0.81
        # no_ask = 1 - 0.33 = 0.67 -> net_edge_taker = 0.81 - 0.67 - fee(0.67) ~ 0.118 > 0.09 -> Taker FIRES!
        ev_ok, snap_ok, books_ok = _make_us_3bucket_event(
            t0, probs=[0.14, 0.76, 0.10], yes_mids=[0.34, 0.56, 0.10], spread=0.02
        )
        ev_ok = ev_ok.model_copy(update={"event_id": "ev-klga-p2-clean"})
        snap_ok = snap_ok.model_copy(update={"event_id": "ev-klga-p2-clean"})
        books_ok = {k: v.model_copy(update={"event_id": "ev-klga-p2-clean"}) for k, v in books_ok.items()}
        await db.upsert_weather_event(ev_ok)
        executor.register_event(ev_ok)
        res_ok = await engine.tick_event(ev_ok, snap_ok, books_ok, latest_metar=None)
        taker_orders_ok = [o for o in res_ok.placed if not o.post_only and o.outcome_side == "NO"]
        assert len(taker_orders_ok) >= 1
    finally:
        await db.close()


def test_s4_kelly_effective_price_reduces_taker_size_relative_to_maker() -> None:
    """S4 fix: Taker candidates must pass limit + fee_per_share into solve_multi_outcome_kelly so taker size < maker size."""
    from weather_quant.clob.fees import calculate_order_fee_usd
    from weather_quant.strategy.kelly import solve_multi_outcome_kelly

    t0 = datetime(2026, 12, 4, 14, 0, tzinfo=timezone.utc)
    ev, _, _ = _make_us_3bucket_event(t0, probs=[0.28, 0.52, 0.20], yes_mids=[0.40, 0.40, 0.20])
    post_probs = [0.28, 0.52, 0.20]  # fair_no[0] = 0.72
    raw_no_px = 0.62
    fee_per_share = calculate_order_fee_usd(raw_no_px, 1.0, is_maker=False, event=ev)
    assert fee_per_share > 0.02

    _, no_maker = solve_multi_outcome_kelly(
        post_probs, [None, None, None], [raw_no_px, None, None], kelly_fraction=0.20, max_total_fraction=0.25
    )
    _, no_taker = solve_multi_outcome_kelly(
        post_probs,
        [None, None, None],
        [raw_no_px + fee_per_share, None, None],
        kelly_fraction=0.20,
        max_total_fraction=0.25,
    )
    assert no_maker[0] > 0.0
    assert no_taker[0] < no_maker[0] * 0.85
