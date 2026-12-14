"""Tests for Patch B strategy upgrades: market-mode distance guard, center disagreement gate & μ-anchoring."""

from __future__ import annotations

from datetime import date, datetime, timezone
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
    StrategyVersionRecord,
    WeatherEvent,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    R_BUY_NO_CENTER_DISAGREEMENT,
    R_BUY_NO_TOO_CLOSE_TO_MODE,
    StrategyEngine,
    TickResult,
    v6_3_4a_multi_kelly_strict_manifest,
    v6_3_4b_f1_multi_kelly_strict_manifest,
    v6_3_4b_f4_multi_kelly_strict_manifest,
    v6_3_4b_m4_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_five_bucket_event(
    icao: str = "KDEN",
    local_date: date = date(2026, 12, 14),
    polarity: Polarity = Polarity.HIGHEST,
) -> WeatherEvent:
    st = get_station(icao)
    assert st is not None
    buckets = [
        Bucket(
            bucket_id=f"b{i}",
            market_id=f"m{i}",
            token_id=f"t{i}",
            no_token_id=f"tn{i}",
            label=f"{10 + i}°C",
            lower_bound=float(10 + i),
            upper_bound=float(10 + i),
            unit="C",
            outcome_index=i,
        )
        for i in range(5)
    ]
    return WeatherEvent(
        event_id=f"evt-{icao}-{polarity.value}-{local_date.isoformat()}",
        slug=f"{polarity.value.lower()}-temperature-in-{icao.lower()}",
        title=f"{polarity.value.title()} temperature in {st.city}?",
        url="https://polymarket.com/event/test",
        station=st,
        local_date=local_date,
        polarity=polarity,
        remark_tenths_enabled=False,
        unit="C",
        buckets=buckets,
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc),
    )


def _make_book(
    event_id: str,
    bucket_id: str,
    token_id: str,
    now: datetime,
    bid: float,
    ask: float,
) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        event_id=event_id,
        bucket_id=bucket_id,
        token_id=token_id,
        bids=[OrderLevel(price=bid, size=100.0)],
        asks=[OrderLevel(price=ask, size=100.0)],
        best_bid=bid,
        best_ask=ask,
        midpoint=round((bid + ask) / 2.0, 4),
        spread=round(ask - bid, 4),
        tick_size=0.01,
        ingested_at_utc=now,
        is_stale=False,
    )


def _make_probs(event: WeatherEvent, probs: list[float], now: datetime) -> EventProbabilitySnapshot:
    return EventProbabilitySnapshot(
        event_id=event.event_id,
        station_icao=event.station.icao,
        model_version="emos-phys-ai-v4.6.2a",
        computed_at_utc=now,
        buckets=[
            BucketFairProbability(
                event_id=event.event_id,
                bucket_id=b.bucket_id,
                label=b.label,
                fair_probability=p,
                raw_ensemble_probability=p,
                bias_adjusted_probability=p,
                intraday_adjusted_probability=p,
                is_impossible=False,
                model_version="emos-phys-ai-v4.6.2a",
            )
            for b, p in zip(event.buckets, probs)
        ],
    )


def _make_books_from_mids(
    event: WeatherEvent, mids: list[float], now: datetime, half_spread: float = 0.02
) -> dict[str, OrderBookSnapshot]:
    out: dict[str, OrderBookSnapshot] = {}
    for b, mid in zip(event.buckets, mids):
        bid = max(0.01, round(mid - half_spread, 2))
        ask = min(0.99, round(mid + half_spread, 2))
        out[b.bucket_id] = _make_book(event.event_id, b.bucket_id, b.token_id, now, bid, ask)
    return out


async def _run_tick(
    db_path: Path,
    ev: WeatherEvent,
    snap: EventProbabilitySnapshot,
    books: dict[str, OrderBookSnapshot],
    manifest: StrategyVersionRecord,
    now: datetime,
) -> TickResult:
    clock = VirtualClock(now)
    db = Database(str(db_path))
    await db.initialize()
    try:
        await db.upsert_weather_event(ev)
        executor = PaperExecutor(db=db, clock=clock)
        eng = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest)
        await eng.initialize()
        return await eng.tick_event(ev, snap, books)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_f1_blocks_market_mode_buy_no_and_allows_flanks(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 19, 30, tzinfo=timezone.utc)
    ev = _make_five_bucket_event(icao="EDDM", polarity=Polarity.HIGHEST)

    # Market mode is b2 (mid=0.45 -> NO mid=0.55); b3 is adjacent flank (mid=0.32 -> NO mid=0.68).
    # In v6.3.4a, b2 has edge >= 12c (0.72 - 0.54) and gets placed; in F1, b2 is blocked and b3 is placed.
    books = _make_books_from_mids(ev, [0.05, 0.14, 0.45, 0.32, 0.04], now)
    snap = _make_probs(ev, [0.16, 0.31, 0.28, 0.21, 0.04], now)
    base_m = v6_3_4a_multi_kelly_strict_manifest(now)
    m_a = base_m.model_copy(update={"config_json": {**base_m.config_json, "max_event_exposure_usd": 12.0, "modal_no_kelly_multiplier": 1.0}})
    f1_m = v6_3_4b_f1_multi_kelly_strict_manifest(now)
    m_f1 = f1_m.model_copy(update={"config_json": {**f1_m.config_json, "max_event_exposure_usd": 12.0, "modal_no_kelly_multiplier": 1.0}})

    res_a = await _run_tick(tmp_path / "a.db", ev, snap, books, m_a, now)
    placed_a = {o.bucket_id for o in res_a.placed if o.outcome_side == "NO"}
    assert "b2" in placed_a

    res_f1 = await _run_tick(tmp_path / "f1.db", ev, snap, books, m_f1, now)
    placed_f1 = {o.bucket_id for o in res_f1.placed if o.outcome_side == "NO"}
    assert "b2" not in placed_f1
    assert R_BUY_NO_TOO_CLOSE_TO_MODE in res_f1.skipped.get("b2", [])
    assert "b3" in placed_f1


@pytest.mark.asyncio
async def test_f4_enforces_us_eu_dist2_and_center_disagreement_while_allowing_lowest_dist1(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 19, 30, tzinfo=timezone.utc)

    # 1. US_HIGHEST: centers agree (|Δμ| <= 0.8°C), market mode is b1 (11°C).
    # b2 (dist=1) must be blocked; b3 (dist=2, YES mid=0.18 -> NO=0.82 <= 0.88) allowed!
    ev_us = _make_five_bucket_event(icao="KDEN", polarity=Polarity.HIGHEST)
    books_us = _make_books_from_mids(ev_us, [0.10, 0.42, 0.25, 0.18, 0.05], now)
    snap_us = _make_probs(ev_us, [0.15, 0.55, 0.24, 0.04, 0.02], now)

    res_us = await _run_tick(tmp_path / "f4_us.db", ev_us, snap_us, books_us, v6_3_4b_f4_multi_kelly_strict_manifest(now), now)
    placed_us = {o.bucket_id for o in res_us.placed if o.outcome_side == "NO"}
    assert "b1" not in placed_us
    assert "b2" not in placed_us
    assert R_BUY_NO_TOO_CLOSE_TO_MODE in res_us.skipped.get("b2", [])
    assert "b3" in placed_us

    # 2. US_HIGHEST with large center disagreement (|μ_mod - μ_mkt| > 0.8°C): even dist=2 is blocked!
    snap_far = _make_probs(ev_us, [0.85, 0.10, 0.03, 0.01, 0.01], now)
    res_far = await _run_tick(tmp_path / "f4_far.db", ev_us, snap_far, books_us, v6_3_4b_f4_multi_kelly_strict_manifest(now), now)
    assert not any(o.outcome_side == "NO" for o in res_far.placed)
    assert R_BUY_NO_CENTER_DISAGREEMENT in res_far.skipped.get("b3", [])

    # 3. LOWEST: dist=1 is allowed even when centers disagree > 0.8°C!
    ev_low = _make_five_bucket_event(icao="KLGA", polarity=Polarity.LOWEST)
    books_low = _make_books_from_mids(ev_low, [0.05, 0.12, 0.45, 0.34, 0.04], now)
    snap_low = _make_probs(ev_low, [0.18, 0.28, 0.30, 0.20, 0.04], now)
    res_low = await _run_tick(tmp_path / "f4_low.db", ev_low, snap_low, books_low, v6_3_4b_f4_multi_kelly_strict_manifest(now), now)
    placed_low = {o.bucket_id for o in res_low.placed if o.outcome_side == "NO"}
    assert "b2" not in placed_low
    assert "b3" in placed_low


@pytest.mark.asyncio
async def test_m4_anchors_us_center_to_market_and_prevents_directional_suicide(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 19, 30, tzinfo=timezone.utc)
    ev_us = _make_five_bucket_event(icao="KAUS", polarity=Polarity.HIGHEST)

    # Market centered at b3 (13°C, mid=0.45), b2=0.35 (NO=0.65).
    # Model shifted cold (~11.5°C) sees large BUY NO edge on b2 without anchoring,
    # while M4 anchors μ_eff -> μ_mkt so b2 NO edge vanishes.
    books_us = _make_books_from_mids(ev_us, [0.05, 0.10, 0.35, 0.42, 0.08], now)
    snap_cold = _make_probs(ev_us, [0.18, 0.26, 0.22, 0.28, 0.06], now)

    res_a = await _run_tick(tmp_path / "a_us.db", ev_us, snap_cold, books_us, v6_3_4a_multi_kelly_strict_manifest(now), now)
    placed_a = {o.bucket_id for o in res_a.placed if o.outcome_side == "NO"}
    assert "b2" in placed_a

    res_m4 = await _run_tick(tmp_path / "m4_us.db", ev_us, snap_cold, books_us, v6_3_4b_m4_multi_kelly_strict_manifest(now), now)
    placed_m4 = {o.bucket_id for o in res_m4.placed if o.outcome_side == "NO"}
    assert "b3" not in placed_m4
    assert "b2" not in placed_m4
