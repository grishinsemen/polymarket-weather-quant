"""Unit and regression tests for kelly-multi-strict-v6.5.5 structural entry safeguards."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from weather_quant.api.runtime import AutonomousRuntime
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
    PositionRecord,
    WeatherEvent,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    PHASE_PREMARKET,
    R_ANOMALY_DIVERGENCE,
    R_BUY_NO_CENTER_DISAGREEMENT,
    R_EARLY_EXIT,
    R_WAIT_WN3_COVERAGE,
    StrategyEngine,
    StrategyParams,
    v6_5_4_multi_kelly_strict_manifest,
    v6_5_5_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_11_bucket_event(
    icao: str,
    local_date: date,
    low_c: int,
    *,
    polarity: Polarity = Polarity.HIGHEST,
) -> WeatherEvent:
    st = get_station(icao)
    assert st is not None
    buckets: list[Bucket] = []
    for i in range(11):
        val = low_c + i
        if i == 0:
            label = f"{val}°C or below"
            lo, hi = None, float(val)
        elif i == 10:
            label = f"{val}°C or higher"
            lo, hi = float(val), None
        else:
            label = f"{val}°C"
            lo, hi = float(val), float(val)
        buckets.append(
            Bucket(
                bucket_id=f"b_{val}",
                market_id=f"m_{val}",
                token_id=f"t_{val}",
                no_token_id=f"tn_{val}",
                label=label,
                lower_bound=lo,
                upper_bound=hi,
                unit="C",
                outcome_index=i,
            )
        )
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
        discovered_at_utc=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc),
    )


def _book(
    event_id: str,
    bucket: Bucket,
    now: datetime,
    *,
    bid: float | None,
    ask: float | None,
    size: float = 200.0,
) -> OrderBookSnapshot:
    bids = [OrderLevel(price=bid, size=size)] if bid is not None else []
    asks = [OrderLevel(price=ask, size=size)] if ask is not None else []
    mid = round((bid + ask) / 2.0, 4) if bid is not None and ask is not None else None
    spread = round(ask - bid, 4) if bid is not None and ask is not None else None
    return OrderBookSnapshot(
        event_id=event_id,
        bucket_id=bucket.bucket_id,
        token_id=bucket.token_id,
        bids=bids,
        asks=asks,
        best_bid=bid,
        best_ask=ask,
        midpoint=mid,
        spread=spread,
        tick_size=0.01,
        ingested_at_utc=now - timedelta(seconds=2),
        is_stale=False,
    )


def _prob_snap(
    event: WeatherEvent,
    now: datetime,
    fair_by_id: dict[str, float],
    *,
    model_version: str = "emos-phys-ai-v4.6.2b+wn3",
) -> EventProbabilitySnapshot:
    buckets = [
        BucketFairProbability(
            event_id=event.event_id,
            bucket_id=b.bucket_id,
            label=b.label,
            fair_probability=fair_by_id.get(b.bucket_id, 0.0),
            is_impossible=False,
            model_version=model_version,
            computed_at_utc=now - timedelta(seconds=5),
        )
        for b in event.buckets
    ]
    return EventProbabilitySnapshot(
        event_id=event.event_id,
        station_icao=event.station.icao,
        model_version=model_version,
        computed_at_utc=now - timedelta(seconds=5),
        buckets=buckets,
        probability_sum=sum(b.fair_probability for b in buckets),
    )


def _fact_dec25_fixture() -> tuple[
    WeatherEvent, datetime, EventProbabilitySnapshot, dict[str, OrderBookSnapshot]
]:
    """Reproduce the live FACT Dec 25 HIGHEST 22:04:15Z D-2 book and probabilities."""
    event = _make_11_bucket_event("FACT", date(2026, 12, 25), low_c=26)
    now = datetime(2026, 12, 23, 22, 4, 15, tzinfo=timezone.utc)
    # 5 two-sided buckets (32..36+) covering 93% mass, mu_mkt ~ 34.46°C; 26..31 one-sided (bid=None)
    two_sided_mids = {
        "b_32": (0.09, 0.10),
        "b_33": (0.09, 0.11),
        "b_34": (0.22, 0.23),  # NO ask = 0.78, NO bid = 0.77
        "b_35": (0.29, 0.30),  # mid = 0.295 vs raw_fair 0.062 -> |diff| = 0.233 > 0.18
        "b_36": (0.13, 0.30),  # mid = 0.215 (two-sided <= 0.25), NO spread 0.17 > 0.15 so b_34 is picked under v6.5.4
    }
    books: dict[str, OrderBookSnapshot] = {}
    for b in event.buckets:
        if b.bucket_id in two_sided_mids:
            bid, ask = two_sided_mids[b.bucket_id]
            books[b.bucket_id] = _book(event.event_id, b, now, bid=bid, ask=ask)
        else:
            books[b.bucket_id] = _book(event.event_id, b, now, bid=None, ask=0.04)

    # Model centered around 31.94°C (gap ~ 2.52°C > 0.8°C)
    fair = {
        "b_26": 0.010,
        "b_27": 0.015,
        "b_28": 0.030,
        "b_29": 0.065,
        "b_30": 0.120,
        "b_31": 0.175,
        "b_32": 0.195,
        "b_33": 0.175,
        "b_34": 0.109,
        "b_35": 0.062,
        "b_36": 0.044,
    }
    snap = _prob_snap(event, now, fair)
    return event, now, snap, books


def _llbg_dec25_fixture() -> tuple[
    WeatherEvent, datetime, EventProbabilitySnapshot, dict[str, OrderBookSnapshot]
]:
    """Reproduce the live LLBG Dec 25 HIGHEST 02:41Z case where WN3 is active and center-gap < 0.8°C."""
    event = _make_11_bucket_event("LLBG", date(2026, 12, 25), low_c=21)
    now = datetime(2026, 12, 24, 2, 41, 0, tzinfo=timezone.utc)
    # 7 two-sided buckets centered around ~26.88°C, 28°C NO ask = 0.79 (YES bid = 0.21)
    quotes = {
        "b_24": (0.02, 0.03),
        "b_25": (0.07, 0.08),
        "b_26": (0.22, 0.23),
        "b_27": (0.39, 0.40),
        "b_28": (0.21, 0.22),  # NO ask = 0.79
        "b_29": (0.05, 0.06),
        "b_30": (0.01, 0.02),
    }
    books: dict[str, OrderBookSnapshot] = {}
    for b in event.buckets:
        if b.bucket_id in quotes:
            bid, ask = quotes[b.bucket_id]
            books[b.bucket_id] = _book(event.event_id, b, now, bid=bid, ask=ask)
        else:
            books[b.bucket_id] = _book(event.event_id, b, now, bid=None, ask=0.02)

    # Model centered around ~26.40°C (|gap| ~ 0.48°C < 0.8°C, max |raw_fair - mid| <= 0.11 < 0.18)
    fair = {
        "b_21": 0.002,
        "b_22": 0.005,
        "b_23": 0.018,
        "b_24": 0.055,
        "b_25": 0.140,
        "b_26": 0.270,
        "b_27": 0.320,
        "b_28": 0.110,  # fair NO = 0.89 vs NO ask 0.79 -> clean positive edge
        "b_29": 0.055,
        "b_30": 0.020,
        "b_31": 0.005,
    }
    snap = _prob_snap(event, now, fair)
    return event, now, snap, books


async def _make_engine(
    tmp_path: Path,
    manifest,
    now: datetime,
    *,
    name: str = "test.db",
) -> tuple[Database, StrategyEngine]:
    db = Database(tmp_path / name)
    await db.initialize()
    clock = VirtualClock(now)
    engine = StrategyEngine(
        db=db,
        executor=PaperExecutor(db=db, clock=clock, strict_maker_fills=True),
        clock=clock,
        manifest=manifest,
    )
    await engine.initialize()
    return db, engine


def test_v6_5_4_defaults_unchanged_and_v6_5_5_manifest_flags() -> None:
    m54 = v6_5_4_multi_kelly_strict_manifest()
    m55 = v6_5_5_multi_kelly_strict_manifest()
    p54 = StrategyParams.from_manifest(m54)
    p55 = StrategyParams.from_manifest(m55)

    # v6.5.4 keeps all 3 new safeguards disabled by default (strict 0-diff)
    assert p54.use_mass_valid_book_dist is False
    assert p54.event_level_anomaly_kill_switch is False
    assert p54.require_wn3_ready_early_premarket_hours is None

    # v6.5.5 enables Fix 1 (mass valid_book_dist) + Fix 3 (early D-2 WN3 wait), keeping Fix 2 disabled
    assert m55.strategy_version == "kelly-multi-strict-v6.5.5"
    assert p55.use_mass_valid_book_dist is True
    assert p55.event_level_anomaly_kill_switch is False
    assert p55.require_wn3_ready_early_premarket_hours == pytest.approx(18.0)

    # All other config keys are bitwise identical to v6.5.4
    extra_keys = {
        "use_mass_valid_book_dist",
        "require_wn3_ready_early_premarket_hours",
    }
    stripped_55 = {k: v for k, v in m55.config_json.items() if k not in extra_keys}
    assert stripped_55 == m54.config_json


@pytest.mark.asyncio
async def test_fact_dec25_2204z_blocked_by_v6_5_5_and_each_fix_individually(tmp_path: Path) -> None:
    event, now, snap, books = _fact_dec25_fixture()

    # 1) Control v6.5.4: enters BUY NO on 34°C despite 2.5°C gap, 35°C anomaly, and missing WN3
    db54, eng54 = await _make_engine(tmp_path, v6_5_4_multi_kelly_strict_manifest(), now, name="v654.db")
    try:
        res54 = await eng54.tick_event(
            event, snap, books, wn3_overlay_enabled=True, wn3_coverage_ready=False
        )
        assert any(o.bucket_id == "b_34" and o.outcome_side == "NO" for o in res54.placed)
    finally:
        await db54.close()

    # 2) Full v6.5.5: completely blocks FACT entry
    db55, eng55 = await _make_engine(tmp_path, v6_5_5_multi_kelly_strict_manifest(), now, name="v655.db")
    try:
        res55 = await eng55.tick_event(
            event, snap, books, wn3_overlay_enabled=True, wn3_coverage_ready=False
        )
        assert res55.placed == []
        assert R_WAIT_WN3_COVERAGE in res55.skipped.get("*", [])
    finally:
        await db55.close()

    # 3) Fix 1 alone (use_mass_valid_book_dist=True): computes mu_mkt ~ 34.46°C and blocks with 0.8°C gap
    m_fix1 = v6_5_4_multi_kelly_strict_manifest().model_copy(
        update={
            "strategy_version": "kelly-fix1-only",
            "config_json": {**v6_5_4_multi_kelly_strict_manifest().config_json, "use_mass_valid_book_dist": True},
        }
    )
    db1, eng1 = await _make_engine(tmp_path, m_fix1, now, name="fix1.db")
    try:
        ctx = eng1._compute_buy_no_market_context(
            event,
            sorted(event.buckets, key=lambda b: b.outcome_index),
            {b.bucket_id: b.fair_probability for b in snap.buckets},
            {b.bucket_id: b for b in snap.buckets},
            books,
            now,
            intraday=False,
        )
        assert ctx["mu_mkt"] is not None
        assert ctx["mu_mod"] is not None
        assert abs(ctx["mu_mkt"] - 34.46) < 0.05
        assert abs(ctx["mu_mod"] - ctx["mu_mkt"]) > 2.0

        res1 = await eng1.tick_event(
            event, snap, books, wn3_overlay_enabled=True, wn3_coverage_ready=True
        )
        assert res1.placed == []
        assert R_BUY_NO_CENTER_DISAGREEMENT in res1.skipped.get("b_34", [])
    finally:
        await db1.close()

    # 4) Fix 2 alone (event_level_anomaly_kill_switch=True): 35°C anomaly blocks entire FACT event
    m_fix2 = v6_5_4_multi_kelly_strict_manifest().model_copy(
        update={
            "strategy_version": "kelly-fix2-only",
            "config_json": {
                **v6_5_4_multi_kelly_strict_manifest().config_json,
                "event_level_anomaly_kill_switch": True,
            },
        }
    )
    db2, eng2 = await _make_engine(tmp_path, m_fix2, now, name="fix2.db")
    try:
        res2 = await eng2.tick_event(
            event, snap, books, wn3_overlay_enabled=True, wn3_coverage_ready=True
        )
        assert res2.placed == []
        assert R_ANOMALY_DIVERGENCE in res2.skipped.get("*", [])
    finally:
        await db2.close()

    # 5) Fix 3 alone (require_wn3_ready_early_premarket_hours=18.0): 23.9h before midnight blocks FACT
    m_fix3 = v6_5_4_multi_kelly_strict_manifest().model_copy(
        update={
            "strategy_version": "kelly-fix3-only",
            "config_json": {
                **v6_5_4_multi_kelly_strict_manifest().config_json,
                "require_wn3_ready_early_premarket_hours": 18.0,
            },
        }
    )
    db3, eng3 = await _make_engine(tmp_path, m_fix3, now, name="fix3.db")
    try:
        res3 = await eng3.tick_event(
            event, snap, books, wn3_overlay_enabled=True, wn3_coverage_ready=False
        )
        assert res3.placed == []
        assert R_WAIT_WN3_COVERAGE in res3.skipped.get("*", [])
    finally:
        await db3.close()


@pytest.mark.asyncio
async def test_llbg_dec25_0241z_not_affected_by_v6_5_5_and_matches_v6_5_4(tmp_path: Path) -> None:
    event, now, snap, books = _llbg_dec25_fixture()

    db54, eng54 = await _make_engine(tmp_path, v6_5_4_multi_kelly_strict_manifest(), now, name="llbg54.db")
    db55, eng55 = await _make_engine(tmp_path, v6_5_5_multi_kelly_strict_manifest(), now, name="llbg55.db")
    try:
        res54 = await eng54.tick_event(
            event, snap, books, wn3_overlay_enabled=True, wn3_coverage_ready=True
        )
        res55 = await eng55.tick_event(
            event, snap, books, wn3_overlay_enabled=True, wn3_coverage_ready=True
        )
        assert len(res54.placed) == 1
        assert len(res55.placed) == 1
        assert res54.placed[0].bucket_id == "b_28"
        assert res55.placed[0].bucket_id == "b_28"
        assert res55.placed[0].outcome_side == "NO"
        assert res55.placed[0].limit_price == pytest.approx(res54.placed[0].limit_price)
        assert res55.placed[0].size_shares == pytest.approx(res54.placed[0].size_shares)
    finally:
        await db54.close()
        await db55.close()


@pytest.mark.asyncio
async def test_fix1_mass_valid_book_dist_thresholds(tmp_path: Path) -> None:
    event, now, snap, books = _fact_dec25_fixture()
    m_fix1 = v6_5_4_multi_kelly_strict_manifest().model_copy(
        update={
            "strategy_version": "kelly-fix1-thr",
            "config_json": {**v6_5_4_multi_kelly_strict_manifest().config_json, "use_mass_valid_book_dist": True},
        }
    )
    db, eng = await _make_engine(tmp_path, m_fix1, now, name="fix1_thr.db")
    try:
        ordered = sorted(event.buckets, key=lambda b: b.outcome_index)
        prob_by_id = {b.bucket_id: b for b in snap.buckets}
        raw_fair = {b.bucket_id: b.fair_probability for b in snap.buckets}

        # Case A: only 2 two-sided buckets even with mass >= 0.80 -> invalid (requires >= 3)
        books_2 = dict(books)
        for bid_id in ("b_32", "b_33", "b_36"):
            b_obj = next(b for b in ordered if b.bucket_id == bid_id)
            books_2[bid_id] = _book(event.event_id, b_obj, now, bid=None, ask=0.04)
        b34 = next(b for b in ordered if b.bucket_id == "b_34")
        b35 = next(b for b in ordered if b.bucket_id == "b_35")
        books_2["b_34"] = _book(event.event_id, b34, now, bid=0.40, ask=0.42)
        books_2["b_35"] = _book(event.event_id, b35, now, bid=0.45, ask=0.47)
        ctx_2 = eng._compute_buy_no_market_context(
            event, ordered, raw_fair, prob_by_id, books_2, now, intraday=False
        )
        assert ctx_2["mu_mkt"] is None

        # Case B: 4 two-sided buckets with mass = 0.70 < 0.80 -> invalid
        books_low_mass = dict(books)
        b36 = next(b for b in ordered if b.bucket_id == "b_36")
        books_low_mass["b_36"] = _book(event.event_id, b36, now, bid=None, ask=0.04)
        ctx_low = eng._compute_buy_no_market_context(
            event, ordered, raw_fair, prob_by_id, books_low_mass, now, intraday=False
        )
        assert ctx_low["mu_mkt"] is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fix2_and_fix3_never_block_exits_on_open_positions(tmp_path: Path) -> None:
    """Safeguards must block ONLY new entries while open position exits still run."""
    event = _make_11_bucket_event("FACT", date(2026, 12, 25), low_c=26, polarity=Polarity.LOWEST)
    now = datetime(2026, 12, 23, 22, 4, 15, tzinfo=timezone.utc)
    _, _, snap, books = _fact_dec25_fixture()
    # Remap snap/books to LOWEST event_id
    snap = snap.model_copy(
        update={
            "event_id": event.event_id,
            "buckets": [b.model_copy(update={"event_id": event.event_id}) for b in snap.buckets],
        }
    )
    books = {k: v.model_copy(update={"event_id": event.event_id}) for k, v in books.items()}
    # Simulate an OPEN YES position on b_35 whose fair (0.062) collapsed vs entry (0.295) -> EARLY_EXIT
    pos = PositionRecord(
        position_id="pos-open-1",
        event_id=event.event_id,
        bucket_id="b_35",
        bucket_label="35°C",
        token_id="t_35",
        station_icao="FACT",
        outcome_side="YES",
        shares=10.0,
        avg_entry_price=0.295,
        cost_basis_usd=2.95,
        mark_price=0.29,
        unrealized_pnl_usd=-0.05,
        realized_pnl_usd=0.0,
        expected_edge=0.08,
        status="OPEN",
        model_version="emos-phys-ai-v4.6.2b+wn3",
        strategy_version="kelly-v655-exit-test",
        opened_at_utc=now - timedelta(hours=2),
        updated_at_utc=now - timedelta(minutes=5),
    )

    m_exits = v6_5_5_multi_kelly_strict_manifest().model_copy(
        update={
            "strategy_version": "kelly-v655-exit-test",
            "config_json": {
                **v6_5_5_multi_kelly_strict_manifest().config_json,
                "event_level_anomaly_kill_switch": True,
            },
        }
    )
    db, eng = await _make_engine(tmp_path, m_exits, now, name="exits.db")
    try:
        await eng.store.ensure_model_version("emos-phys-ai-v4.6.2b+wn3", now)
        await eng.store.upsert_position(pos)
        # Routine METAR on local_date=2026-12-25 not needed when we check premarket exit,
        # OR check intraday LOWEST with event-level anomaly kill switch active:
        metar = MetarObservation(
            station_icao="FACT",
            observed_at_utc=datetime(2026, 12, 25, 1, 0, tzinfo=timezone.utc),
            ingested_at_utc=datetime(2026, 12, 25, 1, 2, tzinfo=timezone.utc),
            raw_report="METAR FACT 250100Z 00000KT CAVOK 29/18 Q1015",
            whole_temp_c=29,
            temp_c=29.0,
            is_routine=True,
        )
        # Move clock to intraday (outside blackout) so EARLY_EXIT triggers on LOWEST while b_35 still has anomaly divergence
        intraday_now = datetime(2026, 12, 25, 1, 15, tzinfo=timezone.utc)
        eng.clock.set(intraday_now)
        snap_intra = snap.model_copy(
            update={
                "computed_at_utc": intraday_now - timedelta(seconds=5),
                "buckets": [
                    b.model_copy(update={"computed_at_utc": intraday_now - timedelta(seconds=5)})
                    for b in snap.buckets
                ],
            }
        )
        books_intra = {
            k: v.model_copy(update={"ingested_at_utc": intraday_now - timedelta(seconds=2)})
            for k, v in books.items()
        }
        res = await eng.tick_event(
            event,
            snap_intra,
            books_intra,
            latest_metar=metar,
            wn3_overlay_enabled=True,
            wn3_coverage_ready=False,
        )
        # Exit SELL order MUST be placed even though event-level anomaly kill switch blocks all NEW buys
        assert any(o.side == "SELL" and o.bucket_id == "b_35" for o in res.placed)
        assert not any(o.side == "BUY" for o in res.placed)
        assert R_ANOMALY_DIVERGENCE in res.skipped.get("*", [])
        assert any(R_EARLY_EXIT in s.reason_codes for s in res.signals)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fix3_wait_wn3_coverage_fallback_inside_18h_and_non_wn3_brain(tmp_path: Path) -> None:
    event, _, snap, books = _llbg_dec25_fixture()
    # LLBG local_date=2026-12-25 (UTC+2) -> local midnight is 2026-12-24 22:00:00Z.
    # 1) At 2026-12-24 02:00:00Z (20h before midnight > 18h) with wn3_ready=False -> BLOCKED
    early_now = datetime(2026, 12, 24, 2, 0, 0, tzinfo=timezone.utc)
    snap_early = snap.model_copy(
        update={
            "computed_at_utc": early_now - timedelta(seconds=5),
            "buckets": [
                b.model_copy(update={"computed_at_utc": early_now - timedelta(seconds=5)})
                for b in snap.buckets
            ],
        }
    )
    books_early = {
        k: v.model_copy(update={"ingested_at_utc": early_now - timedelta(seconds=2)})
        for k, v in books.items()
    }
    db1, eng1 = await _make_engine(tmp_path, v6_5_5_multi_kelly_strict_manifest(), early_now, name="w1.db")
    try:
        res_block = await eng1.tick_event(
            event, snap_early, books_early, wn3_overlay_enabled=True, wn3_coverage_ready=False
        )
        assert res_block.placed == []
        assert R_WAIT_WN3_COVERAGE in res_block.skipped.get("*", [])

        # Non-WN3 brain (wn3_overlay_enabled=False) MUST NOT block even at 20h before midnight
        res_non_wn3 = await eng1.tick_event(
            event, snap_early, books_early, wn3_overlay_enabled=False, wn3_coverage_ready=False
        )
        assert any(o.bucket_id == "b_28" and o.outcome_side == "NO" for o in res_non_wn3.placed)
    finally:
        await db1.close()

    # 2) At 2026-12-24 05:10:00Z (16.83h before midnight <= 18h, outside NWP/METAR blackout) with wn3_ready=False -> ALLOWED
    within_18h = datetime(2026, 12, 24, 5, 10, 0, tzinfo=timezone.utc)
    snap_18 = snap.model_copy(
        update={
            "computed_at_utc": within_18h - timedelta(seconds=5),
            "buckets": [
                b.model_copy(update={"computed_at_utc": within_18h - timedelta(seconds=5)})
                for b in snap.buckets
            ],
        }
    )
    books_18 = {
        k: v.model_copy(update={"ingested_at_utc": within_18h - timedelta(seconds=2)})
        for k, v in books.items()
    }
    db2, eng2 = await _make_engine(tmp_path, v6_5_5_multi_kelly_strict_manifest(), within_18h, name="w2.db")
    try:
        res_fallback = await eng2.tick_event(
            event, snap_18, books_18, wn3_overlay_enabled=True, wn3_coverage_ready=False
        )
        assert any(o.bucket_id == "b_28" and o.outcome_side == "NO" for o in res_fallback.placed)
    finally:
        await db2.close()


def test_runtime_wn3_coverage_ready_live_and_replay_parity() -> None:
    """Verify AutonomousRuntime._resolve_wn3_coverage_ready matches LIVE hourly and replay daily_cycles_c."""
    event = _make_11_bucket_event("FACT", date(2026, 12, 25), low_c=26)
    rt = AutonomousRuntime(SimpleNamespace(state=SimpleNamespace()))
    now = datetime(2026, 12, 23, 22, 4, 15, tzinfo=timezone.utc)

    # LIVE path: only 17h of local day 2026-12-25 (< 18h required) -> False
    start_local_day_utc = datetime(2026, 12, 24, 22, 0, tzinfo=timezone.utc)
    hourly_17h = {
        (start_local_day_utc + timedelta(hours=h)).isoformat().replace("+00:00", "Z"): {
            "mean": 28.0 + 0.3 * h
        }
        for h in range(17)
    }
    ens_short = EnsembleSnapshot(
        event_id=event.event_id,
        station_icao="FACT",
        fetched_at_utc=now - timedelta(minutes=11),
        ingested_at_utc=now - timedelta(minutes=10),
        hourly_timestamps_utc=[start_local_day_utc + timedelta(hours=h) for h in range(24)],
        member_temps_c=[[30.0] * 24],
        member_count=1,
        metadata={
            "weathernext3_gee": {
                "collection_id": "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg",
                "ingestion_time_utc": (now - timedelta(hours=1)).isoformat(),
                "hourly_temp_c": hourly_17h,
            }
        },
    )
    assert rt._resolve_wn3_coverage_ready(event, now, ensemble=ens_short) is False

    # LIVE path: 22h of local day 2026-12-25 (>= 18h + diurnal peak) -> True
    hourly_22h = {
        (start_local_day_utc + timedelta(hours=h)).isoformat().replace("+00:00", "Z"): {
            "mean": 28.0 + 0.2 * h
        }
        for h in range(22)
    }
    ens_full = ens_short.model_copy(
        update={
            "metadata": {
                "weathernext3_gee": {
                    "collection_id": "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg",
                    "ingestion_time_utc": (now - timedelta(hours=1)).isoformat(),
                    "hourly_temp_c": hourly_22h,
                }
            }
        }
    )
    assert rt._resolve_wn3_coverage_ready(event, now, ensemble=ens_full) is True

    # Replay path: daily_cycles_c with future ingestion_time_utc -> False; past -> True
    ens_future_cycle = ens_short.model_copy(
        update={
            "metadata": {
                "weathernext3_gee": {
                    "collection_id": "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg",
                    "daily_cycles_c": {
                        "2026-12-25": [
                            {
                                "ingestion_time_utc": (now + timedelta(hours=2)).isoformat(),
                                "tmax_mean_c": 34.5,
                            }
                        ]
                    },
                }
            }
        }
    )
    assert rt._resolve_wn3_coverage_ready(event, now, ensemble=ens_future_cycle) is False
    assert rt._resolve_wn3_coverage_ready(event, now + timedelta(hours=3), ensemble=ens_future_cycle) is True
