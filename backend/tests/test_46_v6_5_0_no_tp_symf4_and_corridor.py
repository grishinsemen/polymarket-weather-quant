"""Unit tests for kelly-multi-strict-v6.5.0 (no_tp + symF4 + 70-84c corridor) and v6.3.4b compatibility."""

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
    MakerOrder,
    MetarObservation,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    StrategyVersionRecord,
    WeatherEvent,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    PHASE_PREMARKET,
    R_BUY_NO_TOO_CLOSE_TO_MODE,
    R_EARLY_EXIT,
    R_NO_PRICE_BOUNDS,
    R_PROFIT_TAKE,
    StrategyEngine,
    StrategyParams,
    TickResult,
    v6_3_4b_multi_kelly_strict_manifest,
    v6_3_5_multi_kelly_strict_manifest,
    v6_5_0_multi_kelly_strict_manifest,
    v6_5_1_multi_kelly_strict_manifest,
    v6_5_2_multi_kelly_strict_manifest,
    v6_5_3_multi_kelly_strict_manifest,
    v6_5_4_multi_kelly_strict_manifest,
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


def _make_books_from_mids(
    event: WeatherEvent, mids: list[float], now: datetime, half_spread: float = 0.02
) -> dict[str, OrderBookSnapshot]:
    out: dict[str, OrderBookSnapshot] = {}
    for b, mid in zip(event.buckets, mids):
        bid = max(0.01, round(mid - half_spread, 2))
        ask = min(0.99, round(mid + half_spread, 2))
        out[b.bucket_id] = _make_book(event.event_id, b.bucket_id, b.token_id, now, bid, ask)
    return out


def _make_probs(event: WeatherEvent, probs: list[float], now: datetime) -> EventProbabilitySnapshot:
    return EventProbabilitySnapshot(
        event_id=event.event_id,
        station_icao=event.station.icao,
        model_version="emos-phys-ai-v4.6.2b",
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
                model_version="emos-phys-ai-v4.6.2b",
            )
            for b, p in zip(event.buckets, probs)
        ],
    )


async def _run_tick(
    db_path: Path,
    ev: WeatherEvent,
    snap: EventProbabilitySnapshot,
    books: dict[str, OrderBookSnapshot],
    manifest: StrategyVersionRecord,
    now: datetime,
    metar: MetarObservation | None = None,
) -> TickResult:
    clock = VirtualClock(now)
    db = Database(str(db_path))
    await db.initialize()
    try:
        await db.upsert_weather_event(ev)
        executor = PaperExecutor(db=db, clock=clock)
        eng = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest)
        await eng.initialize()
        return await eng.tick_event(ev, snap, books, latest_metar=metar)
    finally:
        await db.close()


def test_v6_5_0_manifest_invariants_and_v6_3_4b_unchanged() -> None:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    m650 = v6_5_0_multi_kelly_strict_manifest(now)
    p650 = StrategyParams.from_manifest(m650)

    assert m650.strategy_version == "kelly-multi-strict-v6.5.0"
    assert m650.is_active is False
    assert m650.reference_bankroll == 100.0
    assert m650.kelly_fraction == 0.2
    assert m650.max_bucket_usd == 5.0
    assert m650.max_city_exposure_usd == 8.0
    assert m650.intraday_cash_reserve_ratio == 0.4
    assert m650.stale_feed_seconds == 30

    assert p650.disable_profit_take is True
    assert p650.disable_early_exit is False
    assert p650.forbid_lowest_buy_no is False
    assert p650.min_buy_no_price == pytest.approx(0.70)
    assert p650.max_buy_no_price == pytest.approx(0.84)
    assert p650.premarket_flb_max_buy_no_price == pytest.approx(0.84)
    assert p650.min_buy_no_dist_from_market_mode_by_segment == {
        "US_HIGHEST": 2,
        "EU_HIGHEST": 2,
        "US_LOWEST": 2,
        "EU_LOWEST": 2,
        "OTHER_INTL_HIGHEST": 1,
        "OTHER_INTL_LOWEST": 1,
        "LOWEST": 1,
    }

    # Backwards compatibility: v6.3.4b and legacy v6.3.5 manifests remain untouched.
    m634b = v6_3_4b_multi_kelly_strict_manifest(now)
    p634b = StrategyParams.from_manifest(m634b)
    assert p634b.disable_profit_take is False
    assert p634b.disable_early_exit is False
    assert p634b.min_buy_no_price == pytest.approx(0.45)
    assert p634b.max_buy_no_price == pytest.approx(0.70)
    assert p634b.premarket_flb_max_buy_no_price == pytest.approx(0.88)
    assert p634b.min_buy_no_dist_from_market_mode_by_segment == {
        "US_HIGHEST": 2,
        "EU_HIGHEST": 2,
        "OTHER_INTL_HIGHEST": 1,
        "LOWEST": 1,
    }

    m635_legacy = v6_3_5_multi_kelly_strict_manifest(now)
    assert m635_legacy.strategy_version == "kelly-multi-strict-v6.3.5"
    assert StrategyParams.from_manifest(m635_legacy).disable_profit_take is False


@pytest.mark.asyncio
async def test_v6_5_0_enforces_70_84c_corridor_in_premarket_and_intraday(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 19, 30, tzinfo=timezone.utc)
    # Market mode is b0 (YES mid=0.38).
    # b2 (dist=2): YES mid=0.33 -> NO bid=0.65 -> passive NO limit=0.66 (< 0.70 -> blocked in v6.5.0, allowed in v6.3.4b)
    # b3 (dist=3): YES mid=0.19 -> NO bid=0.79 -> passive NO limit=0.80 (in [0.70, 0.84] -> allowed in both)
    # b4 (dist=4): YES mid=0.14 -> NO bid=0.84 -> passive NO limit=0.85 (> 0.84 -> blocked in v6.5.0, allowed in v6.3.4b)
    ev = _make_five_bucket_event(icao="EDDM", polarity=Polarity.HIGHEST)
    books = _make_books_from_mids(ev, [0.38, 0.04, 0.33, 0.19, 0.14], now)
    snap = _make_probs(ev, [0.55, 0.24, 0.18, 0.025, 0.005], now)

    m650 = v6_5_0_multi_kelly_strict_manifest(now).model_copy(
        update={
            "reference_bankroll": 300.0,
            "max_bucket_usd": 8.0,
            "max_city_exposure_usd": 24.0,
            "config_json": {
                **v6_5_0_multi_kelly_strict_manifest(now).config_json,
                "max_trades_per_event": 5,
                "max_event_exposure_usd": 24.0,
                "max_buy_no_center_disagreement_c_by_segment": None,
                "enable_market_shrinkage": False,
                "enable_multi_kelly": False,
            },
        }
    )
    m634b = v6_3_4b_multi_kelly_strict_manifest(now).model_copy(
        update={
            "reference_bankroll": 300.0,
            "max_bucket_usd": 8.0,
            "max_city_exposure_usd": 24.0,
            "config_json": {
                **v6_3_4b_multi_kelly_strict_manifest(now).config_json,
                "max_trades_per_event": 5,
                "max_event_exposure_usd": 24.0,
                "max_buy_no_center_disagreement_c_by_segment": None,
                "enable_market_shrinkage": False,
                "enable_multi_kelly": False,
            },
        }
    )

    res_650 = await _run_tick(tmp_path / "pm_650.db", ev, snap, books, m650, now)
    placed_650 = {o.bucket_id for o in res_650.placed if o.outcome_side == "NO"}
    assert "b3" in placed_650
    assert "b2" not in placed_650
    assert "b4" not in placed_650
    assert R_NO_PRICE_BOUNDS in res_650.skipped.get("b2", [])
    assert R_NO_PRICE_BOUNDS in res_650.skipped.get("b4", [])

    res_634b = await _run_tick(tmp_path / "pm_634b.db", ev, snap, books, m634b, now)
    placed_634b = {o.bucket_id for o in res_634b.placed if o.outcome_side == "NO"}
    assert "b2" in placed_634b
    assert "b4" in placed_634b

    # Intraday verification: even if intraday BUY NO is enabled, max_buy_no_price=0.84 & min=0.70 still enforce [0.70, 0.84].
    intraday_now = datetime(2026, 12, 14, 11, 20, tzinfo=timezone.utc)
    books_id = _make_books_from_mids(ev, [0.38, 0.04, 0.33, 0.19, 0.14], intraday_now)
    snap_id = _make_probs(ev, [0.55, 0.24, 0.18, 0.025, 0.005], intraday_now)
    metar_id = MetarObservation(
        station_icao="EDDM",
        observed_at_utc=intraday_now - timedelta(minutes=15),
        ingested_at_utc=intraday_now - timedelta(minutes=14),
        raw_report="METAR EDDM 141105Z 00000KT 9999 SKC 10/02 Q1015",
        temp_c=10.0,
        whole_temp_c=10.0,
        is_routine=True,
        is_speci=False,
    )
    m650_id = m650.model_copy(
        update={
            "config_json": {
                **m650.config_json,
                "forbid_intraday_buy_no": False,
                "enable_blackout_windows": False,
            }
        }
    )
    res_id = await _run_tick(tmp_path / "id_650.db", ev, snap_id, books_id, m650_id, intraday_now, metar=metar_id)
    placed_id = {o.bucket_id for o in res_id.placed if o.outcome_side == "NO"}
    assert "b3" in placed_id
    assert "b2" not in placed_id
    assert "b4" not in placed_id
    assert R_NO_PRICE_BOUNDS in res_id.skipped.get("b2", [])
    assert R_NO_PRICE_BOUNDS in res_id.skipped.get("b4", [])


@pytest.mark.asyncio
async def test_v6_5_0_symmetric_lowest_mode_distance_guard(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 19, 30, tzinfo=timezone.utc)

    # Market mode is b1 (YES mid=0.42).
    # b2 (dist=1): YES mid=0.22 -> NO bid=0.76 -> passive NO limit=0.77 (inside 70-84c).
    # b3 (dist=2): YES mid=0.19 -> NO bid=0.79 -> passive NO limit=0.80 (inside 70-84c).
    mids = [0.12, 0.42, 0.22, 0.19, 0.05]
    probs = [0.18, 0.56, 0.08, 0.04, 0.14]

    # 1. US_LOWEST (KLGA): v6.5.0 blocks dist=1 (b2) and allows dist=2 (b3); v6.3.4b allows dist=1 (b2).
    m650 = v6_5_0_multi_kelly_strict_manifest(now).model_copy(
        update={
            "max_city_exposure_usd": 15.0,
            "config_json": {
                **v6_5_0_multi_kelly_strict_manifest(now).config_json,
                "max_event_exposure_usd": 15.0,
            },
        }
    )
    m634b = v6_3_4b_multi_kelly_strict_manifest(now).model_copy(
        update={
            "max_city_exposure_usd": 15.0,
            "config_json": {
                **v6_3_4b_multi_kelly_strict_manifest(now).config_json,
                "max_event_exposure_usd": 15.0,
            },
        }
    )
    ev_us = _make_five_bucket_event(icao="KLGA", polarity=Polarity.LOWEST)
    res_us_650 = await _run_tick(
        tmp_path / "us_low_650.db",
        ev_us,
        _make_probs(ev_us, probs, now),
        _make_books_from_mids(ev_us, mids, now),
        m650,
        now,
    )
    placed_us_650 = {o.bucket_id for o in res_us_650.placed if o.outcome_side == "NO"}
    assert "b2" not in placed_us_650
    assert R_BUY_NO_TOO_CLOSE_TO_MODE in res_us_650.skipped.get("b2", [])
    assert "b3" in placed_us_650

    res_us_634b = await _run_tick(
        tmp_path / "us_low_634b.db",
        ev_us,
        _make_probs(ev_us, probs, now),
        _make_books_from_mids(ev_us, mids, now),
        m634b,
        now,
    )
    placed_us_634b = {o.bucket_id for o in res_us_634b.placed if o.outcome_side == "NO"}
    assert "b2" in placed_us_634b

    # 2. EU_LOWEST (EDDM): v6.5.0 also enforces dist>=2 (b2 blocked, b3 allowed).
    ev_eu = _make_five_bucket_event(icao="EDDM", polarity=Polarity.LOWEST)
    res_eu_650 = await _run_tick(
        tmp_path / "eu_low_650.db",
        ev_eu,
        _make_probs(ev_eu, probs, now),
        _make_books_from_mids(ev_eu, mids, now),
        m650,
        now,
    )
    placed_eu_650 = {o.bucket_id for o in res_eu_650.placed if o.outcome_side == "NO"}
    assert "b2" not in placed_eu_650
    assert R_BUY_NO_TOO_CLOSE_TO_MODE in res_eu_650.skipped.get("b2", [])
    assert "b3" in placed_eu_650

    # 3. OTHER_INTL_LOWEST (RKSI): v6.5.0 blocks market mode itself (dist=0 -> b1) and allows dist>=1 (b2).
    ev_intl = _make_five_bucket_event(icao="RKSI", polarity=Polarity.LOWEST)
    res_intl_650 = await _run_tick(
        tmp_path / "intl_low_650.db",
        ev_intl,
        _make_probs(ev_intl, probs, now),
        _make_books_from_mids(ev_intl, mids, now),
        m650,
        now,
    )
    placed_intl_650 = {o.bucket_id for o in res_intl_650.placed if o.outcome_side == "NO"}
    assert "b1" not in placed_intl_650
    assert R_BUY_NO_TOO_CLOSE_TO_MODE in res_intl_650.skipped.get("b1", [])
    assert "b2" in placed_intl_650

    # Also verify OTHER_INTL_LOWEST works even without explicit "LOWEST" fallback key in mapping.
    m650_no_fallback = m650.model_copy(
        update={
            "config_json": {
                **m650.config_json,
                "min_buy_no_dist_from_market_mode_by_segment": {
                    "US_HIGHEST": 2,
                    "EU_HIGHEST": 2,
                    "US_LOWEST": 2,
                    "EU_LOWEST": 2,
                    "OTHER_INTL_HIGHEST": 1,
                    "OTHER_INTL_LOWEST": 1,
                },
            }
        }
    )
    res_intl_nofb = await _run_tick(
        tmp_path / "intl_low_nofb.db",
        ev_intl,
        _make_probs(ev_intl, probs, now),
        _make_books_from_mids(ev_intl, mids, now),
        m650_no_fallback,
        now,
    )
    assert R_BUY_NO_TOO_CLOSE_TO_MODE in res_intl_nofb.skipped.get("b1", [])
    assert "b2" in {o.bucket_id for o in res_intl_nofb.placed if o.outcome_side == "NO"}


@pytest.mark.asyncio
async def test_v6_5_0_disables_profit_take_but_preserves_early_exit(tmp_path: Path) -> None:
    entry_time = datetime(2026, 12, 13, 19, 30, tzinfo=timezone.utc)
    exit_time = datetime(2026, 12, 14, 11, 20, tzinfo=timezone.utc)  # 12:20 local Munich (> 09:00)
    ev = _make_five_bucket_event(icao="EDDM", polarity=Polarity.HIGHEST)

    async def _run_exit_scenario(
        db_name: str,
        manifest: StrategyVersionRecord,
        *,
        yes_mid: float,
        fair_yes: float,
        metar: MetarObservation | None,
    ) -> TickResult:
        clock = VirtualClock(entry_time)
        db = Database(str(tmp_path / db_name))
        await db.initialize()
        try:
            await db.upsert_weather_event(ev)
            executor = PaperExecutor(db=db, clock=clock)
            eng = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest)
            await eng.initialize()
            await eng.store.ensure_model_version("emos-phys-ai-v4.6.2b", entry_time)

            # Seed an open NO position on b3 at avg_entry_price = 0.78 (6 shares).
            order = MakerOrder(
                order_id=f"ord-seed-{db_name}",
                event_id=ev.event_id,
                station_icao=ev.station.icao,
                bucket_id="b3",
                token_id="tn3",
                side="BUY",
                outcome_side="NO",
                limit_price=0.78,
                size_shares=6.0,
                size_usd=round(6.0 * 0.78, 4),
                post_only=True,
                phase=PHASE_PREMARKET,
                status="OPEN",
                expected_edge=0.14,
                model_version="emos-phys-ai-v4.6.2b",
                strategy_version=manifest.strategy_version,
                created_at_utc=entry_time,
                updated_at_utc=entry_time,
            )
            await executor.place_order(order)
            # Touch fill at 0.78 on opposing NO ask (equivalently YES bid >= 0.22 -> NO ask <= 0.78).
            clock.advance(timedelta(minutes=5))
            touch_book = _make_book(ev.event_id, "b3", "tn3", clock.now(), bid=0.76, ask=0.78)
            fills = await executor.on_book(touch_book)
            assert len(fills) == 1 and order.order_id == fills[0].order_id

            # Advance to intraday exit evaluation.
            clock.set(exit_time)
            books_exit = _make_books_from_mids(ev, [0.40, 0.30, 0.15, yes_mid, 0.05], exit_time, half_spread=0.01)
            snap_exit = _make_probs(ev, [0.40, 0.30, 0.15, fair_yes, 0.05], exit_time)
            return await eng.tick_event(ev, snap_exit, books_exit, latest_metar=metar)
        finally:
            await db.close()

    m634b = v6_3_4b_multi_kelly_strict_manifest(entry_time)
    m650 = v6_5_0_multi_kelly_strict_manifest(entry_time)
    m650_dyn_tp = m650.model_copy(update={"config_json": {**m650.config_json, "enable_dynamic_take_profit": True}})
    m650_no_ee = m650.model_copy(update={"config_json": {**m650.config_json, "disable_early_exit": True}})

    # Scenario A: Convergence profit-take (entry NO=0.78, current YES mid=0.12 -> NO bid=0.87/ask=0.89 -> passive_sell=0.88;
    # fair NO=0.89 -> residual=0.01 <= 0.02 and 0.88 > 0.78 + 0.04 = 0.82).
    res_tp_634b = await _run_exit_scenario("tp_634b.db", m634b, yes_mid=0.12, fair_yes=0.11, metar=None)
    assert any(o.side == "SELL" and o.bucket_id == "b3" for o in res_tp_634b.placed)
    assert any(R_PROFIT_TAKE in s.reason_codes for s in res_tp_634b.signals)

    res_tp_650 = await _run_exit_scenario("tp_650.db", m650, yes_mid=0.12, fair_yes=0.11, metar=None)
    assert not any(o.side == "SELL" for o in res_tp_650.placed)

    res_dtp_650 = await _run_exit_scenario("dtp_650.db", m650_dyn_tp, yes_mid=0.12, fair_yes=0.11, metar=None)
    assert not any(o.side == "SELL" for o in res_dtp_650.placed)

    # Scenario B: Fresh Routine METAR erodes fair NO below market bid (YES mid=0.22 -> NO bid=0.77, fair YES=0.35 -> fair NO=0.65).
    fresh_metar = MetarObservation(
        station_icao="EDDM",
        observed_at_utc=exit_time - timedelta(minutes=15),
        ingested_at_utc=exit_time - timedelta(minutes=14),
        raw_report="METAR EDDM 141105Z 00000KT 9999 SKC 13/02 Q1015",
        temp_c=13.0,
        whole_temp_c=13.0,
        is_routine=True,
        is_speci=False,
    )
    res_ee_650 = await _run_exit_scenario("ee_650.db", m650, yes_mid=0.22, fair_yes=0.35, metar=fresh_metar)
    assert any(o.side == "SELL" and o.bucket_id == "b3" for o in res_ee_650.placed)
    assert any(R_EARLY_EXIT in s.reason_codes for s in res_ee_650.signals)

    res_no_ee = await _run_exit_scenario("no_ee_650.db", m650_no_ee, yes_mid=0.22, fair_yes=0.35, metar=fresh_metar)
    assert not any(o.side == "SELL" for o in res_no_ee.placed)


@pytest.mark.asyncio
async def test_cross_strategy_exit_attributes_to_position_and_never_orphans(tmp_path: Path) -> None:
    """Active v6.5.0 exiting a legacy v6.3.4b position tags SELL/signal/audit with v6.3.4b, reprices & cancels cleanly."""
    entry_time = datetime(2026, 12, 13, 19, 30, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 14, 11, 20, tzinfo=timezone.utc)
    ev = _make_five_bucket_event(icao="EDDM", polarity=Polarity.HIGHEST)

    clock = VirtualClock(entry_time)
    db = Database(str(tmp_path / "cross_strat_exit.db"))
    await db.initialize()
    try:
        await db.upsert_weather_event(ev)
        executor = PaperExecutor(db=db, clock=clock)
        m634b = v6_3_4b_multi_kelly_strict_manifest(entry_time)
        m650 = v6_5_0_multi_kelly_strict_manifest(entry_time)

        # Register both strategy versions (mimics live DB after switching v6.3.4b -> v6.5.0).
        eng_old = StrategyEngine(db=db, executor=executor, clock=clock, manifest=m634b)
        await eng_old.initialize()
        await eng_old.store.ensure_model_version("emos-phys-ai-v4.6.2b", entry_time)

        # Seed open NO position opened under kelly-multi-strict-v6.3.4b at 0.81 (6 shares).
        seed_order = MakerOrder(
            order_id="ord-legacy-buy",
            event_id=ev.event_id,
            station_icao=ev.station.icao,
            bucket_id="b3",
            token_id="tn3",
            side="BUY",
            outcome_side="NO",
            limit_price=0.81,
            size_shares=6.0,
            size_usd=4.86,
            post_only=True,
            phase=PHASE_PREMARKET,
            status="OPEN",
            expected_edge=0.10,
            model_version="emos-phys-ai-v4.6.2b",
            strategy_version="kelly-multi-strict-v6.3.4b",
            created_at_utc=entry_time,
            updated_at_utc=entry_time,
        )
        await executor.place_order(seed_order)
        clock.advance(timedelta(minutes=5))
        fills = await executor.on_book(_make_book(ev.event_id, "b3", "tn3", clock.now(), bid=0.79, ask=0.81))
        assert len(fills) == 1

        # Switch active engine to kelly-multi-strict-v6.5.0.
        clock.set(t1)
        eng_new = StrategyEngine(db=db, executor=executor, clock=clock, manifest=m650)
        await eng_new.initialize()

        metar = MetarObservation(
            station_icao="EDDM",
            observed_at_utc=t1 - timedelta(minutes=15),
            ingested_at_utc=t1 - timedelta(minutes=14),
            raw_report="METAR EDDM 141105Z 00000KT 9999 SKC 13/02 Q1015",
            temp_c=13.0,
            whole_temp_c=13.0,
            is_routine=True,
            is_speci=False,
        )

        # 1) Tick 1: EARLY_EXIT triggers under active v6.5.0 -> SELL order & signal must carry v6.3.4b (NOT v6.5.0).
        books_1 = _make_books_from_mids(ev, [0.35, 0.25, 0.15, 0.22, 0.03], t1, half_spread=0.01)
        snap_1 = _make_probs(ev, [0.35, 0.25, 0.15, 0.35, 0.05], t1)
        res_1 = await eng_new.tick_event(ev, snap_1, books_1, latest_metar=metar)
        sell_1 = [o for o in res_1.placed if o.side == "SELL" and o.bucket_id == "b3"]
        assert len(sell_1) == 1
        assert sell_1[0].strategy_version == "kelly-multi-strict-v6.3.4b"
        assert all(s.strategy_version == "kelly-multi-strict-v6.3.4b" for s in res_1.signals if s.side == "SELL")
        # Zero SELL orders or signals leaked to v6.5.0.
        all_orders = await eng_new.store.list_orders(limit=50)
        assert not any(o.strategy_version == "kelly-multi-strict-v6.5.0" for o in all_orders)

        # 2) Tick 2: Market moves lower by 6c (> 3-tick hysteresis) -> active v6.5.0 picks up legacy SELL,
        #    cancels sell_1 and replaces it with repriced SELL (also v6.3.4b), leaving exactly 1 resting SELL (no orphan).
        t2 = t1 + timedelta(minutes=5)
        clock.set(t2)
        books_2 = _make_books_from_mids(ev, [0.30, 0.25, 0.15, 0.28, 0.02], t2, half_spread=0.01)
        snap_2 = _make_probs(ev, [0.30, 0.25, 0.15, 0.42, 0.03], t2)
        res_2 = await eng_new.tick_event(ev, snap_2, books_2, latest_metar=metar)
        assert sell_1[0].order_id in res_2.cancelled
        sell_2 = [o for o in res_2.placed if o.side == "SELL" and o.bucket_id == "b3"]
        assert len(sell_2) == 1
        assert sell_2[0].strategy_version == "kelly-multi-strict-v6.3.4b"
        assert sell_2[0].limit_price < sell_1[0].limit_price
        resting_after_reprice = await eng_new.store.list_resting_orders(ev.event_id)
        assert len(resting_after_reprice) == 1
        assert resting_after_reprice[0].order_id == sell_2[0].order_id

        # 3) Tick 3: Fair NO recovers strongly above market bid (no longer EARLY_EXIT) -> active v6.5.0 cancels sell_2,
        #    leaving 0 resting orders (never orphaned).
        t3 = t2 + timedelta(minutes=5)
        clock.set(t3)
        books_3 = _make_books_from_mids(ev, [0.40, 0.30, 0.15, 0.12, 0.03], t3, half_spread=0.01)
        snap_3 = _make_probs(ev, [0.45, 0.35, 0.14, 0.04, 0.02], t3)
        res_3 = await eng_new.tick_event(ev, snap_3, books_3, latest_metar=metar)
        assert sell_2[0].order_id in res_3.cancelled
        assert await eng_new.store.list_resting_orders(ev.event_id) == []
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("polarity,expect_exit", [(Polarity.HIGHEST, False), (Polarity.LOWEST, True)])
async def test_disable_early_exit_highest_blocks_only_highest(
    tmp_path: Path, polarity: Polarity, expect_exit: bool
) -> None:
    entry_time = datetime(2026, 12, 13, 19, 30, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 14, 11, 30, tzinfo=timezone.utc)
    ev = _make_five_bucket_event(icao="EDDM", local_date=date(2026, 12, 14), polarity=polarity)

    m_base = v6_5_0_multi_kelly_strict_manifest(entry_time)
    assert StrategyParams.from_manifest(m_base).disable_early_exit_highest is False
    m_flag = m_base.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.5.0-test-no-ee-hi",
            "config_json": {**m_base.config_json, "disable_early_exit_highest": True},
        }
    )

    clock = VirtualClock(entry_time)
    db = Database(str(tmp_path / f"ee_hi_{polarity.value}.db"))
    await db.initialize()
    try:
        await db.upsert_weather_event(ev)
        executor = PaperExecutor(db=db, clock=clock)
        eng = StrategyEngine(db=db, executor=executor, clock=clock, manifest=m_flag)
        await eng.initialize()
        await eng.store.ensure_model_version("emos-phys-ai-v4.6.2b", entry_time)

        seed_order = MakerOrder(
            order_id=f"ord-seed-{polarity.value}",
            event_id=ev.event_id,
            station_icao=ev.station.icao,
            bucket_id="b3",
            token_id="tn3",
            side="BUY",
            outcome_side="NO",
            limit_price=0.81,
            size_shares=5.0,
            size_usd=4.05,
            expected_edge=0.10,
            post_only=True,
            phase=PHASE_PREMARKET,
            status="OPEN",
            model_version="emos-phys-ai-v4.6.2b",
            strategy_version=m_flag.strategy_version,
            created_at_utc=entry_time,
            updated_at_utc=entry_time,
        )
        await executor.place_order(seed_order)
        clock.advance(timedelta(minutes=5))
        fills = await executor.on_book(_make_book(ev.event_id, "b3", "tn3", clock.now(), bid=0.79, ask=0.81))
        assert len(fills) == 1

        clock.set(t1)
        metar = MetarObservation(
            station_icao="EDDM",
            observed_at_utc=t1 - timedelta(minutes=15),
            ingested_at_utc=t1 - timedelta(minutes=14),
            raw_report="METAR EDDM 141115Z 00000KT 9999 SKC 13/02 Q1015",
            temp_c=13.0,
            whole_temp_c=13.0,
            is_routine=True,
            is_speci=False,
        )
        books_1 = _make_books_from_mids(ev, [0.35, 0.25, 0.15, 0.22, 0.03], t1, half_spread=0.01)
        snap_1 = _make_probs(ev, [0.35, 0.25, 0.15, 0.35, 0.05], t1)
        res_1 = await eng.tick_event(ev, snap_1, books_1, latest_metar=metar)
        sells = [o for o in res_1.placed if o.side == "SELL" and o.bucket_id == "b3"]
        if expect_exit:
            assert len(sells) == 1
            assert any(R_EARLY_EXIT in s.reason_codes for s in res_1.signals if s.side == "SELL")
        else:
            assert sells == []
            assert not any(R_EARLY_EXIT in s.reason_codes for s in res_1.signals)
    finally:
        await db.close()


def test_v6_5_1_manifest_invariants_and_v6_5_0_unchanged() -> None:
    now = datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc)
    m650 = v6_5_0_multi_kelly_strict_manifest(now)
    m651 = v6_5_1_multi_kelly_strict_manifest(now)
    p650 = StrategyParams.from_manifest(m650)
    p651 = StrategyParams.from_manifest(m651)

    assert m651.strategy_version == "kelly-multi-strict-v6.5.1"
    assert m651.is_active is False
    assert m651.stale_feed_seconds == 30
    assert p651.disable_profit_take is True
    assert p651.disable_early_exit is False
    assert p651.disable_early_exit_highest is True
    assert p651.min_buy_no_price == pytest.approx(0.70)
    assert p651.max_buy_no_price == pytest.approx(0.84)
    assert p651.premarket_flb_max_buy_no_price == pytest.approx(0.84)
    assert p651.min_buy_no_dist_from_market_mode_by_segment == p650.min_buy_no_dist_from_market_mode_by_segment

    # v6.5.0 manifest remains untouched.
    assert m650.strategy_version == "kelly-multi-strict-v6.5.0"
    assert p650.disable_early_exit_highest is False
    assert "disable_early_exit_highest" not in (m650.config_json or {})


def test_v6_5_2_manifest_invariants_and_full_hold_to_settlement() -> None:
    now = datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc)
    m650 = v6_5_0_multi_kelly_strict_manifest(now)
    m652 = v6_5_2_multi_kelly_strict_manifest(now)
    p650 = StrategyParams.from_manifest(m650)
    p652 = StrategyParams.from_manifest(m652)

    assert m652.strategy_version == "kelly-multi-strict-v6.5.2"
    assert m652.is_active is False
    assert m652.stale_feed_seconds == 30
    assert m652.intraday_cash_reserve_ratio == pytest.approx(0.4)
    assert p652.disable_profit_take is True
    assert p652.disable_early_exit is True
    assert p652.disable_early_exit_highest is False
    assert p652.min_buy_no_price == pytest.approx(0.70)
    assert p652.max_buy_no_price == pytest.approx(0.84)
    assert p652.premarket_flb_max_buy_no_price == pytest.approx(0.84)
    assert p652.min_buy_no_dist_from_market_mode_by_segment == p650.min_buy_no_dist_from_market_mode_by_segment
    assert p650.disable_early_exit is False


def test_v6_5_3_manifest_invariants_single_param_upgrade_from_v6_5_1() -> None:
    now = datetime(2026, 12, 23, 10, 30, tzinfo=timezone.utc)
    m651 = v6_5_1_multi_kelly_strict_manifest(now)
    m653 = v6_5_3_multi_kelly_strict_manifest(now)
    p651 = StrategyParams.from_manifest(m651)
    p653 = StrategyParams.from_manifest(m653)

    assert m653.strategy_version == "kelly-multi-strict-v6.5.3"
    assert m653.is_active is False
    assert m653.stale_feed_seconds == 30
    assert m653.intraday_cash_reserve_ratio == pytest.approx(0.4)

    expected_gap = {
        "US_HIGHEST": 0.8,
        "EU_HIGHEST": 0.8,
        "OTHER_INTL_HIGHEST": 0.8,
        "OTHER_INTL_LOWEST": 0.8,
        "LOWEST": 0.8,
    }
    assert p653.max_buy_no_center_disagreement_c_by_segment == expected_gap

    # Single-parameter diff: every other config key matches v6.5.1 identically.
    cfg_651 = dict(m651.config_json or {})
    cfg_653 = dict(m653.config_json or {})
    assert set(cfg_653.keys()) == set(cfg_651.keys())
    for k, v in cfg_651.items():
        if k == "max_buy_no_center_disagreement_c_by_segment":
            continue
        assert cfg_653[k] == v, f"Unexpected diff on {k}: {cfg_653[k]!r} != {v!r}"

    # v6.5.1 manifest remains untouched.
    assert p651.max_buy_no_center_disagreement_c_by_segment == {
        "US_HIGHEST": 0.8,
        "EU_HIGHEST": 0.8,
    }


def test_v6_5_4_manifest_invariants_single_param_upgrade_from_v6_5_3() -> None:
    now = datetime(2026, 12, 23, 13, 35, tzinfo=timezone.utc)
    m653 = v6_5_3_multi_kelly_strict_manifest(now)
    m654 = v6_5_4_multi_kelly_strict_manifest(now)
    p653 = StrategyParams.from_manifest(m653)
    p654 = StrategyParams.from_manifest(m654)

    assert m654.strategy_version == "kelly-multi-strict-v6.5.4"
    assert m654.is_active is False
    assert m654.stale_feed_seconds == 30
    assert m654.intraday_cash_reserve_ratio == pytest.approx(0.4)
    assert p654.high_mae_highest_stations == ()
    assert p654.min_entry_shares == pytest.approx(6.0)
    assert p654.enable_synoptic_cluster_cap is False

    # Single-parameter diff: every other config key matches v6.5.3 identically.
    cfg_653 = dict(m653.config_json or {})
    cfg_654 = dict(m654.config_json or {})
    assert set(cfg_654.keys()) == set(cfg_653.keys())
    for k, v in cfg_653.items():
        if k == "high_mae_highest_stations":
            continue
        assert cfg_654[k] == v, f"Unexpected diff on {k}: {cfg_654[k]!r} != {v!r}"

    # v6.5.3 manifest remains untouched.
    assert len(p653.high_mae_highest_stations) > 0
