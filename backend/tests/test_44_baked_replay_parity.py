"""Bit-exact parity tests for InMemoryReplayStore and baked 5m Replay Bundles."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.models import (
    Bucket,
    ClvSnapshot,
    EnsembleSnapshot,
    FillRecord,
    MakerOrder,
    MetarObservation,
    ModelVersionRecord,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    SignalCard,
    Station,
    StrategyVersionRecord,
    WeatherEvent,
)
from weather_quant.replay.bundle_runner import (
    bake_bundle_probs,
    bake_replay_bundle,
    load_bundle_probs,
    load_replay_bundle,
    run_replay_on_bundle,
)
from weather_quant.replay.fast_store import InMemoryReplayStore
from weather_quant.replay.runner import execute_replay_isolated, load_replay_archive_inputs
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import StrategyStore, default_strategy_manifest

_EPS = 1e-6


def _dt(day: int, hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, minute, second, tzinfo=timezone.utc)


def _make_event(event_id: str, icao: str, tz_name: str, local_day: date, temps: list[int]) -> WeatherEvent:
    station = Station(
        icao=icao,
        name=icao,
        city=icao,
        country="FR" if icao == "LFPB" else "GB",
        lat=48.9694 if icao == "LFPB" else 51.5053,
        lon=2.4414 if icao == "LFPB" else 0.0553,
        elevation_m=67.0,
        timezone=tz_name,
    )
    buckets: list[Bucket] = []
    for idx, t in enumerate(temps):
        if idx == 0:
            label, lo, hi = f"{t}°C or below", None, float(t)
        elif idx == len(temps) - 1:
            label, lo, hi = f"{t}°C or higher", float(t), None
        else:
            label, lo, hi = f"{t}°C", float(t), float(t)
        buckets.append(
            Bucket(
                bucket_id=f"{event_id}-b{idx}",
                market_id=f"{event_id}-m{idx}",
                label=label,
                token_id=f"{event_id}-yes-{idx}",
                no_token_id=f"{event_id}-no-{idx}",
                lower_bound=lo,
                upper_bound=hi,
                unit="C",
                outcome_index=idx,
            )
        )
    return WeatherEvent(
        event_id=event_id,
        slug=event_id,
        title=f"Highest temperature {icao} {local_day.isoformat()}",
        url=f"https://polymarket.com/event/{event_id}",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        unit="C",
        remark_tenths_enabled=False,
        buckets=buckets,
        neg_risk=True,
        fees_enabled=True,
        fee_type="weather_fees",
        active=True,
        discovered_at_utc=_dt(local_day.day, 0, 0),
    )


def _book(
    ev: WeatherEvent,
    b_idx: int,
    bid: float,
    ask: float,
    ts: datetime,
    *,
    bid_size: float = 100.0,
    ask_size: float = 100.0,
) -> OrderBookSnapshot:
    bk = ev.buckets[b_idx]
    return OrderBookSnapshot(
        event_id=ev.event_id,
        bucket_id=bk.bucket_id,
        token_id=bk.token_id,
        bids=[OrderLevel(price=bid, size=bid_size)],
        asks=[OrderLevel(price=ask, size=ask_size)],
        best_bid=bid,
        best_ask=ask,
        midpoint=round((bid + ask) / 2.0, 6),
        spread=round(ask - bid, 6),
        tick_size=0.01,
        ingested_at_utc=ts,
        is_stale=False,
    )


def _ens(ev: WeatherEvent, ts: datetime, temps_by_member: list[float]) -> EnsembleSnapshot:
    base = _dt(ev.local_date.day, 0) - timedelta(hours=3)
    hours = [base + timedelta(hours=h) for h in range(30)]
    member_temps = [
        [t - 3.0 + 3.0 * (1.0 - abs((h - 16) / 14.0)) for h in range(30)]
        for t in temps_by_member
    ]
    return EnsembleSnapshot(
        event_id=ev.event_id,
        station_icao=ev.station.icao,
        fetched_at_utc=ts,
        ingested_at_utc=ts,
        models=["ecmwf_ifs025"],
        member_count=len(temps_by_member),
        hourly_timestamps_utc=hours,
        member_temps_c=member_temps,
        metadata={},
    )


def _metar(icao: str, obs_ts: datetime, ing_ts: datetime, temp_c: int, *, routine: bool = True) -> MetarObservation:
    prefix = "METAR" if routine else "SPECI"
    temp_str = f"M{abs(temp_c):02d}" if temp_c < 0 else f"{temp_c:02d}"
    return MetarObservation(
        station_icao=icao,
        raw_report=f"{prefix} {icao} {obs_ts.strftime('%d%H%M')}Z 18005KT 9999 FEW030 {temp_str}/02 Q1018",
        observed_at_utc=obs_ts,
        ingested_at_utc=ing_ts,
        temp_c=float(temp_c),
        whole_temp_c=temp_c,
        remark_tenths_c=None,
        has_remark_tenths=False,
        is_routine=routine,
    )


async def test_in_memory_replay_store_parity_with_sqlite_strategy_store() -> None:
    db = Database(":memory:")
    await db.initialize()
    try:
        sql_store = StrategyStore(db)
        mem_store = InMemoryReplayStore(record_audit=True)
        await sql_store.ensure_schema()
        await mem_store.ensure_schema()

        strat = default_strategy_manifest().model_copy(
            update={"strategy_version": "parity-strat-v1", "created_at_utc": _dt(2, 0)}
        )
        mv = "parity-model-v1"

        for st in (sql_store, mem_store):
            await st.ensure_model_version(mv, _dt(2, 0))
            await st.register_strategy_version(strat)
            assert await st.is_paused() is False
            await st.set_paused(True, _dt(2, 0, 1))
            assert await st.is_paused() is True
            await st.set_paused(False, _dt(2, 0, 2))
            assert await st.is_paused() is False

            with pytest.raises(ValueError, match="immutable"):
                await st.register_strategy_version(strat.model_copy(update={"min_edge": 0.99}))

            await st.insert_signal(
                SignalCard(
                    signal_id="sig-1",
                    event_id="ev-1",
                    station_icao="LFPB",
                    bucket_id="b-1",
                    bucket_label="10°C",
                    phase="PREMARKET_ENTRY",
                    side="BUY",
                    outcome_side="YES",
                    fair_probability=0.55,
                    limit_price=0.40,
                    edge=0.15,
                    suggested_size_usd=4.0,
                    reason_codes=["EDGE"],
                    model_version=mv,
                    strategy_version=strat.strategy_version,
                    created_at_utc=_dt(2, 1, 0),
                )
            )
            await st.insert_signal(
                SignalCard(
                    signal_id="sig-2",
                    event_id="ev-1",
                    station_icao="LFPB",
                    bucket_id="b-1",
                    bucket_label="10°C",
                    phase="INTRADAY_REPRICING",
                    side="BUY",
                    outcome_side="YES",
                    fair_probability=0.62,
                    limit_price=0.42,
                    edge=0.20,
                    suggested_size_usd=4.0,
                    reason_codes=["EDGE"],
                    model_version=mv,
                    strategy_version=strat.strategy_version,
                    created_at_utc=_dt(2, 1, 0),
                )
            )

            await st.insert_order(
                MakerOrder(
                    order_id="ord-1",
                    event_id="ev-1",
                    station_icao="LFPB",
                    bucket_id="b-1",
                    token_id="tok-1",
                    side="BUY",
                    outcome_side="YES",
                    limit_price=0.40,
                    size_shares=10.0,
                    size_usd=4.0,
                    post_only=True,
                    phase="PREMARKET_ENTRY",
                    status="OPEN",
                    expected_edge=0.15,
                    model_version=mv,
                    strategy_version=strat.strategy_version,
                    created_at_utc=_dt(2, 1, 0),
                    updated_at_utc=_dt(2, 1, 0),
                )
            )
            # Partial BUY fill
            await st.record_fill(
                FillRecord(
                    fill_id="fill-1",
                    order_id="ord-1",
                    event_id="ev-1",
                    station_icao="LFPB",
                    bucket_id="b-1",
                    side="BUY",
                    outcome_side="YES",
                    fill_price=0.40,
                    fill_shares=4.0,
                    fill_usd=1.60,
                    fee_usd=0.04,
                    is_maker=False,
                    expected_edge=0.15,
                    model_version=mv,
                    strategy_version=strat.strategy_version,
                    filled_at_utc=_dt(2, 1, 5),
                ),
                "10°C",
            )
            await st.set_order_status("ord-1", "PARTIAL", _dt(2, 1, 5))

            # Caller mutation of filled_shares_by_order() must NOT corrupt store state
            fm = await st.filled_shares_by_order()
            fm["ord-1"] = 999.0
            assert (await st.filled_shares_by_order())["ord-1"] == pytest.approx(4.0)

            # Second BUY fill completes order
            await st.record_fill(
                FillRecord(
                    fill_id="fill-2",
                    order_id="ord-1",
                    event_id="ev-1",
                    station_icao="LFPB",
                    bucket_id="b-1",
                    side="BUY",
                    outcome_side="YES",
                    fill_price=0.40,
                    fill_shares=6.0,
                    fill_usd=2.40,
                    fee_usd=0.06,
                    is_maker=False,
                    expected_edge=0.15,
                    model_version=mv,
                    strategy_version=strat.strategy_version,
                    filled_at_utc=_dt(2, 1, 10),
                ),
                "10°C",
            )
            await st.set_order_status("ord-1", "FILLED", _dt(2, 1, 10))

            # Partial SELL fill (realizes PnL + audit)
            await st.insert_order(
                MakerOrder(
                    order_id="ord-sell-1",
                    event_id="ev-1",
                    station_icao="LFPB",
                    bucket_id="b-1",
                    token_id="tok-1",
                    side="SELL",
                    outcome_side="YES",
                    limit_price=0.60,
                    size_shares=5.0,
                    size_usd=3.00,
                    post_only=True,
                    phase="INTRADAY_REPRICING",
                    status="OPEN",
                    model_version=mv,
                    strategy_version=strat.strategy_version,
                    created_at_utc=_dt(2, 1, 55),
                    updated_at_utc=_dt(2, 1, 55),
                )
            )
            await st.record_fill(
                FillRecord(
                    fill_id="fill-3",
                    order_id="ord-sell-1",
                    event_id="ev-1",
                    station_icao="LFPB",
                    bucket_id="b-1",
                    side="SELL",
                    outcome_side="YES",
                    fill_price=0.60,
                    fill_shares=5.0,
                    fill_usd=3.00,
                    fee_usd=0.0,
                    is_maker=True,
                    model_version=mv,
                    strategy_version=strat.strategy_version,
                    filled_at_utc=_dt(2, 2, 0),
                ),
                "10°C",
            )
            # Mark open remainder
            pos = await st.get_open_position("ev-1", "b-1", "YES")
            assert pos is not None
            await st.mark_position(pos, 0.58, _dt(2, 2, 5))

            # Idempotent CLV insert
            c1 = ClvSnapshot(
                clv_id="clv-1",
                fill_id="fill-1",
                event_id="ev-1",
                bucket_id="b-1",
                outcome_side="YES",
                entry_price=0.40,
                benchmark_midpoint=0.47,
                clv=0.07,
                horizon_minutes=30,
                model_version=mv,
                strategy_version=strat.strategy_version,
                captured_at_utc=_dt(2, 1, 35),
            )
            assert await st.insert_clv(c1) is True
            assert await st.insert_clv(c1) is False

        assert await mem_store.latest_entry_fair("ev-1", "b-1", "YES") == await sql_store.latest_entry_fair("ev-1", "b-1", "YES")
        assert await mem_store.last_buy_fill_time("ev-1", "b-1", "YES") == await sql_store.last_buy_fill_time("ev-1", "b-1", "YES")
        assert await mem_store.entry_fee_per_share("ev-1", "b-1", "YES") == pytest.approx(
            await sql_store.entry_fee_per_share("ev-1", "b-1", "YES"), abs=1e-12
        )
        assert await mem_store.commitments(model_version=mv, strategy_version=strat.strategy_version) == await sql_store.commitments(
            model_version=mv, strategy_version=strat.strategy_version
        )
        assert await mem_store.commitments_by_station(
            model_version=mv, strategy_version=strat.strategy_version
        ) == await sql_store.commitments_by_station(model_version=mv, strategy_version=strat.strategy_version)
        assert await mem_store.realized_pnl(model_version=mv, strategy_version=strat.strategy_version) == pytest.approx(
            await sql_store.realized_pnl(model_version=mv, strategy_version=strat.strategy_version), abs=1e-12
        )
        assert await mem_store.count_event_buy_entries(
            "ev-1", model_version=mv, strategy_version=strat.strategy_version
        ) == await sql_store.count_event_buy_entries("ev-1", model_version=mv, strategy_version=strat.strategy_version)
        assert await mem_store.list_resting_orders() == await sql_store.list_resting_orders()
        assert len(await mem_store.list_audit()) == len(await sql_store.list_audit())

        p_sql = await sql_store.portfolio_summary(strat, mv, _dt(2, 2, 10))
        p_mem = await mem_store.portfolio_summary(strat, mv, _dt(2, 2, 10))
        assert p_mem.model_dump() == p_sql.model_dump()

        # record_audit=False suppresses audit entries cleanly
        quiet = InMemoryReplayStore(record_audit=False)
        await quiet.add_audit(
            decision="SKIP",
            reason_codes=["NO_EDGE"],
            model_version=mv,
            strategy_version=strat.strategy_version,
            now=_dt(2, 2, 10),
        )
        assert await quiet.list_audit() == []
    finally:
        await db.close()


async def test_baked_replay_bundle_bit_exact_parity(tmp_path: Path) -> None:
    archive_store = ParquetArchiveStore(tmp_path / "archive")
    ev1 = _make_event("ev-lfpb-d2", "LFPB", "Europe/Paris", date(2026, 12, 2), [6, 7, 8, 9, 10])
    ev2 = _make_event("ev-eglc-d2", "EGLC", "Europe/London", date(2026, 12, 2), [5, 6, 7, 8, 9])
    events = [ev1, ev2]

    # Ensembles favoring 8°C for LFPB and 7°C for EGLC
    ensembles = [
        _ens(ev1, _dt(2, 0, 1), [8.0, 8.1, 7.9, 8.2, 8.0, 7.8, 8.3, 8.1]),
        _ens(ev2, _dt(2, 0, 1), [7.0, 7.2, 6.9, 7.1, 7.0, 6.8, 7.1, 7.2]),
    ]

    # Books with premarket mispricing, non-crossing -> crossing sub-bar touches, CLV horizons, and TP move
    books: list[OrderBookSnapshot] = []
    # Initial premarket snapshots at 00:02 (before 00:05 tick)
    for b_i in range(5):
        books.append(_book(ev1, b_i, 0.05 if b_i != 2 else 0.12, 0.09 if b_i != 2 else 0.16, _dt(2, 0, 2)))
        books.append(_book(ev2, b_i, 0.05 if b_i != 2 else 0.18, 0.09 if b_i != 2 else 0.22, _dt(2, 0, 2)))

    # 00:07 non-crossing passive move, then 00:08 sub-bar touch fill for ev1 bucket 2 (YES) & ev2 bucket 1 (NO)
    books.append(_book(ev1, 2, 0.14, 0.19, _dt(2, 0, 7)))
    books.append(_book(ev1, 2, 0.10, 0.13, _dt(2, 0, 8), ask_size=40.0))
    books.append(_book(ev1, 2, 0.15, 0.20, _dt(2, 0, 9)))

    # Partial + follow-through for ev1 bucket 3 (high YES bid -> attractive BUY NO)
    books.append(_book(ev1, 3, 0.52, 0.58, _dt(2, 0, 2)))
    books.append(_book(ev1, 3, 0.60, 0.65, _dt(2, 0, 7), bid_size=12.0))
    books.append(_book(ev1, 3, 0.63, 0.68, _dt(2, 0, 8), bid_size=120.0))
    books.append(_book(ev1, 3, 0.50, 0.56, _dt(2, 0, 9)))

    # Follow-up books across 5m / 15m / 30m / 60m CLV horizons + take-profit move
    for mins in (15, 30, 45, 65, 90):
        h, m = divmod(mins, 60)
        ts = _dt(2, h, m)
        for b_i in range(5):
            if b_i == 2:
                # Price converges up -> triggers CLV + Take-Profit maker SELL
                books.append(_book(ev1, b_i, 0.58 if mins >= 65 else 0.30, 0.62 if mins >= 65 else 0.34, ts))
                books.append(_book(ev2, b_i, 0.45 if mins >= 65 else 0.28, 0.49 if mins >= 65 else 0.32, ts))
            elif b_i == 3:
                books.append(_book(ev1, b_i, 0.18 if mins >= 65 else 0.35, 0.22 if mins >= 65 else 0.39, ts))
                books.append(_book(ev2, b_i, 0.08, 0.12, ts))
            else:
                books.append(_book(ev1, b_i, 0.05, 0.09, ts))
                books.append(_book(ev2, b_i, 0.05, 0.09, ts))

    # Closing price push to fill resting TP SELLs before settlement
    books.append(_book(ev1, 2, 0.68, 0.72, _dt(2, 1, 37)))
    books.append(_book(ev1, 2, 0.69, 0.73, _dt(2, 1, 42)))

    # Routine METARs leading to settlement on 2026-12-03 (plus one SPECI that must be ignored)
    metars = [
        _metar("LFPB", _dt(2, 10, 0), _dt(2, 10, 2), 6),
        _metar("LFPB", _dt(2, 11, 30), _dt(2, 11, 31), 10, routine=False),  # SPECI ignored
        _metar("LFPB", _dt(2, 14, 0), _dt(2, 14, 2), 8),
        _metar("EGLC", _dt(2, 10, 0), _dt(2, 10, 2), 6),
        _metar("EGLC", _dt(2, 14, 0), _dt(2, 14, 2), 9),
        _metar("LFPB", _dt(3, 4, 0), _dt(3, 4, 2), 7),
        _metar("EGLC", _dt(3, 4, 0), _dt(3, 4, 2), 8),
    ]

    archive_store.write_orderbook_snapshots(books)
    archive_store.write_ensemble_snapshots(ensembles)
    archive_store.write_metar_observations(metars)

    model_a = ModelVersionRecord(
        model_version="bundle-test-model-a",
        model_type="baseline",
        description="Synthetic baseline model A",
        feature_schema_hash="test",
        config_json={"bias_window_days": 30},
        created_at_utc=_dt(2, 0),
    )
    model_b = model_a.model_copy(
        update={
            "model_version": "bundle-test-model-b",
            "config_json": {"bias_window_days": 14},
        }
    )
    strat = StrategyVersionRecord(
        strategy_version="bundle-test-strat",
        description="Synthetic parity strategy",
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=1.0,
        stale_feed_seconds=3600.0,
        cutoff_minutes_before_settlement=30.0,
        config_json={
            "enable_buy_yes": True,
            "enable_buy_no": True,
            "enable_dynamic_take_profit": True,
            "hold_to_expiry": False,
            "take_profit_min_profit": 0.03,
            "take_profit_premium": 0.02,
            "enforce_fresh_executor_books": False,
            "strict_maker_fills": False,
        },
        created_at_utc=_dt(2, 0),
    )

    start_utc = _dt(2, 0, 0)
    end_utc = _dt(3, 6, 0)
    book_scan, ens_in, met_in, prior_ens, prior_met, rs, re = load_replay_archive_inputs(
        archive_store=archive_store,
        events=events,
        model_rec=model_a,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        load_prior_history=False,
    )

    # 1. Slow reference fast-mode replay (aiosqlite :memory: + iter_orderbook_tick_chunks)
    event_ids = {e.event_id for e in events}
    ref = await execute_replay_isolated(
        events=events,
        model_rec=model_a,
        strategy_rec=strat,
        ensembles=ens_in,
        metars=met_in,
        dataset_start_utc=rs,
        dataset_end_utc=re,
        decision_times=None,
        strict_temporal=True,
        mos_model=None,
        recent_bias_by_station={},
        prior_ensembles=prior_ens,
        prior_metars=prior_met,
        replay_mode="fast",
        prob_cache_dir=tmp_path / "prob_cache",
        book_scan=book_scan,
        book_chunk_iter_fn=lambda t: archive_store.iter_orderbook_tick_chunks(
            ticks=t,
            file_ranges=book_scan.file_ranges,
            start_utc=start_utc,
            end_utc=end_utc,
            event_ids=event_ids,
            include_subbar_extremes=True,
        ),
    )

    # 2. Bake bundle (extremes mode) and run fast engine
    bundle_dir = tmp_path / "bundles" / "2026-12" / "2026-12-02_to_2026-12-03"
    bake_replay_bundle(
        output_dir=bundle_dir,
        events=events,
        ensembles=ens_in,
        metars=met_in,
        prior_ensembles=prior_ens,
        prior_metars=prior_met,
        dataset_start_utc=rs,
        dataset_end_utc=re,
        archive_store=archive_store,
        book_scan=book_scan,
        subbar_mode="extremes",
        models=[(model_a, None)],
        recent_bias_by_station={},
        strict_temporal=True,
        prob_cache_dir=tmp_path / "prob_cache",
    )
    bundle = load_replay_bundle(bundle_dir, load_subbar=True)
    probs_a = load_bundle_probs(bundle_dir, model_a, verify_config_hash=True)
    fast = await run_replay_on_bundle(
        bundle=bundle,
        model_rec=model_a,
        strategy_rec=strat,
        probs=probs_a,
        strict_temporal=True,
        record_audit=False,
        eval_premarket_forecasts=True,
    )

    # Ensure scenario actually traded & settled
    assert ref.order_count > 0
    assert len(ref.trade_log) > 0

    # Bit-exact structural checks
    assert fast.order_count == ref.order_count
    assert fast.filled_order_count == ref.filled_order_count
    assert len(fast.trade_log) == len(ref.trade_log)
    for f_tr, r_tr in zip(fast.trade_log, ref.trade_log):
        assert f_tr.event_id == r_tr.event_id
        assert f_tr.bucket_id == r_tr.bucket_id
        assert f_tr.side == r_tr.side
        assert f_tr.outcome_side == r_tr.outcome_side
        assert f_tr.fill_price == r_tr.fill_price
        assert f_tr.fill_shares == r_tr.fill_shares
        assert f_tr.fill_usd == r_tr.fill_usd
        assert f_tr.fee_usd == r_tr.fee_usd
        assert f_tr.is_maker == r_tr.is_maker
        assert f_tr.filled_at_utc == r_tr.filled_at_utc

    # Numeric tolerances <= 1e-6
    assert abs(fast.summary.net_pnl_usd - ref.summary.net_pnl_usd) <= _EPS
    assert abs(fast.summary.max_drawdown_usd - ref.summary.max_drawdown_usd) <= _EPS
    assert abs(fast.summary.avg_clv - ref.summary.avg_clv) <= _EPS
    assert abs(fast.summary.brier_score - ref.summary.brier_score) <= _EPS
    assert abs((fast.summary.log_loss or 0.0) - (ref.summary.log_loss or 0.0)) <= _EPS
    fast_st = (fast.summary.diagnostics or {}).get("strategy", {})
    ref_st = (ref.summary.diagnostics or {}).get("strategy", {})
    assert abs(fast_st.get("settled_pnl_usd", 0.0) - ref_st.get("settled_pnl_usd", 0.0)) <= _EPS
    if ref_st.get("maker_clv_30m") is not None:
        assert abs(fast_st["maker_clv_30m"] - ref_st["maker_clv_30m"]) <= _EPS

    # 3. Verify --add-model does NOT touch orderbook parquet files
    b5_path = bundle_dir / "books_5m.parquet"
    bsub_path = bundle_dir / "books_subbar.parquet"
    mtime_5m = os.stat(b5_path).st_mtime_ns
    mtime_sub = os.stat(bsub_path).st_mtime_ns
    rep_b = bake_bundle_probs(
        bundle_dir,
        model_b,
        archive_store=archive_store,
        recent_bias_by_station={},
        strict_temporal=True,
        prob_cache_dir=tmp_path / "prob_cache",
    )
    assert rep_b["keys"] > 0
    assert os.stat(b5_path).st_mtime_ns == mtime_5m
    assert os.stat(bsub_path).st_mtime_ns == mtime_sub

    # 4. Verify stale model config hash is rejected
    tampered = model_a.model_copy(update={"config_json": {"bias_window_days": 99}})
    with pytest.raises(ValueError, match="Stale probability bundle"):
        load_bundle_probs(bundle_dir, tampered, verify_config_hash=True)
