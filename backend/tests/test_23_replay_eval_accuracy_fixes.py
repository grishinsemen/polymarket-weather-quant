"""Regression tests for replay evaluation & metric-collection accuracy fixes."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    ClvSnapshot,
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    FillRecord,
    MetarObservation,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.replay.metrics import (
    BrainSliceMetrics,
    ReplayDiagnostics,
    compute_strategy_contour_metrics,
    evaluate_replay_gates,
    extract_market_probs,
)
from weather_quant.replay.runner import (
    execute_replay_isolated,
    run_experiment_replay,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import DEFAULT_STRATEGY_VERSION, StrategyEngine
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_event(
    event_id: str,
    local_date: date,
    *,
    center_c: int = 12,
    icao: str = "LFPB",
) -> WeatherEvent:
    station = Station(
        icao=icao,
        name="Paris-Le Bourget",
        city="Paris",
        country="FR",
        lat=48.9694,
        lon=2.4414,
        elevation_m=67.0,
        timezone="Europe/Paris",
    )
    buckets: list[Bucket] = [
        Bucket(
            bucket_id=f"{event_id}-b0",
            market_id=f"{event_id}-m0",
            token_id=f"{event_id}-tok0",
            label=f"{center_c - 5}°C or below",
            lower_bound=None,
            upper_bound=float(center_c - 5),
            unit="C",
            outcome_index=0,
        )
    ]
    for idx, deg in enumerate(range(center_c - 4, center_c + 5), start=1):
        buckets.append(
            Bucket(
                bucket_id=f"{event_id}-b{idx}",
                market_id=f"{event_id}-m{idx}",
                token_id=f"{event_id}-tok{idx}",
                label=f"{deg}°C",
                lower_bound=float(deg),
                upper_bound=float(deg),
                unit="C",
                outcome_index=idx,
            )
        )
    buckets.append(
        Bucket(
            bucket_id=f"{event_id}-b10",
            market_id=f"{event_id}-m10",
            token_id=f"{event_id}-tok10",
            label=f"{center_c + 5}°C or higher",
            lower_bound=float(center_c + 5),
            upper_bound=None,
            unit="C",
            outcome_index=10,
        )
    )
    return WeatherEvent(
        event_id=event_id,
        slug=f"highest-temp-paris-{local_date.isoformat()}",
        title=f"Highest temp in Paris {local_date.isoformat()}",
        url=f"https://polymarket.com/event/{event_id}",
        station=station,
        local_date=local_date,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=True,
        unit="C",
        buckets=buckets,
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 11, 25, 0, 0, tzinfo=timezone.utc),
    )


def _make_books_from_probs(
    event: WeatherEvent,
    probs: list[float],
    ingested_at: datetime,
    *,
    spread: float = 0.04,
    ask_size: float = 100.0,
) -> dict[str, OrderBookSnapshot]:
    books: dict[str, OrderBookSnapshot] = {}
    half = spread / 2.0
    for bucket, p in zip(event.buckets, probs):
        bid = max(0.01, round(p - half, 3))
        ask = min(0.99, round(p + half, 3))
        if ask <= bid:
            ask = min(0.99, round(bid + 0.01, 3))
        books[bucket.bucket_id] = OrderBookSnapshot(
            event_id=event.event_id,
            bucket_id=bucket.bucket_id,
            token_id=bucket.token_id,
            best_bid=bid,
            best_ask=ask,
            midpoint=round(0.5 * (bid + ask), 4),
            spread=round(ask - bid, 4),
            bids=[OrderLevel(price=bid, size=100.0)],
            asks=[OrderLevel(price=ask, size=ask_size)],
            ingested_at_utc=ingested_at,
            is_stale=False,
        )
    return books


def _make_ensemble(
    event_id: str,
    local_date: date,
    ingested_at: datetime,
    peak_c: float,
) -> EnsembleSnapshot:
    base_dt = datetime(local_date.year, local_date.month, local_date.day, 0, 0, tzinfo=timezone.utc)
    timestamps = [base_dt + timedelta(hours=h) for h in range(24)]
    trajs = [
        [
            round(
                peak_c - 3.0 + 3.0 * max(0.0, 1.0 - abs(h - 14) / 7.0) + ((m - 10) / 20.0) * 1.0,
                2,
            )
            for h in range(24)
        ]
        for m in range(20)
    ]
    return EnsembleSnapshot(
        event_id=event_id,
        station_icao="LFPB",
        fetched_at_utc=ingested_at - timedelta(minutes=1),
        ingested_at_utc=ingested_at,
        models=["ecmwf_ifs025"],
        member_count=20,
        hourly_timestamps_utc=timestamps,
        member_temps_c=trajs,
    )


def _make_routine_metar(obs_time: datetime, temp_c: float) -> MetarObservation:
    whole = int(round(temp_c))
    tenths = int(round(abs(temp_c) * 10))
    sign = "1" if temp_c < 0 else "0"
    ddhhmm = obs_time.strftime("%d%H%M")
    return MetarObservation(
        station_icao="LFPB",
        raw_report=f"METAR LFPB {ddhhmm}Z 24010KT 9999 SCT030 {whole:02d}/05 Q1016 RMK T{sign}{tenths:03d}0050",
        observed_at_utc=obs_time,
        ingested_at_utc=obs_time + timedelta(minutes=2),
        temp_c=temp_c,
        whole_temp_c=whole,
        remark_tenths_c=temp_c,
        has_remark_tenths=True,
        is_routine=True,
    )


@pytest.mark.asyncio
async def test_premarket_captures_freshest_pre_metar_snapshot_and_excludes_intraday(
    tmp_path: Path,
) -> None:
    db = Database(str(tmp_path / "fresh_premarket.db"))
    await db.initialize()
    try:
        ev_full = _make_event("evt-full-26", date(2026, 11, 26))
        ev_intraday = _make_event("evt-intra-27", date(2026, 11, 27))
        await db.upsert_weather_event(ev_full)
        await db.upsert_weather_event(ev_intraday)

        archive = ParquetArchiveStore(tmp_path / "archive_fresh")
        t_start = datetime(2026, 11, 25, 6, 0, tzinfo=timezone.utc)
        t_fresh_pre = datetime(2026, 11, 25, 22, 0, tzinfo=timezone.utc)
        t_end = datetime(2026, 11, 27, 23, 55, tzinfo=timezone.utc)

        # Stale wrong 06:00Z ensemble (5C) vs fresh accurate 22:00Z ensemble (12.1C) for ev_full
        archive.write_ensemble_snapshots(
            [
                _make_ensemble(ev_full.event_id, date(2026, 11, 26), t_start, peak_c=5.0),
                _make_ensemble(ev_full.event_id, date(2026, 11, 26), t_fresh_pre, peak_c=12.1),
                _make_ensemble(ev_intraday.event_id, date(2026, 11, 27), datetime(2026, 11, 27, 8, 0, tzinfo=timezone.utc), peak_c=12.1),
            ]
        )

        mkt_p = [0.05, 0.06, 0.08, 0.10, 0.14, 0.22, 0.14, 0.08, 0.05, 0.04, 0.04]
        archive.write_orderbook_snapshots(list(_make_books_from_probs(ev_full, mkt_p, t_start + timedelta(minutes=1)).values()))
        archive.write_orderbook_snapshots(list(_make_books_from_probs(ev_full, mkt_p, t_fresh_pre + timedelta(minutes=1)).values()))
        # Books for ev_intraday only appear AFTER local METAR on Nov 27 (08:05Z)
        archive.write_orderbook_snapshots(
            list(_make_books_from_probs(ev_intraday, mkt_p, datetime(2026, 11, 27, 8, 5, tzinfo=timezone.utc)).values())
        )

        archive.write_metar_observations(
            [
                _make_routine_metar(datetime(2026, 11, 26, 14, 0, tzinfo=timezone.utc), 12.1),
                _make_routine_metar(datetime(2026, 11, 27, 7, 30, tzinfo=timezone.utc), 10.0),
                _make_routine_metar(datetime(2026, 11, 27, 14, 0, tzinfo=timezone.utc), 12.1),
            ]
        )

        res = await run_experiment_replay(
            db=db,
            archive_store=archive,
            model_version="ensemble-3layer-v1",
            strategy_version=DEFAULT_STRATEGY_VERSION,
            dataset_start_utc=t_start,
            dataset_end_utc=t_end,
            persist=False,
        )
        diag = ReplayDiagnostics.model_validate(res.summary.diagnostics)
        # Only ev_full had a pre-METAR observation; ev_intraday must NOT leak into Premarket
        assert diag.premarket.sample_count == 1
        assert diag.premarket.market_sample_count == 1
        # Must use the 22:00Z 12.1C forecast (low log-loss), not the stale 06:00Z 5C forecast (LL >> 5)
        assert diag.premarket.model_log_loss is not None and diag.premarket.model_log_loss < 1.2
        assert diag.premarket.delta_log_loss is not None and diag.premarket.delta_log_loss > 0.0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fill_rate_counts_cancelled_unfilled_orders_in_denominator(tmp_path: Path) -> None:
    db = Database(str(tmp_path / "fill_rate.db"))
    await db.initialize()
    try:
        ev1 = _make_event("evt-filled", date(2026, 11, 26))
        ev2 = _make_event("evt-unfilled", date(2026, 11, 27))
        await db.upsert_weather_event(ev1)
        await db.upsert_weather_event(ev2)

        archive = ParquetArchiveStore(tmp_path / "archive_fill_rate")
        t0 = datetime(2026, 11, 25, 20, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 11, 26, 8, 0, tzinfo=timezone.utc)
        t2 = datetime(2026, 11, 26, 20, 0, tzinfo=timezone.utc)
        t3 = datetime(2026, 11, 27, 23, 55, tzinfo=timezone.utc)

        archive.write_ensemble_snapshots(
            [
                _make_ensemble(ev1.event_id, date(2026, 11, 26), t0, peak_c=12.1),
                _make_ensemble(ev2.event_id, date(2026, 11, 27), t2, peak_c=12.1),
            ]
        )

        # ev1 places passive BUY then ask dips so it fills
        pre_mkt = [0.05, 0.06, 0.08, 0.10, 0.14, 0.22, 0.14, 0.08, 0.05, 0.04, 0.04]
        dip_mkt = [0.05, 0.06, 0.08, 0.10, 0.15, 0.16, 0.14, 0.08, 0.09, 0.05, 0.04]
        archive.write_orderbook_snapshots(list(_make_books_from_probs(ev1, pre_mkt, t0 + timedelta(minutes=1), spread=0.04).values()))
        archive.write_orderbook_snapshots(list(_make_books_from_probs(ev1, dip_mkt, t1, spread=0.02).values()))
        # ev2 places passive BUY but ask stays high -> cancelled unfilled at close
        archive.write_orderbook_snapshots(list(_make_books_from_probs(ev2, pre_mkt, t2 + timedelta(minutes=1), spread=0.04).values()))

        archive.write_metar_observations(
            [
                _make_routine_metar(datetime(2026, 11, 26, 14, 0, tzinfo=timezone.utc), 12.1),
                _make_routine_metar(datetime(2026, 11, 27, 14, 0, tzinfo=timezone.utc), 12.1),
            ]
        )

        res = await run_experiment_replay(
            db=db,
            archive_store=archive,
            model_version="ensemble-3layer-v1",
            strategy_version=DEFAULT_STRATEGY_VERSION,
            dataset_start_utc=t0,
            dataset_end_utc=t3,
            persist=False,
        )
        assert res.order_count > res.filled_order_count >= 1
        assert res.summary.fill_rate == pytest.approx(res.filled_order_count / res.order_count, abs=1e-6)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_decision_entry_deduplicates_partial_fills_and_resolves_day1_with_prior_metars(
    tmp_path: Path,
) -> None:
    db = Database(str(tmp_path / "entry_dedup.db"))
    await db.initialize()
    try:
        ev1 = _make_event("evt-day1", date(2026, 11, 26))
        await db.upsert_weather_event(ev1)
        models = await db.list_model_versions()
        strategies = await db.list_strategy_versions()
        model_rec = next(m for m in models if m.model_version == "ensemble-3layer-v1")
        strat_rec = next(s for s in strategies if s.strategy_version == DEFAULT_STRATEGY_VERSION)

        # Start archive at 07:00 UTC (> local 00:00 + 2h in Paris), so day-1 premarket is truncated
        t_start = datetime(2026, 11, 26, 7, 0, tzinfo=timezone.utc)
        t_end = datetime(2026, 11, 26, 23, 55, tzinfo=timezone.utc)
        ens = _make_ensemble(ev1.event_id, date(2026, 11, 26), t_start, peak_c=12.1)

        # Small ask_size triggers partial fills across two consecutive snapshots on the same order_id
        pre_mkt = [0.05, 0.06, 0.08, 0.10, 0.14, 0.22, 0.14, 0.08, 0.05, 0.04, 0.04]
        dip_mkt = [0.05, 0.06, 0.08, 0.10, 0.15, 0.16, 0.14, 0.08, 0.09, 0.05, 0.04]
        books = [
            *_make_books_from_probs(ev1, pre_mkt, t_start + timedelta(minutes=1), spread=0.04).values(),
            *_make_books_from_probs(ev1, dip_mkt, t_start + timedelta(minutes=10), spread=0.02, ask_size=5.0).values(),
            *_make_books_from_probs(ev1, dip_mkt, t_start + timedelta(minutes=15), spread=0.02, ask_size=50.0).values(),
        ]
        prior_metars = [
            _make_routine_metar(datetime(2026, 11, 26, h, 0, tzinfo=timezone.utc), 7.0)
            for h in (0, 2, 4, 6)
        ]
        in_range_metars = [
            _make_routine_metar(datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc), 11.0),
            _make_routine_metar(datetime(2026, 11, 26, 14, 0, tzinfo=timezone.utc), 12.1),
            _make_routine_metar(datetime(2026, 11, 26, 16, 0, tzinfo=timezone.utc), 11.5),
        ]

        res = await execute_replay_isolated(
            model_rec=model_rec,
            strategy_rec=strat_rec,
            events=[ev1],
            books=books,
            ensembles=[ens],
            metars=in_range_metars,
            dataset_start_utc=t_start,
            dataset_end_utc=t_end,
            decision_times=None,
            strict_temporal=True,
            recent_bias_by_station=None,
            prior_metars=prior_metars,
            mos_model=None,
        )
        buy_fills = [t for t in res.trade_log if t.side == "BUY"]
        unique_order_ids = {t.order_id for t in buy_fills}
        assert len(buy_fills) >= 2
        assert len(unique_order_ids) == 1

        diag = ReplayDiagnostics.model_validate(res.summary.diagnostics)
        # Premarket still excludes truncated day 1
        assert diag.premarket.sample_count == 0
        # Decision / Entry resolves day 1 via prior_metars + in_range_metars and counts 1 unique order
        assert diag.decision_entry.sample_count == 1
        assert diag.decision_entry.market_sample_count == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_paper_executor_clv_skips_expired_horizons_on_late_book() -> None:
    clock = VirtualClock(datetime(2026, 11, 26, 8, 0, tzinfo=timezone.utc))
    db = Database(":memory:")
    await db.initialize()
    try:
        executor = PaperExecutor(db=db, clock=clock)
        engine = StrategyEngine(db=db, executor=executor, clock=clock)
        await engine.initialize()

        ev1 = _make_event("evt-clv-1", date(2026, 11, 26))
        await db.upsert_weather_event(ev1)
        b5_id = ev1.buckets[5].bucket_id
        t0 = clock.now()
        probs = EventProbabilitySnapshot(
            event_id=ev1.event_id,
            station_icao="LFPB",
            model_version="ensemble-3layer-v1",
            computed_at_utc=t0 - timedelta(minutes=1),
            buckets=[
                BucketFairProbability(
                    event_id=ev1.event_id,
                    bucket_id=b.bucket_id,
                    label=b.label,
                    fair_probability=0.70 if b.bucket_id == b5_id else 0.03,
                    model_version="ensemble-3layer-v1",
                )
                for b in ev1.buckets
            ],
            probability_sum=1.0,
        )
        fill_probs = [0.04, 0.05, 0.06, 0.08, 0.12, 0.30, 0.14, 0.08, 0.06, 0.04, 0.03]
        books0 = _make_books_from_probs(ev1, fill_probs, t0, spread=0.02)
        books0[b5_id] = books0[b5_id].model_copy(
            update={"best_bid": 0.29, "best_ask": 0.35, "midpoint": 0.32, "asks": [OrderLevel(price=0.35, size=50.0)]}
        )
        res_entry = await engine.tick_event(ev1, probs, books0)
        assert any(o.side == "BUY" for o in res_entry.placed)
        clock.advance(timedelta(minutes=2))
        books1 = _make_books_from_probs(ev1, fill_probs, clock.now(), spread=0.02)
        books1[b5_id] = books1[b5_id].model_copy(
            update={"best_bid": 0.28, "best_ask": 0.29, "midpoint": 0.285, "asks": [OrderLevel(price=0.29, size=50.0)]}
        )
        res_fill = await engine.tick_event(ev1, probs, books1)
        assert any(f.side == "BUY" for f in res_fill.fills)

        # Jump 4 hours into the future without intermediate books -> 5m, 30m, 60m must be expired & skipped
        clock.advance(timedelta(hours=4))
        t_late = clock.now()
        probs_late = probs.model_copy(update={"computed_at_utc": t_late - timedelta(minutes=1)})
        late_books = _make_books_from_probs(ev1, fill_probs, t_late, spread=0.02)
        await engine.tick_event(ev1, probs_late, late_books)

        clvs = await engine.store.list_clv()
        assert clvs == []
    finally:
        await db.close()


def test_extract_market_probs_rejects_stale_bucket_age_and_markout_gate_respects_min_sub_samples() -> None:
    t_now = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    ev = _make_event("evt-age", date(2026, 11, 26))
    mkt_p = [0.04, 0.05, 0.08, 0.12, 0.16, 0.25, 0.14, 0.07, 0.04, 0.03, 0.02]
    books = _make_books_from_probs(ev, mkt_p, t_now - timedelta(minutes=10))
    assert extract_market_probs(ev, books, reference_utc=t_now, max_book_age_seconds=3600.0) is not None

    # One stale bucket (2 hours old) must cause rejection
    b5 = ev.buckets[5].bucket_id
    books_with_stale = dict(books)
    books_with_stale[b5] = books[b5].model_copy(update={"ingested_at_utc": t_now - timedelta(hours=2)})
    assert extract_market_probs(ev, books_with_stale, reference_utc=t_now, max_book_age_seconds=3600.0) is None

    # Sample-count-aware markout gate: n=1 adverse maker (-7c) must not veto healthy n=4 taker drift (+1c)
    fills: list[FillRecord] = [
        FillRecord(
            fill_id="f-mk-1",
            order_id="o-mk-1",
            event_id=ev.event_id,
            station_icao="LFPB",
            bucket_id=b5,
            token_id=ev.buckets[5].token_id,
            side="BUY",
            fill_price=0.30,
            entry_midpoint=0.32,
            fill_shares=10.0,
            fill_usd=3.0,
            is_maker=True,
            strategy_version=DEFAULT_STRATEGY_VERSION,
            model_version="m1",
            filled_at_utc=t_now,
        )
    ]
    clvs: list[ClvSnapshot] = [
        ClvSnapshot(
            clv_id="c-mk-1",
            fill_id="f-mk-1",
            event_id=ev.event_id,
            bucket_id=b5,
            outcome_side="YES",
            entry_price=0.30,
            benchmark_midpoint=0.23,
            clv=-0.07,
            horizon_minutes=30,
            model_version="m1",
            strategy_version=DEFAULT_STRATEGY_VERSION,
            captured_at_utc=t_now + timedelta(minutes=30),
        )
    ]
    for idx in range(4):
        fid = f"f-tk-{idx}"
        fills.append(
            FillRecord(
                fill_id=fid,
                order_id=f"o-tk-{idx}",
                event_id=ev.event_id,
                station_icao="LFPB",
                bucket_id=b5,
                token_id=ev.buckets[5].token_id,
                side="BUY",
                fill_price=0.40,
                entry_midpoint=0.39,
                fill_shares=10.0,
                fill_usd=4.0,
                is_maker=False,
                strategy_version=DEFAULT_STRATEGY_VERSION,
                model_version="m1",
                filled_at_utc=t_now,
            )
        )
        clvs.append(
            ClvSnapshot(
                clv_id=f"c-tk-{idx}",
                fill_id=fid,
                event_id=ev.event_id,
                bucket_id=b5,
                outcome_side="YES",
                entry_price=0.40,
                benchmark_midpoint=0.40,
                clv=0.00,
                horizon_minutes=30,
                model_version="m1",
                strategy_version=DEFAULT_STRATEGY_VERSION,
                captured_at_utc=t_now + timedelta(minutes=30),
            )
        )

    strat = compute_strategy_contour_metrics(
        clvs=clvs,
        fills=fills,
        positions=[],
        equity_points=[(t_now, 100.0), (t_now + timedelta(hours=1), 102.0)],
        initial_bankroll=100.0,
        final_equity=102.0,
        max_drawdown_usd=0.0,
        net_return_pct=2.0,
    )
    assert strat.maker_clv_sample_count == 1
    assert strat.taker_clv_sample_count == 4

    good_brain = BrainSliceMetrics(
        label="premarket",
        sample_count=5,
        market_sample_count=5,
        delta_log_loss=0.05,
        gate_beats_market=True,
    )
    gate_strict_1 = evaluate_replay_gates(
        primary_brain=good_brain,
        strategy=strat,
        fill_rate=0.5,
        trade_count=5,
        min_sub_markout_samples=1,
    )
    assert gate_strict_1.markout_ok is False
    assert "ADVERSE_MARKOUT" in gate_strict_1.reasons

    gate_min_3 = evaluate_replay_gates(
        primary_brain=good_brain,
        strategy=strat,
        fill_rate=0.5,
        trade_count=5,
        min_sub_markout_samples=3,
    )
    assert gate_min_3.maker_markout_ok is False
    assert gate_min_3.taker_drift_ok is True
    assert gate_min_3.markout_ok is True
    assert gate_min_3.overall_pass is True
