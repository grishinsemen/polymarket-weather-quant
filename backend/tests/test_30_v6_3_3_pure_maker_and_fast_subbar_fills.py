"""TDD tests for kelly-multi-strict-v6.3.3 (Pure Post-Only Maker) and sub-bar maker fills in fast replay."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import uuid
from zoneinfo import ZoneInfo

import pytest

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.discovery.stations import get_station
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    MetarObservation,
    ModelVersionRecord,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.replay.runner import run_experiment_replay
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyEngine,
    StrategyStore,
    v6_3_2_multi_kelly_strict_manifest,
    v6_3_3_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor


def _make_event(station: Station, local_day: date) -> WeatherEvent:
    return WeatherEvent(
        event_id="ev-eham-subbar",
        slug="ev-eham-subbar",
        title="Highest temperature in Amsterdam?",
        url="https://polymarket.com/event/ev-eham-subbar",
        station=station,
        local_date=local_day,
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        unit="C",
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
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=1000,
        maker_base_fee_bps=0,
        neg_risk=True,
        active=True,
        discovered_at_utc=datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc),
    )


@pytest.mark.asyncio
async def test_v6_3_3_disables_ioc_taker_and_places_passive_post_only_maker() -> None:
    """v6.3.3 must never cross spread as IOC taker even when intraday edge >= 0.14, placing Post-Only instead."""
    m632 = v6_3_2_multi_kelly_strict_manifest()
    m633 = v6_3_3_multi_kelly_strict_manifest()
    assert m632.config_json["enable_selective_taker"] is True
    assert m633.config_json["enable_selective_taker"] is False
    assert m633.is_active is False
    assert m633.config_json["high_mae_highest_stations"] == m632.config_json["high_mae_highest_stations"]

    station = get_station("CYYZ")
    assert station is not None
    local_day = date(2026, 12, 5)
    ev = _make_event(station, local_day)
    now = datetime(2026, 12, 5, 15, 15, tzinfo=timezone.utc)
    metar = MetarObservation(
        station_icao="CYYZ",
        observed_at_utc=datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc),
        ingested_at_utc=datetime(2026, 12, 5, 15, 2, tzinfo=timezone.utc),
        raw_report="METAR CYYZ 051500Z 18008KT 15SM FEW030 06/03 A3006",
        temp_c=6.0,
        whole_temp_c=6,
        is_routine=True,
        has_remark_tenths=False,
    )

    async def _eval_manifest(manifest) -> tuple[list, list]:
        db = Database(":memory:")
        await db.initialize()
        try:
            clock = VirtualClock(now)
            store = StrategyStore(db)
            executor = PaperExecutor(db=db, store=store, clock=clock, strict_maker_fills=True)
            engine = StrategyEngine(db=db, executor=executor, clock=clock, manifest=manifest, store=store)
            await engine.initialize()
            executor.register_event(ev)

            # Intraday setup on non-neighbor b2: model YES=0.17 (NO=0.83), market YES mid=0.34 (bid=0.33, ask=0.35 -> NO bid=0.65, NO ask=0.67).
            # Shrunk NO (intl 0.15) = 0.85*0.83 + 0.15*0.66 = 0.8045. Taker net edge at 0.67 clears 0.11!
            probs = EventProbabilitySnapshot(
                event_id=ev.event_id,
                station_icao="CYYZ",
                local_date=local_day,
                polarity=Polarity.HIGHEST,
                model_version="emos-phys-ai-v4.6",
                computed_at_utc=now - timedelta(seconds=2),
                p10_c=5.5,
                p50_c=6.2,
                p90_c=7.8,
                buckets=[
                    BucketFairProbability(
                        event_id=ev.event_id, bucket_id="b0", label="6°C or below",
                        raw_probability=0.73, bias_corrected_probability=0.73, fair_probability=0.73,
                        is_impossible=False, model_version="emos-phys-ai-v4.6",
                    ),
                    BucketFairProbability(
                        event_id=ev.event_id, bucket_id="b1", label="7°C",
                        raw_probability=0.10, bias_corrected_probability=0.10, fair_probability=0.10,
                        is_impossible=False, model_version="emos-phys-ai-v4.6",
                    ),
                    BucketFairProbability(
                        event_id=ev.event_id, bucket_id="b2", label="8°C or higher",
                        raw_probability=0.17, bias_corrected_probability=0.17, fair_probability=0.17,
                        is_impossible=False, model_version="emos-phys-ai-v4.6",
                    ),
                ],
            )
            books = {
                "b0": OrderBookSnapshot(
                    event_id=ev.event_id, bucket_id="b0", token_id="tok-yes-0",
                    bids=[OrderLevel(price=0.55, size=100.0)], asks=[OrderLevel(price=0.57, size=100.0)],
                    best_bid=0.55, best_ask=0.57, midpoint=0.56, spread=0.02, tick_size=0.01,
                    ingested_at_utc=now - timedelta(seconds=1),
                ),
                "b1": OrderBookSnapshot(
                    event_id=ev.event_id, bucket_id="b1", token_id="tok-yes-1",
                    bids=[OrderLevel(price=0.09, size=100.0)], asks=[OrderLevel(price=0.11, size=100.0)],
                    best_bid=0.09, best_ask=0.11, midpoint=0.10, spread=0.02, tick_size=0.01,
                    ingested_at_utc=now - timedelta(seconds=1),
                ),
                "b2": OrderBookSnapshot(
                    event_id=ev.event_id, bucket_id="b2", token_id="tok-yes-2",
                    bids=[OrderLevel(price=0.33, size=100.0)], asks=[OrderLevel(price=0.35, size=100.0)],
                    best_bid=0.33, best_ask=0.35, midpoint=0.34, spread=0.02, tick_size=0.01,
                    ingested_at_utc=now - timedelta(seconds=1),
                ),
            }
            res = await engine.tick_event(ev, probs, books, latest_metar=metar)
            fills = await store.list_fills(limit=20)
            return res.placed, fills
        finally:
            await db.close()

    # v6.3.2 executes immediate IOC taker (post_only=False, fee > 0)
    placed_632, fills_632 = await _eval_manifest(m632)
    assert any(not o.post_only for o in placed_632)
    assert any(not f.is_maker and f.fee_usd > 0 for f in fills_632)

    # v6.3.3 places strictly passive Post-Only Maker (post_only=True, 0 immediate taker fills)
    placed_633, fills_633 = await _eval_manifest(m633)
    assert len(placed_633) == 1
    assert placed_633[0].post_only is True
    assert placed_633[0].outcome_side == "NO"
    assert fills_633 == []


@pytest.mark.asyncio
async def test_fast_replay_captures_subbar_post_only_maker_touch(tmp_path: Path) -> None:
    """replay_mode='fast' must retain sub-5m book extremes and fill resting Post-Only orders on real sub-bar touches."""
    station = get_station("CYYZ")
    assert station is not None
    local_day = date(2026, 12, 5)
    ev = _make_event(station, local_day)
    tz = ZoneInfo(station.timezone)

    t0 = datetime(2026, 12, 5, 15, 15, 0, tzinfo=timezone.utc)
    archive = ParquetArchiveStore(tmp_path / "archive")

    # Ensemble predicts <=6C strongly (~5.8C) so NO on b2 (>=8C) has high fair
    day_start = datetime(2026, 12, 5, 0, 0, tzinfo=tz)
    ens_hours = [(day_start + timedelta(hours=h)).astimezone(timezone.utc) for h in range(24)]
    ens = EnsembleSnapshot(
        event_id=ev.event_id,
        station_icao="CYYZ",
        fetched_at_utc=t0 - timedelta(minutes=30),
        ingested_at_utc=t0 - timedelta(minutes=30),
        models=["ecmwf_ifs025"],
        member_count=10,
        hourly_timestamps_utc=ens_hours,
        member_temps_c=[[5.7] * 24, [5.9] * 24, [6.0] * 24, [6.1] * 24, [6.2] * 24, [6.3] * 24, [6.4] * 24, [6.8] * 24, [7.1] * 24, [8.0] * 24],
    )
    archive.write_ensemble_snapshots([ens])

    # Full-day routine METARs settling at 6C (bucket b0 wins, NO on b2 wins $1.00)
    metars = [
        MetarObservation(
            station_icao="CYYZ",
            observed_at_utc=ens_hours[h],
            ingested_at_utc=ens_hours[h] + timedelta(minutes=2),
            raw_report=f"METAR CYYZ 05{ens_hours[h].hour:02d}00Z 18005KT 15SM FEW030 06/03 A3006",
            temp_c=6.0,
            whole_temp_c=6,
            is_routine=True,
            has_remark_tenths=False,
        )
        for h in range(24)
    ]
    archive.write_metar_observations(metars)

    def _book(ts: datetime, b_id: str, tok: str, bid: float, ask: float) -> OrderBookSnapshot:
        return OrderBookSnapshot(
            event_id=ev.event_id,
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

    # At t0+10s: resting Post-Only BUY NO placed on b2 around NO=0.66 (YES bid=0.33, ask=0.35 -> NO bid=0.65, ask=0.67 <= max_buy_no_price 0.70)
    # At t0+90s (INSIDE the 5m bar!): YES bid spikes transiently to 0.35 (so NO ask drops to 0.65 <= 0.66 -> crosses our resting BUY NO!)
    # At t0+280s (end of 5m bar): YES bid pulls back to 0.33 (NO ask back to 0.67 — without sub-bar extremes, fill would be missed!)
    books = [
        _book(t0 + timedelta(seconds=10), "b0", "tok-yes-0", 0.44, 0.46),
        _book(t0 + timedelta(seconds=10), "b1", "tok-yes-1", 0.20, 0.22),
        _book(t0 + timedelta(seconds=10), "b2", "tok-yes-2", 0.33, 0.35),
        _book(t0 + timedelta(seconds=90), "b0", "tok-yes-0", 0.42, 0.44),
        _book(t0 + timedelta(seconds=90), "b1", "tok-yes-1", 0.20, 0.22),
        _book(t0 + timedelta(seconds=90), "b2", "tok-yes-2", 0.35, 0.37),
        _book(t0 + timedelta(seconds=280), "b0", "tok-yes-0", 0.44, 0.46),
        _book(t0 + timedelta(seconds=280), "b1", "tok-yes-1", 0.20, 0.22),
        _book(t0 + timedelta(seconds=280), "b2", "tok-yes-2", 0.33, 0.35),
        _book(t0 + timedelta(minutes=6), "b0", "tok-yes-0", 0.44, 0.46),
        _book(t0 + timedelta(minutes=6), "b1", "tok-yes-1", 0.20, 0.22),
        _book(t0 + timedelta(minutes=6), "b2", "tok-yes-2", 0.33, 0.35),
    ]
    archive.write_orderbook_snapshots(books)

    db = Database(":memory:")
    await db.initialize()
    try:
        await db.upsert_weather_event(ev)
        from weather_quant.ml.quantile_mos import register_model_version

        test_model_ver = f"test-subbar-{uuid.uuid4().hex[:8]}"
        m_rec = ModelVersionRecord(
            model_version=test_model_ver,
            model_type="emos",
            description="test",
            feature_schema_hash="test",
            config_json={"distribution_mode": "student_t_cdf", "use_student_t_emos": True},
            is_active=False,
            created_at_utc=t0,
        )
        await register_model_version(db, m_rec, activate=False)

        res = await run_experiment_replay(
            db=db,
            archive_store=archive,
            model_version=test_model_ver,
            strategy_version="kelly-multi-strict-v6.3.3",
            dataset_start_utc=t0,
            dataset_end_utc=ens_hours[-1] + timedelta(hours=2),
            events=[ev],
            persist=False,
            replay_mode="fast",
        )
        maker_buys = [t for t in res.trade_log if t.side == "BUY" and t.is_maker]
        assert len(maker_buys) == 1
        assert maker_buys[0].outcome_side == "NO"
        assert maker_buys[0].fee_usd == 0.0
        assert res.summary.net_pnl_usd > 1.0
    finally:
        await db.close()
        for p in Path("data/cache/replay_probs").glob(f"{test_model_ver}*"):
            p.unlink(missing_ok=True)
