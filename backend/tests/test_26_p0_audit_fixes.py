"""Regression tests for P0 live-audit fixes:
1) DUST_TAKER_EXIT must account for taker fee + profit_take_min_profit on PROFIT_TAKE.
2) METAR reaction path in runtime.py must pass direct_nwp_feed & station_active_dates.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from weather_quant.api.runtime import AutonomousRuntime
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    BucketFairProbability,
    EventProbabilitySnapshot,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    PositionRecord,
    Station,
    WeatherEvent,
)
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyEngine,
    StrategyStore,
    v6_3_4b_multi_kelly_strict_manifest,
)


def _make_fee_event(event_id: str = "evt-mmmx-test") -> WeatherEvent:
    station = Station(
        icao="MMMX",
        name="Mexico City Intl",
        city="Mexico City",
        country="MX",
        lat=19.436,
        lon=-99.072,
        elevation_m=2230.0,
        timezone="America/Mexico_City",
    )
    buckets = [
        Bucket(
            bucket_id=f"{event_id}-b0",
            market_id=f"{event_id}-m0",
            token_id=f"{event_id}-t0",
            no_token_id=f"{event_id}-nt0",
            label="23°C",
            lower_bound=23.0,
            upper_bound=23.0,
            unit="C",
            outcome_index=0,
        )
    ]
    return WeatherEvent(
        event_id=event_id,
        slug="highest-temperature-in-mexico-city-2026-12-16",
        title="Highest temperature in Mexico City on Dec 16",
        url="https://polymarket.com/event/mmmx",
        station=station,
        local_date=date(2026, 12, 16),
        polarity=Polarity.HIGHEST,
        unit="C",
        buckets=buckets,
        fees_enabled=True,
        fee_type="weather_fees",
        taker_base_fee_bps=0,
        maker_base_fee_bps=0,
        discovered_at_utc=datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc),
    )


class _StubExecutor:
    def __init__(self) -> None:
        self.taker_exit_calls: list[dict[str, Any]] = []
        self.cancelled: list[str] = []

    async def cancel_order(self, order_id: str) -> None:
        self.cancelled.append(order_id)

    async def execute_taker_exit(self, **kwargs: Any) -> tuple[Any, list[Any]]:
        self.taker_exit_calls.append(kwargs)
        return None, []


def test_dust_taker_profit_take_respects_taker_fee_and_min_profit(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(str(tmp_path / "dust.db"))
        await db.initialize()
        try:
            now = datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc)
            manifest = v6_3_4b_multi_kelly_strict_manifest(now)
            await db.conn.execute(
                """
                INSERT OR IGNORE INTO model_versions (
                    model_version, model_type, description, feature_schema_hash, config_json, is_active, created_at_utc
                ) VALUES ('emos-phys-ai-v4.6.2b', 'emos', 'test', 'h', '{}', 1, ?)
                """,
                (now.isoformat(),),
            )
            await db.conn.commit()
            store = StrategyStore(db)
            await store.ensure_schema()
            await store.register_strategy_version(manifest)

            executor = _StubExecutor()
            engine = StrategyEngine(
                db=db,
                store=store,
                executor=executor,  # type: ignore[arg-type]
                manifest=manifest,
                clock=VirtualClock(now),
            )
            event = _make_fee_event()
            pos = PositionRecord(
                position_id="pos-mmmx-dust",
                event_id=event.event_id,
                station_icao="MMMX",
                bucket_id=event.buckets[0].bucket_id,
                bucket_label="23°C",
                outcome_side="NO",
                shares=4.47,  # < 5.0 dust shares
                avg_entry_price=0.63,
                cost_basis_usd=2.8161,
                mark_price=0.64,
                unrealized_pnl_usd=0.0447,
                realized_pnl_usd=0.0,
                status="OPEN",
                model_version="emos-phys-ai-v4.6.2b",
                strategy_version=manifest.strategy_version,
                updated_at_utc=now,
            )

            # Case 1: YES ask=0.36 -> NO best_bid=0.64 (+1c gross, but ~2.3c weather taker fee -> net loss!)
            # Fair YES=0.34 -> Fair NO=0.66, residual = 0.66 - 0.64 = 0.02 -> PROFIT_TAKE wants to fire,
            # but dust taker exit MUST NOT fire below entry + taker_fee + profit_take_min_profit.
            prob_snap = EventProbabilitySnapshot(
                event_id=event.event_id,
                station_icao="MMMX",
                model_version="emos-phys-ai-v4.6.2b",
                computed_at_utc=now,
                buckets=[
                    BucketFairProbability(
                        event_id=event.event_id,
                        bucket_id=event.buckets[0].bucket_id,
                        label="23°C",
                        fair_probability=0.34,
                        model_version="emos-phys-ai-v4.6.2b",
                    )
                ],
                probability_sum=0.34,
            )
            yes_book_low_profit = OrderBookSnapshot(
                event_id=event.event_id,
                bucket_id=event.buckets[0].bucket_id,
                token_id=event.buckets[0].token_id,
                bids=[OrderLevel(price=0.34, size=100.0)],
                asks=[OrderLevel(price=0.36, size=100.0)],
                best_bid=0.34,
                best_ask=0.36,
                midpoint=0.35,
                spread=0.02,
                tick_size=0.01,
                ingested_at_utc=now,
            )
            await engine._manage_exit(
                event=event,
                pos=pos,
                prob=prob_snap.buckets[0],
                yes_book=yes_book_low_profit,
                metar=None,
                now=now,
                result=SimpleNamespace(signals=[], placed=[], cancelled=[], fills=[]),  # type: ignore[arg-type]
                default_mv="emos-phys-ai-v4.6.2b",
            )
            assert len(executor.taker_exit_calls) == 0

            # Case 2: YES ask=0.25 -> NO best_bid=0.75 (+12c gross, well above entry 0.63 + fee + 0.04)
            # Fair YES=0.24 -> Fair NO=0.76 -> residual=0.01 <= convergence_edge -> dust taker exit SHOULD fire!
            prob_high = BucketFairProbability(
                event_id=event.event_id,
                bucket_id=event.buckets[0].bucket_id,
                label="23°C",
                fair_probability=0.24,
                model_version="emos-phys-ai-v4.6.2b",
            )
            yes_book_high_profit = OrderBookSnapshot(
                event_id=event.event_id,
                bucket_id=event.buckets[0].bucket_id,
                token_id=event.buckets[0].token_id,
                bids=[OrderLevel(price=0.23, size=100.0)],
                asks=[OrderLevel(price=0.25, size=100.0)],
                best_bid=0.23,
                best_ask=0.25,
                midpoint=0.24,
                spread=0.02,
                tick_size=0.01,
                ingested_at_utc=now,
            )
            await engine._manage_exit(
                event=event,
                pos=pos,
                prob=prob_high,
                yes_book=yes_book_high_profit,
                metar=None,
                now=now,
                result=SimpleNamespace(signals=[], placed=[], cancelled=[], fills=[]),  # type: ignore[arg-type]
                default_mv="emos-phys-ai-v4.6.2b",
            )
            assert len(executor.taker_exit_calls) == 1
        finally:
            await db.close()

    asyncio.run(_run())


def test_metar_reaction_passes_direct_nwp_and_active_dates(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(str(tmp_path / "rt.db"))
        await db.initialize()
        try:
            now = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
            event = _make_fee_event("evt-mmmx-rt")
            await db.upsert_weather_event(event)

            fake_radar = SimpleNamespace(
                poll_metar_only=AsyncMock(return_value=({"MMMX"}, set())),
                latest_speci_alerts={},
                get_state=AsyncMock(return_value={}),
                broadcast_state=AsyncMock(),
            )
            fake_app = SimpleNamespace(
                state=SimpleNamespace(
                    db=db,
                    clock=VirtualClock(now),
                    archive_dir=str(tmp_path / "archive"),
                    telegram_bot=None,
                    mos_provider=None,
                    radar_service=fake_radar,
                )
            )
            rt = AutonomousRuntime(fake_app)  # type: ignore[arg-type]

            captured_kwargs: list[dict[str, Any]] = []

            async def _spy_ensure(ev: WeatherEvent, *args: Any, **kwargs: Any) -> None:
                captured_kwargs.append(kwargs)
                return None

            rt._ensure_event_ensemble = _spy_ensure  # type: ignore[method-assign]
            rt._warm_ensemble_cache = AsyncMock()  # type: ignore[method-assign]
            rt._load_hist_ensembles = AsyncMock(return_value=[])  # type: ignore[method-assign]
            rt._archive_new_metars = AsyncMock()  # type: ignore[method-assign]
            rt._refresh_reactive_watch_state = AsyncMock()  # type: ignore[method-assign]
            rt._get_strategy_engine = AsyncMock(
                return_value=SimpleNamespace(
                    manifest=SimpleNamespace(stale_feed_seconds=30),
                )
            )  # type: ignore[method-assign]
            rt._get_clob_stream = lambda: SimpleNamespace(get_book=lambda _tid: None)  # type: ignore[method-assign]

            await rt.run_metar_poll_once()

            assert len(captured_kwargs) == 1
            kw = captured_kwargs[0]
            assert kw.get("direct_nwp_feed") is not None
            assert kw.get("station_active_dates") == [date(2026, 12, 16)]
            assert kw.get("active_events") is not None
            assert len(kw["active_events"]) == 1
            assert kw["active_events"][0].event_id == "evt-mmmx-rt"
        finally:
            await db.close()

    asyncio.run(_run())
