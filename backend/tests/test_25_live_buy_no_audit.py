"""Tests for fast read-only Live BUY NO Edge, Exit & Station-vs-Market Audit."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from weather_quant.api.app import create_app
from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.models import (
    Bucket,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.replay.live_audit import build_live_buy_no_audit
from weather_quant.storage.database import Database


def _make_event(
    event_id: str,
    icao: str,
    city: str,
    tz_name: str,
    local_date: date,
    polarity: Polarity = Polarity.HIGHEST,
) -> WeatherEvent:
    station = Station(
        icao=icao,
        name=f"{city} Intl",
        city=city,
        country="KR" if icao == "RKSI" else "US",
        lat=37.46,
        lon=126.44,
        elevation_m=7.0,
        timezone=tz_name,
    )
    buckets = [
        Bucket(
            bucket_id=f"{event_id}-b0",
            market_id=f"{event_id}-m0",
            label="5°C or below",
            lower_bound=None,
            upper_bound=5.0,
            unit="C",
            outcome_index=0,
            token_id=f"{event_id}-t0",
            no_token_id=f"{event_id}-nt0",
        ),
        Bucket(
            bucket_id=f"{event_id}-b1",
            market_id=f"{event_id}-m1",
            label="6°C",
            lower_bound=6.0,
            upper_bound=6.0,
            unit="C",
            outcome_index=1,
            token_id=f"{event_id}-t1",
            no_token_id=f"{event_id}-nt1",
        ),
        Bucket(
            bucket_id=f"{event_id}-b2",
            market_id=f"{event_id}-m2",
            label="7°C",
            lower_bound=7.0,
            upper_bound=7.0,
            unit="C",
            outcome_index=2,
            token_id=f"{event_id}-t2",
            no_token_id=f"{event_id}-nt2",
        ),
        Bucket(
            bucket_id=f"{event_id}-b3",
            market_id=f"{event_id}-m3",
            label="8°C or higher",
            lower_bound=8.0,
            upper_bound=None,
            unit="C",
            outcome_index=3,
            token_id=f"{event_id}-t3",
            no_token_id=f"{event_id}-nt3",
        ),
    ]
    return WeatherEvent(
        event_id=event_id,
        slug=f"highest-temperature-in-{city.lower()}-{local_date.isoformat()}",
        title=f"Highest temperature in {city} on {local_date.isoformat()}",
        url=f"https://polymarket.com/event/{event_id}",
        station=station,
        local_date=local_date,
        unit="C",
        polarity=polarity,
        buckets=buckets,
        discovered_at_utc=datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc),
    )


def test_live_buy_no_audit_fast_sqlite_breakdown(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(str(tmp_path / "audit.db"))
        await db.initialize()
        archive = ParquetArchiveStore(tmp_path / "archive")
        try:
            ev_rksi = _make_event("evt-rksi-1", "RKSI", "Seoul", "Asia/Seoul", date(2026, 12, 16))
            ev_kmia = _make_event("evt-kmia-1", "KMIA", "Miami", "America/New_York", date(2026, 12, 16))
            await db.upsert_weather_event(ev_rksi)
            await db.upsert_weather_event(ev_kmia)

            mv = "emos-phys-ai-v4.6.2b"
            sv = "kelly-multi-strict-v6.3.4b"
            ts = "2026-12-16T12:00:00+00:00"

            await db.conn.execute(
                """
                INSERT OR IGNORE INTO model_versions (
                    model_version, model_type, description, feature_schema_hash, config_json, is_active, created_at_utc
                ) VALUES (?, 'emos', 'test', 'h', '{}', 1, ?)
                """,
                (mv, ts),
            )
            await db.conn.execute(
                """
                INSERT OR IGNORE INTO strategy_versions (
                    strategy_version, description, reference_bankroll, kelly_fraction,
                    max_bucket_usd, max_city_exposure_usd, intraday_cash_reserve_ratio,
                    min_edge, min_top_liquidity_usd, stale_feed_seconds,
                    cutoff_minutes_before_settlement, config_json, is_active, created_at_utc
                ) VALUES (?, 'test', 100.0, 0.2, 5.0, 8.0, 0.4, 0.05, 5.0, 30, 30, '{}', 1, ?)
                """,
                (sv, ts),
            )
            await db.conn.executemany(
                """
                INSERT INTO orders (
                    order_id, event_id, station_icao, bucket_id, token_id, side,
                    limit_price, size_shares, size_usd, post_only, phase, status,
                    model_version, strategy_version, created_at_utc, updated_at_utc, outcome_side
                ) VALUES (?, ?, ?, ?, ?, 'BUY', ?, 7.0, 5.0, 1, 'PREMARKET_ENTRY', 'FILLED', ?, ?, ?, ?, 'NO')
                """,
                [
                    ("o-1", "evt-rksi-1", "RKSI", "evt-rksi-1-b1", "evt-rksi-1-nt1", 0.70, mv, sv, ts, ts),
                    ("o-2", "evt-rksi-1", "RKSI", "evt-rksi-1-b2", "evt-rksi-1-nt2", 0.80, mv, sv, ts, ts),
                    ("o-3", "evt-kmia-1", "KMIA", "evt-kmia-1-b1", "evt-kmia-1-nt1", 0.60, mv, sv, ts, ts),
                    ("o-4", "evt-kmia-1", "KMIA", "evt-kmia-1-b2", "evt-kmia-1-nt2", 0.72, mv, sv, ts, ts),
                ],
            )

            rows = [
                ("pos-1", "evt-rksi-1", "RKSI", "evt-rksi-1-b1", "6°C", 0.0, 0.70, 5.0, 0.90, 0.0, 1.43, "CLOSED", mv, sv, ts, "NO", 0.12, 0.0),
                ("pos-2", "evt-rksi-1", "RKSI", "evt-rksi-1-b2", "7°C", 0.0, 0.80, 5.0, 1.00, 0.0, 1.25, "SETTLED", mv, sv, ts, "NO", 0.08, 0.0),
                ("pos-3", "evt-kmia-1", "KMIA", "evt-kmia-1-b1", "6°C", 0.0, 0.60, 4.0, 0.58, 0.0, -0.13, "CLOSED", mv, sv, ts, "NO", 0.10, 0.0),
                ("pos-4", "evt-kmia-1", "KMIA", "evt-kmia-1-b2", "7°C", 0.0, 0.72, 5.0, 0.00, 0.0, -5.00, "SETTLED", mv, sv, ts, "NO", 0.09, 0.0),
                ("pos-5", "evt-rksi-1", "RKSI", "evt-rksi-1-b3", "8°C or higher", 6.5, 0.76, 5.0, 0.84, 0.52, 0.0, "OPEN", mv, sv, ts, "NO", 0.07, 0.0),
            ]
            await db.conn.executemany(
                """
                INSERT INTO positions (
                    position_id, event_id, station_icao, bucket_id, bucket_label,
                    shares, avg_entry_price, cost_basis_usd, mark_price,
                    unrealized_pnl_usd, realized_pnl_usd, status,
                    model_version, strategy_version, updated_at_utc,
                    outcome_side, expected_edge, realized_edge
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

            await db.conn.executemany(
                """
                INSERT INTO fills (
                    fill_id, order_id, event_id, station_icao, bucket_id, side,
                    fill_price, fill_shares, fill_usd, fee_usd, is_maker,
                    model_version, strategy_version, filled_at_utc,
                    outcome_side, expected_edge, realized_edge, entry_midpoint
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ("f-1", "o-1", "evt-rksi-1", "RKSI", "evt-rksi-1-b1", "BUY", 0.70, 7.14, 5.0, 0.0, 1, mv, sv, ts, "NO", 0.12, 0.0, 0.70),
                    ("f-2", "o-2", "evt-rksi-1", "RKSI", "evt-rksi-1-b2", "BUY", 0.80, 6.25, 5.0, 0.0, 1, mv, sv, ts, "NO", 0.08, 0.0, 0.80),
                    ("f-3", "o-3", "evt-kmia-1", "KMIA", "evt-kmia-1-b1", "BUY", 0.60, 6.67, 4.0, 0.0, 1, mv, sv, ts, "NO", 0.10, 0.0, 0.60),
                    ("f-4", "o-4", "evt-kmia-1", "KMIA", "evt-kmia-1-b2", "BUY", 0.72, 6.94, 5.0, 0.0, 1, mv, sv, ts, "NO", 0.09, 0.0, 0.72),
                ],
            )
            await db.conn.executemany(
                """
                INSERT INTO clv_snapshots (
                    clv_id, fill_id, event_id, bucket_id, entry_price, benchmark_midpoint,
                    clv, horizon_minutes, model_version, strategy_version, captured_at_utc, outcome_side
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ("c-1", "f-1", "evt-rksi-1", "evt-rksi-1-b1", 0.70, 0.73, 0.03, 30, mv, sv, ts, "NO"),
                    ("c-2", "f-2", "evt-rksi-1", "evt-rksi-1-b2", 0.80, 0.82, 0.02, 30, mv, sv, ts, "NO"),
                    ("c-3", "f-3", "evt-kmia-1", "evt-kmia-1-b1", 0.60, 0.59, -0.01, 30, mv, sv, ts, "NO"),
                ],
            )
            await db.conn.commit()

            report = await build_live_buy_no_audit(
                db,
                archive,
                strategy_version=sv,
                model_version=mv,
                include_market_benchmark=False,
            )

            assert report.total_closed_trades == 4
            assert report.open_positions_count == 1
            assert report.trading_days >= 1
            assert report.wins == 2
            assert report.losses == 2
            assert abs(report.realized_wr - 0.5) < 1e-6
            assert abs(report.total_realized_pnl_usd - (1.43 + 1.25 - 0.13 - 5.00)) < 1e-4
            assert abs(report.total_unrealized_pnl_usd - 0.52) < 1e-4
            assert report.avg_mk_clv_30m is not None
            assert abs(report.avg_mk_clv_30m - round((0.03 + 0.02 - 0.01) / 3.0, 4)) < 1e-6

            exits_by_kind = {row.exit_kind: row for row in report.exits}
            assert exits_by_kind["TAKE_PROFIT"].trades == 1
            assert exits_by_kind["SETTLED_WIN"].trades == 1
            assert exits_by_kind["EARLY_EXIT"].trades == 1
            assert exits_by_kind["SETTLED_LOSS"].trades == 1

            bands_by_name = {row.band: row for row in report.bands}
            assert bands_by_name["65-75c"].trades == 2
            assert bands_by_name["65-75c"].wins == 1
            assert bands_by_name["65-75c"].losses == 1
            assert bands_by_name["65-75c"].avg_fair_no is not None
            assert bands_by_name["75-82c"].trades == 1
            assert bands_by_name["45-65c"].trades == 1

            segs = {row.segment: row for row in report.segments}
            assert segs["OTHER_INTL_HIGHEST"].trades == 2
            assert abs(segs["OTHER_INTL_HIGHEST"].realized_pnl_usd - 2.68) < 1e-4
            assert segs["US_HIGHEST"].trades == 2
            assert abs(segs["US_HIGHEST"].realized_pnl_usd - (-5.13)) < 1e-4

            stations = {row.station_icao: row for row in report.stations}
            assert stations["RKSI"].trades == 2
            assert stations["RKSI"].avg_mk_clv_30m is not None
            assert abs(stations["RKSI"].avg_mk_clv_30m - 0.025) < 1e-6
            assert stations["RKSI"].dll_vs_market is None
        finally:
            await db.close()

    asyncio.run(_run())


def test_live_buy_no_audit_vs_polymarket_benchmark(tmp_path: Path) -> None:
    async def _run() -> None:
        db = Database(str(tmp_path / "bench.db"))
        await db.initialize()
        archive = ParquetArchiveStore(tmp_path / "archive")
        try:
            mv = "emos-phys-ai-v4.6.2b"
            sv = "kelly-multi-strict-v6.3.4b"
            now_utc = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
            await db.conn.execute(
                """
                INSERT OR IGNORE INTO model_versions (
                    model_version, model_type, description, feature_schema_hash, config_json, is_active, created_at_utc
                ) VALUES (?, 'emos', 'test', 'h', '{}', 1, ?)
                """,
                (mv, now_utc.isoformat()),
            )
            await db.conn.execute(
                """
                INSERT OR IGNORE INTO strategy_versions (
                    strategy_version, description, reference_bankroll, kelly_fraction,
                    max_bucket_usd, max_city_exposure_usd, intraday_cash_reserve_ratio,
                    min_edge, min_top_liquidity_usd, stale_feed_seconds,
                    cutoff_minutes_before_settlement, config_json, is_active, created_at_utc
                ) VALUES (?, 'test', 100.0, 0.2, 5.0, 8.0, 0.4, 0.05, 5.0, 30, 30, '{}', 1, ?)
                """,
                (sv, now_utc.isoformat()),
            )
            for offset in range(1, 6):
                d = date(2026, 12, 17) - timedelta(days=offset)
                eid = f"evt-rksi-{d.isoformat()}"
                ev = _make_event(eid, "RKSI", "Seoul", "Asia/Seoul", d)
                await db.upsert_weather_event(ev)

                # Ground truth routine METAR max = 7.0°C (bucket b2)
                for hour in range(6, 14):
                    obs_dt = datetime(d.year, d.month, d.day, hour, 0, tzinfo=timezone.utc) - timedelta(hours=9)
                    temp_c = 7.0 if hour == 13 else 5.5
                    await db.conn.execute(
                        """
                        INSERT INTO metar_observations (
                            station_icao, raw_report, observed_at_utc, ingested_at_utc,
                            temp_c, whole_temp_c, remark_tenths_c, has_remark_tenths, is_routine
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        ("RKSI", f"METAR RKSI {hour} {temp_c}", obs_dt.isoformat(), obs_dt.isoformat(), temp_c, int(round(temp_c)), temp_c, 1, 1),
                    )

                # Premarket cutoff for Asia/Seoul (UTC+9): d 00:00 KST = (d-1) 15:00 UTC -> h1 = (d-1) 14:00 UTC
                h1_dt = datetime(d.year, d.month, d.day, 0, 0, tzinfo=timezone.utc) - timedelta(hours=10)
                pred_ts = (h1_dt - timedelta(minutes=15)).isoformat()
                pred_probs = [
                    (f"{eid}-b0", 0.05),
                    (f"{eid}-b1", 0.15),
                    (f"{eid}-b2", 0.70),
                    (f"{eid}-b3", 0.10),
                ]
                for bid, fp in pred_probs:
                    await db.conn.execute(
                        """
                        INSERT INTO predictions (
                            prediction_id, event_id, station_icao, bucket_id,
                            fair_probability, model_version, computed_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (f"pred-{bid}", eid, "RKSI", bid, fp, mv, pred_ts),
                    )

                # Also insert an intraday prediction that MUST be ignored (temporal integrity check!)
                intraday_ts = (h1_dt + timedelta(hours=6)).isoformat()
                await db.conn.execute(
                    """
                    INSERT INTO predictions (
                        prediction_id, event_id, station_icao, bucket_id,
                        fair_probability, model_version, computed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"pred-late-{eid}-b2", eid, "RKSI", f"{eid}-b2", 0.01, mv, intraday_ts),
                )

                # Archived Polymarket orderbook at h1-30m puts much less mass on 7°C (b2 = 0.25)
                ob_dt = h1_dt - timedelta(minutes=30)
                snaps = [
                    OrderBookSnapshot(
                        event_id=eid,
                        bucket_id=f"{eid}-b0",
                        token_id=f"{eid}-t0",
                        ingested_at_utc=ob_dt,
                        best_bid=0.24,
                        best_ask=0.26,
                        midpoint=0.25,
                        bids=[OrderLevel(price=0.24, size=100.0)],
                        asks=[OrderLevel(price=0.26, size=100.0)],
                    ),
                    OrderBookSnapshot(
                        event_id=eid,
                        bucket_id=f"{eid}-b1",
                        token_id=f"{eid}-t1",
                        ingested_at_utc=ob_dt,
                        best_bid=0.39,
                        best_ask=0.41,
                        midpoint=0.40,
                        bids=[OrderLevel(price=0.39, size=100.0)],
                        asks=[OrderLevel(price=0.41, size=100.0)],
                    ),
                    OrderBookSnapshot(
                        event_id=eid,
                        bucket_id=f"{eid}-b2",
                        token_id=f"{eid}-t2",
                        ingested_at_utc=ob_dt,
                        best_bid=0.24,
                        best_ask=0.26,
                        midpoint=0.25,
                        bids=[OrderLevel(price=0.24, size=100.0)],
                        asks=[OrderLevel(price=0.26, size=100.0)],
                    ),
                    OrderBookSnapshot(
                        event_id=eid,
                        bucket_id=f"{eid}-b3",
                        token_id=f"{eid}-t3",
                        ingested_at_utc=ob_dt,
                        best_bid=0.09,
                        best_ask=0.11,
                        midpoint=0.10,
                        bids=[OrderLevel(price=0.09, size=100.0)],
                        asks=[OrderLevel(price=0.11, size=100.0)],
                    ),
                ]
                archive.write_orderbook_snapshots(snaps)
            await db.conn.commit()

            report = await build_live_buy_no_audit(
                db,
                archive,
                strategy_version=sv,
                model_version=mv,
                include_market_benchmark=True,
                lookback_days=21,
                now_utc=now_utc,
            )

            assert report.include_market_benchmark is True
            assert len(report.stations) == 1
            st = report.stations[0]
            assert st.station_icao == "RKSI"
            assert st.eval_days == 5
            assert st.model_mae_c is not None and st.market_mae_c is not None
            assert st.model_mae_c < st.market_mae_c
            assert st.dll_vs_market is not None and st.dll_vs_market > 0.5
            assert st.alpha_tier == "ALPHA"
        finally:
            await db.close()

    asyncio.run(_run())


def test_live_buy_no_audit_endpoint_returns_200(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api_audit.db", archive_dir=tmp_path / "archive")
    with TestClient(app) as client:
        resp = client.get("/api/replay/live-buy-no-audit?include_market_benchmark=false")
        assert resp.status_code == 200
        payload = resp.json()
        assert "report" in payload
        assert payload["report"]["include_market_benchmark"] is False
        assert len(payload["report"]["bands"]) == 4
        assert payload["report"]["exits"] == []
