"""TDD regression tests for memory hygiene in AutonomousRuntime & ParquetArchiveStore.

Verifies:
1. 120-minute historical ensemble cache TTL does NOT alter DailyBiasObservation / Fair Probability
   (including AR(1) across local midnight rollovers).
2. On refresh, the previous `_hist_ensembles_cache` stays intact until the new list succeeds,
   reuses already-loaded compact `array('d')` objects by `(station, fetched_at, ingested_at)`,
   and releases Arrow buffers off the event loop.
3. Switching model config (`bias_window_days` or `use_freshest_premarket_bias`) invalidates the cache immediately.
4. Transient archive read errors reset the TTL so the very next cycle retries immediately.
"""

from __future__ import annotations

import asyncio
from array import array
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from weather_quant.api.runtime import AutonomousRuntime
from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.clock import VirtualClock
from weather_quant.domain.models import (
    Bucket,
    EnsembleSnapshot,
    MetarObservation,
    Polarity,
    Station,
    WeatherEvent,
)
from weather_quant.probability.engine import (
    EnsembleProbabilityEngine,
    build_daily_bias_observations_from_history,
)


def _sample_station() -> Station:
    return Station(
        icao="RJTT",
        name="Tokyo Haneda Airport",
        city="Tokyo",
        country="JP",
        lat=35.5494,
        lon=139.7798,
        elevation_m=11.0,
        timezone="Asia/Tokyo",
    )


def _make_ensemble(station_icao: str, start_utc: datetime, base_temp: float = 12.0) -> EnsembleSnapshot:
    hours = [start_utc + timedelta(hours=h) for h in range(48)]
    members = [[base_temp + 0.2 * (m - 2) + (2.0 if 3 <= (h % 24) <= 7 else 0.0) for h in range(48)] for m in range(5)]
    return EnsembleSnapshot(
        event_id=f"ev-{station_icao}",
        station_icao=station_icao,
        fetched_at_utc=start_utc,
        ingested_at_utc=start_utc,
        models=["ecmwf_ifs025"],
        member_count=5,
        hourly_timestamps_utc=hours,
        member_temps_c=members,
        metadata={},
    )


class _SpyArchive:
    """In-memory spy recording cache state *during* reload and release_unused_memory calls."""

    def __init__(self, runtime_ref: list[AutonomousRuntime | None], batches: list[list[EnsembleSnapshot] | Exception]) -> None:
        self.runtime_ref = runtime_ref
        self.batches = list(batches)
        self.calls: list[dict[str, Any]] = []
        self.cache_len_during_load: list[int] = []
        self.release_calls: int = 0

    async def aread_latest_ensemble_snapshots(self, **kwargs: Any) -> list[EnsembleSnapshot]:
        self.calls.append(kwargs)
        rt = self.runtime_ref[0]
        self.cache_len_during_load.append(len(rt._hist_ensembles_cache) if rt is not None else -1)
        item = self.batches.pop(0) if self.batches else []
        if isinstance(item, Exception):
            raise item
        return list(item)

    def release_unused_memory(self) -> None:
        self.release_calls += 1


def test_hist_cache_clears_before_reload_and_respects_120m_ttl() -> None:
    async def _run() -> None:
        app = FastAPI()
        rt = AutonomousRuntime(app, hist_ensembles_refresh_minutes=120)
        t0 = datetime(2026, 12, 17, 6, 0, tzinfo=timezone.utc)
        snap1 = _make_ensemble("RJTT", t0 - timedelta(days=2), 10.0)
        snap2 = _make_ensemble("RJTT", t0 - timedelta(days=1), 11.0)
        spy = _SpyArchive([rt], [[snap1], [snap1, snap2]])
        eng = EnsembleProbabilityEngine(bias_window_days=45, use_freshest_premarket_bias=True)

        # Cold load
        res1 = await rt._load_hist_ensembles(spy, eng, t0)  # type: ignore[arg-type]
        assert len(res1) == 1
        assert isinstance(res1[0].member_temps_c[0], array)
        assert len(spy.calls) == 1
        assert spy.cache_len_during_load == [0]
        assert spy.release_calls >= 1

        # Within 120 minutes (e.g., +90m): served strictly from cache without re-reading Parquet
        res2 = await rt._load_hist_ensembles(spy, eng, t0 + timedelta(minutes=90))  # type: ignore[arg-type]
        assert res2 is res1
        assert len(spy.calls) == 1

        # At +120m: old cache stays intact during reload (no wipe before swap) and unchanged snapshot is reused
        res3 = await rt._load_hist_ensembles(spy, eng, t0 + timedelta(minutes=120))  # type: ignore[arg-type]
        assert len(res3) == 2
        assert res3[0] is res1[0]
        assert isinstance(res3[1].member_temps_c[0], array)
        assert len(spy.calls) == 2
        assert spy.cache_len_during_load == [0, 1]
        assert spy.release_calls >= 2

    asyncio.run(_run())


def test_hist_cache_invalidates_immediately_on_model_config_change() -> None:
    async def _run() -> None:
        app = FastAPI()
        rt = AutonomousRuntime(app, hist_ensembles_refresh_minutes=120)
        t0 = datetime(2026, 12, 17, 6, 0, tzinfo=timezone.utc)
        snap1 = _make_ensemble("RJTT", t0 - timedelta(days=1), 10.0)
        snap2 = _make_ensemble("RJTT", t0 - timedelta(days=1), 12.0)
        spy = _SpyArchive([rt], [[snap1], [snap2]])

        eng_a = EnsembleProbabilityEngine(bias_window_days=45, use_freshest_premarket_bias=True)
        eng_b = EnsembleProbabilityEngine(bias_window_days=45, use_freshest_premarket_bias=False)

        await rt._load_hist_ensembles(spy, eng_a, t0)  # type: ignore[arg-type]
        assert len(spy.calls) == 1
        # Even 5 minutes later, switching model flag forces an immediate reload without reusing stale-key snap1
        res_b = await rt._load_hist_ensembles(spy, eng_b, t0 + timedelta(minutes=5))  # type: ignore[arg-type]
        assert len(spy.calls) == 2
        assert spy.calls[-1]["keep"] == "earliest"
        assert list(res_b[0].member_temps_c[0]) == snap2.member_temps_c[0]

    asyncio.run(_run())


def test_hist_cache_transient_error_retries_on_next_cycle() -> None:
    async def _run() -> None:
        app = FastAPI()
        rt = AutonomousRuntime(app, hist_ensembles_refresh_minutes=120)
        t0 = datetime(2026, 12, 17, 6, 0, tzinfo=timezone.utc)
        snap_ok = _make_ensemble("RJTT", t0 - timedelta(days=1), 11.0)
        spy = _SpyArchive([rt], [OSError("transient ZSTD read"), [snap_ok]])
        eng = EnsembleProbabilityEngine(bias_window_days=45, use_freshest_premarket_bias=True)

        res_err = await rt._load_hist_ensembles(spy, eng, t0)  # type: ignore[arg-type]
        assert res_err == []
        assert rt._hist_ensembles_loaded_at is None

        # Very next minute retries immediately (does NOT wait 120 minutes!)
        res_ok = await rt._load_hist_ensembles(spy, eng, t0 + timedelta(minutes=1))  # type: ignore[arg-type]
        assert len(res_ok) == 1
        assert len(spy.calls) == 2

    asyncio.run(_run())


def test_120m_ttl_produces_bit_exact_probabilities_across_midnight_rollover() -> None:
    """Adding a brand-new today ensemble snapshot does not change bias/AR(1) for completed past days."""
    station = _sample_station()
    # Tokyo (UTC+9): local day 2026-12-17 starts at 2026-12-16T15:00Z.
    # Yesterday (2026-12-16) premarket snapshot was archived 24h earlier (2026-12-15T12:00Z).
    ens_yesterday_premarket = _make_ensemble("RJTT", datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc), 10.0)
    ens_today_fresh = _make_ensemble("RJTT", datetime(2026, 12, 16, 16, 0, tzinfo=timezone.utc), 12.0)

    # Completed routine METARs for yesterday 2026-12-16 (Tokyo local)
    metars = [
        MetarObservation(
            station_icao="RJTT",
            raw_report=f"METAR RJTT 16{h:02d}00Z 00000KT 9999 CAVOK 13/05 Q1015",
            observed_at_utc=datetime(2026, 12, 16, h, 0, tzinfo=timezone.utc),
            ingested_at_utc=datetime(2026, 12, 16, h, 5, tzinfo=timezone.utc),
            temp_c=13.0,
            whole_temp_c=13,
            is_routine=True,
        )
        for h in range(0, 12)
    ]

    now_utc = datetime(2026, 12, 16, 16, 30, tzinfo=timezone.utc)  # 01:30 Tokyo on Dec 17
    event = WeatherEvent(
        event_id="ev-rjtt-17",
        slug="highest-temperature-in-tokyo-on-december-17-2026",
        title="Highest temperature in Tokyo on December 17?",
        url="https://polymarket.com",
        station=station,
        local_date=date(2026, 12, 17),
        polarity=Polarity.HIGHEST,
        remark_tenths_enabled=False,
        unit="C",
        buckets=[
            Bucket(bucket_id="b1", market_id="m1", token_id="t1", label="12°C or below", lower_bound=None, upper_bound=12.0, unit="C", outcome_index=0),
            Bucket(bucket_id="b2", market_id="m2", token_id="t2", label="13°C", lower_bound=13.0, upper_bound=13.0, unit="C", outcome_index=1),
            Bucket(bucket_id="b3", market_id="m3", token_id="t3", label="14°C or higher", lower_bound=14.0, upper_bound=None, unit="C", outcome_index=2),
        ],
        discovered_at_utc=now_utc - timedelta(hours=12),
    )

    eng = EnsembleProbabilityEngine(
        use_freshest_premarket_bias=True,
        use_tsemos_ar1=True,
    )
    bias_without_today_hist = build_daily_bias_observations_from_history(
        station=station,
        polarity=event.polarity,
        remark_tenths_enabled=event.remark_tenths_enabled,
        ensembles=[ens_yesterday_premarket],
        metars=metars,
        before_local_date=event.local_date,
        decision_time_utc=now_utc,
        select_freshest_premarket=True,
    )
    bias_with_today_hist = build_daily_bias_observations_from_history(
        station=station,
        polarity=event.polarity,
        remark_tenths_enabled=event.remark_tenths_enabled,
        ensembles=[ens_yesterday_premarket, ens_today_fresh],
        metars=metars,
        before_local_date=event.local_date,
        decision_time_utc=now_utc,
        select_freshest_premarket=True,
    )
    assert bias_without_today_hist == bias_with_today_hist

    p1 = eng.compute_probabilities(
        station=station,
        event=event,
        ensemble=ens_today_fresh,
        recent_bias_obs=bias_without_today_hist,
        intraday_metars=[],
        clock=VirtualClock(now_utc),
    )
    p2 = eng.compute_probabilities(
        station=station,
        event=event,
        ensemble=ens_today_fresh,
        recent_bias_obs=bias_with_today_hist,
        intraday_metars=[],
        clock=VirtualClock(now_utc),
    )
    assert [b.fair_probability for b in p1.buckets] == [b.fair_probability for b in p2.buckets]


def test_parquet_archive_store_exposes_release_unused_memory(tmp_path: Path) -> None:
    store = ParquetArchiveStore(tmp_path)
    store.release_unused_memory()
