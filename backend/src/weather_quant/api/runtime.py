"""Unified 24/7 autonomous pipeline tying discovery, METAR, Parquet, CLOB, Probability/MOS, Strategy, and Telegram."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import logging
import math
import os
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from fastapi import FastAPI

from weather_quant.archive.parquet_store import ParquetArchiveStore, compact_historical_bias_snapshot
from weather_quant.clob.orderbook_ws import ClobOrderBookStream
from weather_quant.domain.clock import Clock, SystemClock, ensure_utc
from weather_quant.domain.models import EnsembleSnapshot, MetarObservation, OrderBookSnapshot, Polarity, WeatherEvent
from weather_quant.feeds.direct_nwp import DirectNwpShadowFeed, should_refresh_station_ensemble
from weather_quant.feeds.hub import ExternalMosFeedHub, apply_date_mos_anchors
from weather_quant.feeds.shadow_models import ShadowModelFeedHub
from weather_quant.feeds.weathernext import WeatherNextGeeShadowFeed, merge_wn3_shadow_payload
from weather_quant.ml.quantile_mos import load_mos_provider_for_version
from weather_quant.probability.engine import (
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    build_daily_bias_observations_from_history,
    extract_wn3_gee_extreme_c,
    get_latest_event_probability_snapshot,
    list_station_routine_metars,
    save_event_probability_snapshot,
)
from weather_quant.probability.ensemble_fetcher import EnsembleFetcherPort, OpenMeteoEnsembleFetcher
from weather_quant.replay.runner import settle_expired_events
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import StrategyEngine, StrategyStore, settlement_close_utc
from weather_quant.strategy.paper_executor import PaperExecutor

logger = logging.getLogger(__name__)


def _ensemble_covers_event_date(snap: EnsembleSnapshot, event: WeatherEvent) -> bool:
    """Return True if *snap* covers a full local day (>= 23h) on *event.local_date*."""
    from weather_quant.probability.engine import ensemble_covers_local_date

    return ensemble_covers_local_date(snap, event.local_date, event.station.timezone)


def _parse_iso_utc_safe(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    txt = raw.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _extract_intraday_lead_temp_c(meta: Mapping[str, Any] | None) -> float | None:
    if not isinstance(meta, Mapping):
        return None
    dnwp = meta.get("direct_nwp")
    if not isinstance(dnwp, Mapping):
        return None
    lead = dnwp.get("intraday_lead_0p1c")
    if not isinstance(lead, Mapping):
        return None
    raw_t = lead.get("temp_c")
    if raw_t is None:
        return None
    try:
        val = float(raw_t)
    except (TypeError, ValueError):
        return None
    return round(val, 2) if math.isfinite(val) else None


def _dnwp_entry_cycle_stamp(entry: Any) -> Any:
    if not isinstance(entry, Mapping):
        return None
    for ts_key in ("cycle_init_utc", "updated_at_utc", "update_time_utc", "generated_at_utc"):
        val = entry.get(ts_key)
        if isinstance(val, str) and val:
            return (ts_key, val)
    ts_head = tuple((entry.get("hourly_timestamps_utc") or ())[:2])
    vals_head = tuple(
        round(float(x), 3)
        for x in (entry.get("hourly_c") or ())[:6]
        if isinstance(x, (int, float)) and math.isfinite(float(x))
    )
    max_by_d = entry.get("max_c_by_date")
    min_by_d = entry.get("min_c_by_date")
    max_t = (
        tuple(
            sorted(
                (str(k), round(float(v), 3))
                for k, v in max_by_d.items()
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            )
        )
        if isinstance(max_by_d, Mapping)
        else ()
    )
    min_t = (
        tuple(
            sorted(
                (str(k), round(float(v), 3))
                for k, v in min_by_d.items()
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            )
        )
        if isinstance(min_by_d, Mapping)
        else ()
    )
    return (ts_head, vals_head, max_t, min_t)


def _compute_enrichment_core_sig(meta: Mapping[str, Any] | None) -> tuple[Any, ...]:
    """Compute cycle/value dedupe signature for shadow enrichment (ignores fetched_at_utc & 5m intraday_lead)."""
    if not isinstance(meta, Mapping):
        return (None, None, (), ())
    sh = meta.get("shadow_models")
    sh_ts = str(sh.get("fetched_at_utc")) if isinstance(sh, Mapping) and sh.get("fetched_at_utc") else None

    wn3 = meta.get("weathernext3_gee")
    if isinstance(wn3, Mapping) and wn3:
        wn3_daily = wn3.get("daily_extremes_c")
        wn3_daily_sig = (
            tuple(
                sorted(
                    (str(d_k), str(d_v.get("ingestion_time_utc") or ""), str(d_v.get("init_time_utc") or ""))
                    for d_k, d_v in wn3_daily.items()
                    if isinstance(d_v, Mapping)
                )
            )
            if isinstance(wn3_daily, Mapping)
            else ()
        )
        wn3_sig: Any = (
            str(wn3.get("collection_id") or ""),
            str(wn3.get("init_time_utc") or ""),
            str(wn3.get("ingestion_time_utc") or ""),
            wn3_daily_sig,
        )
    else:
        wn3_sig = None

    mos_s_items: list[tuple[str, tuple[tuple[str, float], ...]]] = []
    by_date = meta.get("mos_anchors_by_date")
    if isinstance(by_date, Mapping):
        for d_str in sorted(by_date.keys()):
            amap = by_date.get(d_str)
            if isinstance(amap, Mapping):
                s_pairs = tuple(
                    sorted(
                        (str(ak), round(float(av), 3))
                        for ak, av in amap.items()
                        if str(ak).startswith("mosmix_s_")
                        and isinstance(av, (int, float))
                        and math.isfinite(float(av))
                    )
                )
                if s_pairs:
                    mos_s_items.append((str(d_str), s_pairs))
    if not mos_s_items:
        top_s = tuple(
            sorted(
                (str(ak), round(float(av), 3))
                for ak, av in meta.items()
                if str(ak).startswith("mosmix_s_")
                and isinstance(av, (int, float))
                and math.isfinite(float(av))
            )
        )
        if top_s:
            mos_s_items.append(("_top", top_s))

    dnwp = meta.get("direct_nwp")
    dnwp_items: list[tuple[str, Any]] = []
    if isinstance(dnwp, Mapping):
        for dk in sorted(dnwp.keys()):
            if dk == "intraday_lead_0p1c":
                continue
            stamp = _dnwp_entry_cycle_stamp(dnwp.get(dk))
            if stamp is not None:
                dnwp_items.append((str(dk), stamp))

    return (sh_ts, wn3_sig, tuple(mos_s_items), tuple(dnwp_items))


class AutonomousRuntime:
    """Decoupled 24/7 async pipeline executing one full ingest -> model -> strategy -> alert cycle."""

    def __init__(
        self,
        app: FastAPI,
        *,
        ensemble_refresh_minutes: int = 180,
        max_ensemble_fetches_per_cycle: int = 4,
        ensemble_stagger_max_minutes: int = 30,
        enable_cycle_aware_ensemble_refresh: bool = False,
        metar_shift_threshold_c: float = 1.5,
        stale_feed_alert_seconds: int = 120,
        metar_poll_interval_seconds: int = 20,
        ws_reaction_cooldown_seconds: float = 2.0,
        hist_ensembles_refresh_minutes: int = 120,
        orderbook_archive_interval_seconds: int = 60,
        prediction_save_min_delta: float = 0.005,
        prediction_save_heartbeat_minutes: int = 60,
        intraday_lead_archive_min_interval_seconds: float = 900.0,
        direct_nwp_archive_min_interval_seconds: float = 3600.0,
        hist_reload_alert_threshold: int = 3,
        stall_watchdog_threshold_seconds: float = 180.0,
        stall_watchdog_poll_seconds: float = 30.0,
        stall_watchdog_repeat_seconds: float = 900.0,
    ) -> None:
        self.app = app
        self.ensemble_refresh_minutes = ensemble_refresh_minutes
        self.max_ensemble_fetches_per_cycle = max(1, int(max_ensemble_fetches_per_cycle))
        self.ensemble_stagger_max_minutes = max(0, int(ensemble_stagger_max_minutes))
        self.enable_cycle_aware_ensemble_refresh = bool(enable_cycle_aware_ensemble_refresh)
        self.metar_shift_threshold_c = metar_shift_threshold_c
        self.stale_feed_alert_seconds = stale_feed_alert_seconds
        self.metar_poll_interval_seconds = max(0, int(metar_poll_interval_seconds))
        self.ws_reaction_cooldown_seconds = max(0.0, float(ws_reaction_cooldown_seconds))
        self.hist_ensembles_refresh_minutes = max(1, int(hist_ensembles_refresh_minutes))
        self.orderbook_archive_interval_seconds = max(0, int(orderbook_archive_interval_seconds))
        self.prediction_save_min_delta = max(0.0, float(prediction_save_min_delta))
        self.prediction_save_heartbeat_minutes = max(1, int(prediction_save_heartbeat_minutes))
        self.intraday_lead_archive_min_interval_seconds = max(
            0.0, float(intraday_lead_archive_min_interval_seconds)
        )
        self.direct_nwp_archive_min_interval_seconds = max(
            0.0, float(direct_nwp_archive_min_interval_seconds)
        )
        self.hist_reload_alert_threshold = max(1, int(hist_reload_alert_threshold))
        self.stall_watchdog_threshold_seconds = max(0.0, float(stall_watchdog_threshold_seconds))
        self.stall_watchdog_poll_seconds = max(0.0, float(stall_watchdog_poll_seconds))
        self.stall_watchdog_repeat_seconds = max(1.0, float(stall_watchdog_repeat_seconds))
        self._task: asyncio.Task[None] | None = None
        self._metar_task: asyncio.Task[None] | None = None
        self._orderbook_archive_task: asyncio.Task[None] | None = None
        self._stall_watchdog_task: asyncio.Task[None] | None = None
        self._active_stage: str | None = None
        self._active_stage_started_mono: float | None = None
        self._active_stage_alerted_at_mono: float | None = None
        self._active_stage_was_stalled: bool = False
        self._pending_ws_event_ids: dict[str, None] = {}
        self._ws_drain_task: asyncio.Task[None] | None = None
        self._priority_waiters: int = 0
        self._priority_clear_event: asyncio.Event = asyncio.Event()
        self._priority_clear_event.set()
        self._ws_callback_attached: bool = False
        self._ensemble_cache: dict[str, EnsembleSnapshot] = {}
        self._ensemble_warmed_from_archive: bool = False
        self._hist_ensembles_cache: list[EnsembleSnapshot] = []
        self._hist_ensembles_loaded_at: datetime | None = None
        self._hist_ensembles_cache_key: tuple[int, bool] | None = None
        self._hist_ensembles_has_valid_cache: bool = False
        self._hist_ensembles_degraded: bool = False
        self._hist_ensembles_consecutive_failures: int = 0
        self._hist_ensembles_generation: int = 0
        self._hist_ensembles_max_ingested_utc: datetime | None = None
        self._station_bias_memo: dict[tuple[Any, ...], list[DailyBiasObservation]] = {}
        self._global_bias_by_polarity_cache: dict[Polarity, list[DailyBiasObservation]] = {}
        self._ensemble_cooldown_until: datetime | None = None
        self._ensemble_consecutive_429s: int = 0
        self._archived_ensemble_keys: set[tuple[str, str]] = set()
        self._archived_enrichment_sigs: dict[tuple[str, str], tuple[Any, ...]] = {}
        self._last_intraday_lead_archived: dict[str, tuple[float, datetime]] = {}
        self._last_direct_nwp_archived: dict[str, datetime] = {}
        self._last_metar_by_station: dict[str, MetarObservation] = {}
        self._archived_metar_keys: set[tuple[str, str]] = set()
        self._metar_keys_warmed_from_archive: bool = False
        self._last_saved_prob_sig: dict[tuple[str, str], tuple[tuple[tuple[str, float, bool], ...], datetime]] = {}
        self._last_wn3_ready_by_event: dict[str, bool] = {}
        self._reactive_events_by_id: dict[str, WeatherEvent] = {}
        self._watched_event_ids: set[str] = set()
        self._last_book_top: dict[str, tuple[float | None, float | None, bool]] = {}
        self._last_ws_reaction_utc: dict[str, datetime] = {}
        self._last_maintenance_date_utc: str | None = None
        self._stale_feed_since_utc: datetime | None = None
        self._cycle_lock = asyncio.Lock()

    def get_cached_ensembles(self) -> dict[str, EnsembleSnapshot]:
        """Return shallow copy of in-memory station ensemble cache."""
        return dict(self._ensemble_cache)

    @asynccontextmanager
    async def _acquire_cycle_lock(self):
        """Acquire `_cycle_lock` and always clear active stall-watchdog stage on exit."""
        async with self._cycle_lock:
            try:
                yield
            finally:
                self._set_cycle_stage(None)

    def _set_cycle_stage(self, stage: str | None) -> None:
        """Track the active cycle stage for non-invasive stall detection (zero feed interruption)."""
        now_mono = time.monotonic()
        if (
            self._active_stage_was_stalled
            and self._active_stage is not None
            and stage != self._active_stage
        ):
            elapsed = (
                max(0.0, now_mono - self._active_stage_started_mono)
                if self._active_stage_started_mono is not None
                else 0.0
            )
            logger.warning(
                "[STALL WATCHDOG] Recovered from stage=%s after %.1fs",
                self._active_stage,
                elapsed,
            )
        self._active_stage = stage
        self._active_stage_started_mono = now_mono if stage is not None else None
        self._active_stage_alerted_at_mono = None
        self._active_stage_was_stalled = False

    async def check_cycle_stall_once(self) -> dict[str, Any]:
        """Emit warning log + Telegram alert if the current cycle stage exceeds the stall threshold."""
        stage = self._active_stage
        started = self._active_stage_started_mono
        if stage is None or started is None or self.stall_watchdog_threshold_seconds <= 0.0:
            return {"stalled": False, "alerted": False, "stage": stage, "elapsed_seconds": 0.0}
        now_mono = time.monotonic()
        elapsed = max(0.0, now_mono - started)
        if elapsed < self.stall_watchdog_threshold_seconds:
            return {"stalled": False, "alerted": False, "stage": stage, "elapsed_seconds": elapsed}
        should_alert = (
            self._active_stage_alerted_at_mono is None
            or (now_mono - self._active_stage_alerted_at_mono) >= self.stall_watchdog_repeat_seconds
        )
        if not should_alert:
            return {"stalled": True, "alerted": False, "stage": stage, "elapsed_seconds": elapsed}
        self._active_stage_alerted_at_mono = now_mono
        self._active_stage_was_stalled = True
        logger.warning(
            "[STALL WATCHDOG] Cycle stuck in stage=%s for %.0fs (>= %.0fs threshold); "
            "METAR & trading wait on _cycle_lock (check VPN / AWS S3 / upstream feed)",
            stage,
            elapsed,
            self.stall_watchdog_threshold_seconds,
        )
        bot = getattr(self.app.state, "telegram_bot", None)
        if bot is not None and hasattr(bot, "notify_runtime_alert"):
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            try:
                await bot.notify_runtime_alert(
                    alert_code="CYCLE_STAGE_STALL",
                    summary=(
                        f"Cycle stuck in {stage} for {int(elapsed)}s "
                        f"(>= {int(self.stall_watchdog_threshold_seconds)}s)"
                    ),
                    detail=(
                        "METAR poll & strategy ticks are waiting on _cycle_lock. "
                        "Check VPN / AWS S3 speed or logs/backend.log."
                    ),
                    now_utc=ensure_utc(clock.now()),
                )
            except Exception:
                logger.exception("[STALL WATCHDOG] Failed sending Telegram stall alert")
        return {"stalled": True, "alerted": True, "stage": stage, "elapsed_seconds": elapsed}

    def _resolve_wn3_coverage_ready(
        self,
        event: WeatherEvent,
        now_utc: datetime,
        *,
        ensemble: EnsembleSnapshot | None = None,
    ) -> bool:
        """Return whether GEE WeatherNext 3 applied for *event* on the latest snapshot."""
        if ensemble is not None:
            return (
                extract_wn3_gee_extreme_c(
                    ensemble,
                    event.local_date,
                    event.station.timezone,
                    event.polarity,
                    decision_time_utc=now_utc,
                )
                is not None
            )
        if event.event_id in self._last_wn3_ready_by_event:
            return self._last_wn3_ready_by_event[event.event_id]
        cached_ens = self._ensemble_cache.get(event.station.icao.upper())
        if cached_ens is None:
            return False
        return (
            extract_wn3_gee_extreme_c(
                cached_ens,
                event.local_date,
                event.station.timezone,
                event.polarity,
                decision_time_utc=now_utc,
            )
            is not None
        )

    async def _load_hist_ensembles(
        self,
        archive: ParquetArchiveStore,
        prob_engine: EnsembleProbabilityEngine,
        now_utc: datetime,
    ) -> list[EnsembleSnapshot]:
        """Load compact historical ensembles for bias/AR(1) with object reuse and fail-safe retention."""
        cache_key = (int(prob_engine.bias_window_days), bool(prob_engine.use_freshest_premarket_bias))
        if (
            self._hist_ensembles_loaded_at is not None
            and self._hist_ensembles_cache_key == cache_key
            and self._hist_ensembles_has_valid_cache
            and not self._hist_ensembles_degraded
            and (now_utc - self._hist_ensembles_loaded_at) < timedelta(minutes=self.hist_ensembles_refresh_minutes)
        ):
            return self._hist_ensembles_cache

        existing_by_key: dict[tuple[str, datetime, datetime], EnsembleSnapshot] = (
            {
                (
                    s.station_icao.strip().upper(),
                    ensure_utc(s.fetched_at_utc),
                    ensure_utc(s.ingested_at_utc),
                ): s
                for s in self._hist_ensembles_cache
            }
            if self._hist_ensembles_cache_key == cache_key
            else {}
        )

        try:
            hist_reader = getattr(archive, "aread_historical_bias_ensemble_snapshots", None)
            if callable(hist_reader):
                loaded = await hist_reader(
                    start_utc=now_utc - timedelta(days=prob_engine.bias_window_days),
                    use_freshest_premarket=prob_engine.use_freshest_premarket_bias,
                    existing_by_key=existing_by_key,
                )
            else:
                raw_loaded = await archive.aread_latest_ensemble_snapshots(
                    start_utc=now_utc - timedelta(days=prob_engine.bias_window_days),
                    dedupe_by="station_day",
                    keep="latest" if prob_engine.use_freshest_premarket_bias else "earliest",
                )
                loaded = await asyncio.to_thread(
                    lambda snaps: [
                        existing_by_key.get(
                            (
                                s.station_icao.strip().upper(),
                                ensure_utc(s.fetched_at_utc),
                                ensure_utc(s.ingested_at_utc),
                            )
                        )
                        or compact_historical_bias_snapshot(s)
                        for s in snaps
                    ],
                    raw_loaded,
                )
                release_fn = getattr(archive, "release_unused_memory", None)
                if callable(release_fn):
                    await asyncio.to_thread(release_fn)

            # Atomically replace cache reference ONLY after load succeeds
            self._hist_ensembles_cache = loaded
            self._hist_ensembles_loaded_at = now_utc
            self._hist_ensembles_cache_key = cache_key
            self._hist_ensembles_has_valid_cache = True
            self._hist_ensembles_degraded = False
            self._hist_ensembles_consecutive_failures = 0
            self._hist_ensembles_generation += 1
            self._hist_ensembles_max_ingested_utc = max(
                (ensure_utc(s.ingested_at_utc) for s in loaded),
                default=None,
            )
            self._station_bias_memo.clear()
        except Exception as exc:
            self._hist_ensembles_consecutive_failures += 1
            has_compatible_cache = (
                self._hist_ensembles_has_valid_cache
                and self._hist_ensembles_cache_key == cache_key
            )
            if has_compatible_cache:
                # Keep previous valid cache intact; reset TTL so next cycle retries
                self._hist_ensembles_loaded_at = None
                self._hist_ensembles_degraded = False
                logger.exception(
                    "Historical ensemble cache reload failed (#%d); retaining previous %d snapshot(s) for %s",
                    self._hist_ensembles_consecutive_failures,
                    len(self._hist_ensembles_cache),
                    cache_key,
                )
            else:
                # No usable cache for current cache_key: continue archiving but safely skip trading
                self._hist_ensembles_cache = []
                self._hist_ensembles_loaded_at = None
                self._hist_ensembles_cache_key = None
                self._hist_ensembles_has_valid_cache = False
                self._hist_ensembles_degraded = True
                self._hist_ensembles_max_ingested_utc = None
                self._station_bias_memo.clear()
                logger.exception(
                    "Historical ensemble cache load failed (#%d) with no usable cache for %s; skipping trading while archiving continues",
                    self._hist_ensembles_consecutive_failures,
                    cache_key,
                )

            if self._hist_ensembles_consecutive_failures >= self.hist_reload_alert_threshold:
                bot = getattr(self.app.state, "telegram_bot", None)
                alert_fn = getattr(bot, "notify_runtime_alert", None)
                if callable(alert_fn):
                    try:
                        await alert_fn(
                            alert_code="HIST_CACHE_RELOAD_FAILED",
                            summary=(
                                f"Historical ensemble cache load failed {self._hist_ensembles_consecutive_failures} "
                                f"consecutive time(s) (degraded={self._hist_ensembles_degraded}, "
                                f"retained={len(self._hist_ensembles_cache)})."
                            ),
                            detail=f"{type(exc).__name__}: {exc}",
                            now_utc=now_utc,
                        )
                    except Exception:
                        logger.exception("Failed sending HIST_CACHE_RELOAD_FAILED alert")

        return self._hist_ensembles_cache

    def _get_archive_store(self) -> ParquetArchiveStore:
        store = getattr(self.app.state, "parquet_archive", None)
        if store is None:
            db: Database = self.app.state.db
            if db.db_path == ":memory:":
                base_dir: str | Path = tempfile.mkdtemp(prefix="weather_quant_archive_")
            else:
                base_dir = getattr(self.app.state, "archive_dir", "data/archive")
            store = ParquetArchiveStore(base_dir=base_dir)
            self.app.state.parquet_archive = store
        return store

    def _get_clob_stream(self) -> ClobOrderBookStream:
        stream = getattr(self.app.state, "clob_stream", None)
        if stream is None:
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            stream = ClobOrderBookStream(clock=clock)
            self.app.state.clob_stream = stream
        return stream

    def _get_ensemble_fetcher(self) -> EnsembleFetcherPort:
        fetcher = getattr(self.app.state, "ensemble_fetcher", None)
        if fetcher is None:
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            fetcher = OpenMeteoEnsembleFetcher(clock=clock)
            self.app.state.ensemble_fetcher = fetcher
        return fetcher

    def _get_probability_engine(self, model_rec: Any | None = None) -> EnsembleProbabilityEngine:
        engine = getattr(self.app.state, "probability_engine", None)
        if model_rec is not None:
            mv_key = str(getattr(model_rec, "model_version", ""))
            cached_mv = getattr(self.app.state, "_probability_engine_mv", None)
            if not isinstance(engine, EnsembleProbabilityEngine) or cached_mv != mv_key:
                engine = EnsembleProbabilityEngine.from_model_config(getattr(model_rec, "config_json", None))
                self.app.state.probability_engine = engine
                self.app.state._probability_engine_mv = mv_key
            return engine
        if not isinstance(engine, EnsembleProbabilityEngine):
            engine = EnsembleProbabilityEngine()
            self.app.state.probability_engine = engine
        return engine

    def _get_mos_feed_hub(self) -> ExternalMosFeedHub:
        hub = getattr(self.app.state, "mos_feed_hub", None)
        if not isinstance(hub, ExternalMosFeedHub):
            db: Database = self.app.state.db
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            is_live = db.db_path != ":memory:"
            # Disable live external HTTP feeds in ephemeral :memory: test runs unless explicitly injected
            hub = ExternalMosFeedHub(clock=clock, enabled=is_live, enable_mosmix_s_shadow=is_live)
            self.app.state.mos_feed_hub = hub
        return hub

    @staticmethod
    def _bias_engine_config_sig(prob_engine: EnsembleProbabilityEngine) -> tuple[Any, ...]:
        return (
            int(prob_engine.bias_window_days),
            bool(prob_engine.use_regional_nwp_weights),
            tuple(sorted((k, tuple(v)) for k, v in (prob_engine.regional_nwp_weights or {}).items())),
            bool(prob_engine.use_shadow_phys_ai),
            tuple(sorted((k, tuple(v)) for k, v in (prob_engine.regional_family_weights or {}).items())),
            tuple(sorted((k, float(v)) for k, v in (prob_engine.shadow_model_weights or {}).items())),
            bool(prob_engine.use_family_variance),
            tuple(sorted((k, tuple(v)) for k, v in (prob_engine.regional_het_var or {}).items())),
            tuple(sorted((k, tuple(v)) for k, v in (prob_engine.regional_family_het_var or {}).items())),
            bool(prob_engine.use_freshest_premarket_bias),
            bool(prob_engine.enable_phase0_drop1_cleanup),
            bool(prob_engine.enable_ncep_aigefs025_slot),
            bool(prob_engine.enable_intl_taf_anchor),
            bool(prob_engine.enable_wn3_gee_overlay),
        )

    @staticmethod
    def _completed_metars_fingerprint(
        station_icao: str,
        station_timezone: str,
        remark_tenths_enabled: bool,
        metars: Sequence[MetarObservation],
        now_utc: datetime,
    ) -> tuple[date, tuple[tuple[date, int, float, float, datetime], ...]] | None:
        try:
            tz = ZoneInfo(station_timezone)
        except Exception:
            return None
        dec_u = ensure_utc(now_utc)
        current_local_date = dec_u.astimezone(tz).date()
        target_icao = station_icao.strip().upper()
        per_day: dict[date, list[tuple[datetime, float]]] = {}
        for obs in metars:
            if not obs.is_routine or obs.raw_report.strip().upper().startswith("SPECI"):
                continue
            if obs.station_icao.strip().upper() != target_icao:
                continue
            obs_u = ensure_utc(obs.observed_at_utc)
            if obs_u >= dec_u:
                continue
            obs_day = obs_u.astimezone(tz).date()
            if obs_day >= current_local_date:
                continue
            temp_c = EnsembleProbabilityEngine.obs_settlement_temp_c(obs, remark_tenths_enabled)
            per_day.setdefault(obs_day, []).append((obs_u, temp_c))
        day_sig = tuple(
            (
                d,
                len(pts),
                max(t for _, t in pts),
                min(t for _, t in pts),
                max(u for u, _ in pts),
            )
            for d, pts in sorted(per_day.items())
        )
        return current_local_date, day_sig

    def _build_station_bias_obs_memoized(
        self,
        prob_engine: EnsembleProbabilityEngine,
        event: WeatherEvent,
        station_hist: Sequence[EnsembleSnapshot],
        metars: Sequence[MetarObservation],
        now_utc: datetime,
        *,
        cfg_sig: tuple[Any, ...] | None = None,
        metar_fp_cache: dict[tuple[str, str, bool], tuple[date, tuple[tuple[date, int, float, float, datetime], ...]] | None] | None = None,
    ) -> list[DailyBiasObservation]:
        """Compute station DailyBiasObservations with bit-exact memoization keyed by event.local_date."""
        can_memoize = (
            self._hist_ensembles_max_ingested_utc is None
            or self._hist_ensembles_max_ingested_utc < ensure_utc(now_utc)
        )
        if not can_memoize:
            return self._build_station_bias_obs(prob_engine, event, station_hist, metars, now_utc)

        icao = event.station.icao.strip().upper()
        fp_key = (icao, event.station.timezone, bool(event.remark_tenths_enabled))
        if metar_fp_cache is not None and fp_key in metar_fp_cache:
            fp = metar_fp_cache[fp_key]
        else:
            fp = self._completed_metars_fingerprint(
                icao,
                event.station.timezone,
                event.remark_tenths_enabled,
                metars,
                now_utc,
            )
            if metar_fp_cache is not None:
                metar_fp_cache[fp_key] = fp
        if fp is None:
            return self._build_station_bias_obs(prob_engine, event, station_hist, metars, now_utc)

        current_local_date, day_sig = fp
        eff_cfg = cfg_sig if cfg_sig is not None else self._bias_engine_config_sig(prob_engine)
        memo_key = (
            self._hist_ensembles_generation,
            eff_cfg,
            icao,
            event.station.timezone,
            event.polarity.value,
            bool(event.remark_tenths_enabled),
            event.local_date,  # explicit before_local_date boundary for 100% D0/D+1/D+2 0-diff
            current_local_date,
            day_sig,
        )
        cached = self._station_bias_memo.get(memo_key)
        if cached is not None:
            return cached

        result = self._build_station_bias_obs(prob_engine, event, station_hist, metars, now_utc)
        if len(self._station_bias_memo) >= 2048:
            self._station_bias_memo.clear()
        self._station_bias_memo[memo_key] = result
        return result

    def _build_cycle_bias_pools_sync(
        self,
        *,
        prob_engine: EnsembleProbabilityEngine,
        live_events: Sequence[WeatherEvent],
        hist_ensembles: Sequence[EnsembleSnapshot],
        event_metars_cache: Mapping[str, Sequence[MetarObservation]],
        now_utc: datetime,
    ) -> tuple[dict[str, list[DailyBiasObservation]], dict[Polarity, list[DailyBiasObservation]]]:
        """Worker-thread helper building per-event station bias and global bias pools off the event loop."""
        hist_by_icao: dict[str, list[EnsembleSnapshot]] = {}
        for _snap in hist_ensembles:
            hist_by_icao.setdefault(_snap.station_icao.strip().upper(), []).append(_snap)

        cfg_sig = self._bias_engine_config_sig(prob_engine)
        metar_fp_cache: dict[
            tuple[str, str, bool],
            tuple[date, tuple[tuple[date, int, float, float, datetime], ...]] | None,
        ] = {}
        station_bias_by_event: dict[str, list[DailyBiasObservation]] = {}
        global_bias_by_polarity: dict[Polarity, list[DailyBiasObservation]] = {
            Polarity.HIGHEST: [],
            Polarity.LOWEST: [],
        }
        seen_global_keys: set[tuple[str, str, str]] = set()
        for event in live_events:
            icao = event.station.icao.upper()
            s_bias = self._build_station_bias_obs_memoized(
                prob_engine,
                event,
                hist_by_icao.get(icao, ()),
                event_metars_cache.get(icao, ()),
                now_utc,
                cfg_sig=cfg_sig,
                metar_fp_cache=metar_fp_cache,
            )
            station_bias_by_event[event.event_id] = s_bias
            for b_obs in s_bias:
                gk = (icao, event.polarity.value, b_obs.local_date.isoformat())
                if gk not in seen_global_keys:
                    seen_global_keys.add(gk)
                    global_bias_by_polarity.setdefault(event.polarity, []).append(b_obs)
        return station_bias_by_event, global_bias_by_polarity

    @staticmethod
    def _build_station_bias_obs(
        prob_engine: EnsembleProbabilityEngine,
        event: WeatherEvent,
        hist_ensembles: Sequence[EnsembleSnapshot],
        metars: Sequence[MetarObservation],
        now_utc: datetime,
    ) -> list[DailyBiasObservation]:
        return build_daily_bias_observations_from_history(
            station=event.station,
            polarity=event.polarity,
            remark_tenths_enabled=event.remark_tenths_enabled,
            ensembles=hist_ensembles,
            metars=metars,
            before_local_date=event.local_date,
            window_days=prob_engine.bias_window_days,
            decision_time_utc=now_utc,
            use_regional_nwp_weights=prob_engine.use_regional_nwp_weights,
            regional_nwp_weights=prob_engine.regional_nwp_weights,
            use_shadow_phys_ai=prob_engine.use_shadow_phys_ai,
            regional_family_weights=prob_engine.regional_family_weights,
            shadow_model_weights=prob_engine.shadow_model_weights,
            use_family_variance=prob_engine.use_family_variance,
            regional_het_var=prob_engine.regional_het_var,
            regional_family_het_var=prob_engine.regional_family_het_var,
            select_freshest_premarket=prob_engine.use_freshest_premarket_bias,
            enable_phase0_drop1_cleanup=prob_engine.enable_phase0_drop1_cleanup,
            enable_ncep_aigefs025_slot=prob_engine.enable_ncep_aigefs025_slot,
            include_taf_shadow_slot=prob_engine.enable_intl_taf_anchor,
            include_wn3_gee_slot=prob_engine.enable_wn3_gee_overlay,
        )

    def _get_shadow_feed_hub(self) -> ShadowModelFeedHub:
        hub = getattr(self.app.state, "shadow_feed_hub", None)
        if not isinstance(hub, ShadowModelFeedHub):
            db: Database = self.app.state.db
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            is_live = db.db_path != ":memory:"
            hub = ShadowModelFeedHub(
                clock=clock,
                enabled=is_live,
                enable_shadow_ensembles=is_live,
                ensemble_refresh_minutes=360,
            )
            self.app.state.shadow_feed_hub = hub
        return hub

    def _get_direct_nwp_shadow_feed(self) -> DirectNwpShadowFeed:
        feed = getattr(self.app.state, "direct_nwp_shadow_feed", None)
        if not isinstance(feed, DirectNwpShadowFeed):
            db: Database = self.app.state.db
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            is_live = db.db_path != ":memory:"
            feed = DirectNwpShadowFeed(
                clock=clock,
                enabled=is_live,
                enable_c2_extremes_shadow=is_live,
                enable_c3_regional_shadow=is_live,
            )
            self.app.state.direct_nwp_shadow_feed = feed
        return feed

    def _get_weathernext_gee_feed(self, *, enable_overlay: bool = False) -> WeatherNextGeeShadowFeed:
        feed = getattr(self.app.state, "weathernext_gee_feed", None)
        db: Database = self.app.state.db
        is_live = db.db_path != ":memory:" and "PYTEST_CURRENT_TEST" not in os.environ
        env_enabled = os.getenv("WEATHER_QUANT_WN3_GEE_ENABLED", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        should_enable = bool(is_live and (enable_overlay or env_enabled))
        if not isinstance(feed, WeatherNextGeeShadowFeed):
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            feed = WeatherNextGeeShadowFeed(
                clock=clock,
                enabled=should_enable,
            )
            self.app.state.weathernext_gee_feed = feed
        elif should_enable and not feed.enabled:
            feed.enabled = True
        return feed

    async def _get_strategy_engine(self) -> StrategyEngine:
        engine: StrategyEngine | None = getattr(self.app.state, "strategy_engine", None)
        if engine is None:
            db: Database = self.app.state.db
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            store: StrategyStore = getattr(self.app.state, "strategy_store", None) or StrategyStore(db)
            self.app.state.strategy_store = store
            executor = getattr(self.app.state, "paper_executor", None) or PaperExecutor(
                db=db, clock=clock, store=store
            )
            self.app.state.paper_executor = executor
            engine = StrategyEngine(db=db, executor=executor, clock=clock, store=store)
            self.app.state.strategy_engine = engine
        if not getattr(self.app.state, "_strategy_initialized", False):
            await engine.initialize()
            self.app.state._strategy_initialized = True
        if isinstance(engine.executor, PaperExecutor):
            engine.executor.strict_maker_fills = engine.params.strict_maker_fills
            engine.executor.stale_feed_seconds = (
                float(engine.manifest.stale_feed_seconds)
                if engine.params.enforce_fresh_executor_books
                else None
            )
        return engine

    async def _warm_metar_keys(
        self,
        archive: ParquetArchiveStore,
        now_utc: datetime,
    ) -> None:
        if self._metar_keys_warmed_from_archive:
            return
        self._metar_keys_warmed_from_archive = True
        try:
            recent = await archive.aread_metar_observations(
                start_utc=now_utc - timedelta(days=7),
            )
            for obs in recent:
                if obs.is_routine:
                    self._archived_metar_keys.add(
                        (obs.station_icao.strip().upper(), ensure_utc(obs.observed_at_utc).isoformat())
                    )
        except Exception:
            logger.debug("Skipping archive METAR warmup", exc_info=True)

    async def _archive_new_metars(
        self,
        db: Database,
        latest_metars: dict[str, MetarObservation],
        archive: ParquetArchiveStore,
        bot: Any,
        now_utc: datetime,
    ) -> None:
        """Archive ALL unarchived Routine METARs from SQLite into Parquet and send shift alerts."""
        await self._warm_metar_keys(archive, now_utc)
        recent_routine = await db.list_routine_metars_since(now_utc - timedelta(hours=48))
        candidates = list(recent_routine)
        if not candidates:
            candidates = list(latest_metars.values())

        fresh: list[MetarObservation] = []
        for obs in candidates:
            if not obs.is_routine or obs.raw_report.strip().upper().startswith("SPECI"):
                continue
            icao = obs.station_icao.strip().upper()
            key = (icao, ensure_utc(obs.observed_at_utc).isoformat())
            if key not in self._archived_metar_keys:
                self._archived_metar_keys.add(key)
                fresh.append(obs)

        for icao, obs in latest_metars.items():
            if not obs.is_routine:
                continue
            prev_obs = self._last_metar_by_station.get(icao)
            if prev_obs is not None and abs(obs.temp_c - prev_obs.temp_c) >= self.metar_shift_threshold_c:
                if bot is not None:
                    try:
                        await bot.notify_metar_shift(prev_obs, obs)
                    except Exception:
                        logger.exception("Failed sending METAR shift alert for %s", icao)
            self._last_metar_by_station[icao] = obs
        if fresh:
            await archive.awrite_metar_observations(fresh)

    async def _warm_ensemble_cache(
        self,
        archive: ParquetArchiveStore,
        now_utc: datetime,
    ) -> None:
        if self._ensemble_warmed_from_archive:
            return
        self._ensemble_warmed_from_archive = True
        try:
            recent = await archive.aread_latest_ensemble_snapshots(
                start_utc=now_utc - timedelta(days=2),
                dedupe_by="station",
                keep="latest",
            )
            for snap in recent:
                icao = snap.station_icao.upper()
                arch_key = (icao, ensure_utc(snap.fetched_at_utc).isoformat())
                self._archived_ensemble_keys.add(arch_key)
                prev = self._ensemble_cache.get(icao)
                if prev is None or (
                    ensure_utc(snap.fetched_at_utc),
                    ensure_utc(snap.ingested_at_utc),
                ) > (
                    ensure_utc(prev.fetched_at_utc),
                    ensure_utc(prev.ingested_at_utc),
                ):
                    self._ensemble_cache[icao] = snap
                    warm_sig = _compute_enrichment_core_sig(snap.metadata)
                    self._archived_enrichment_sigs[arch_key] = warm_sig
                    if warm_sig[3]:
                        self._last_direct_nwp_archived[icao] = ensure_utc(snap.ingested_at_utc)
                    lead_t = _extract_intraday_lead_temp_c(snap.metadata)
                    if lead_t is not None:
                        self._last_intraday_lead_archived[icao] = (
                            lead_t,
                            ensure_utc(snap.ingested_at_utc),
                        )
        except Exception:
            logger.debug("Skipping archive ensemble warmup", exc_info=True)

    def _station_refresh_interval(self, icao: str) -> timedelta:
        stagger_cap = min(self.ensemble_stagger_max_minutes, max(0, self.ensemble_refresh_minutes // 4))
        if stagger_cap <= 0:
            return timedelta(minutes=self.ensemble_refresh_minutes)
        digest = hashlib.sha256(icao.strip().upper().encode("ascii", errors="ignore")).digest()
        offset_min = digest[0] % (stagger_cap + 1)
        return timedelta(minutes=self.ensemble_refresh_minutes + offset_min)

    def _is_station_ensemble_due(
        self,
        event: WeatherEvent,
        cached: EnsembleSnapshot,
        now_utc: datetime,
        active_events: list[WeatherEvent],
    ) -> bool:
        if not _ensemble_covers_event_date(cached, event):
            return True
        if not self.enable_cycle_aware_ensemble_refresh or self.ensemble_refresh_minutes < 45:
            age = ensure_utc(now_utc) - ensure_utc(cached.fetched_at_utc)
            return age >= self._station_refresh_interval(event.station.icao)
        return should_refresh_station_ensemble(
            station=event.station,
            last_fetched_utc=cached.fetched_at_utc,
            now_utc=now_utc,
            active_events=active_events,
            far_premarket_ttl_minutes=float(self.ensemble_refresh_minutes),
        )

    def _select_due_ensemble_stations(
        self,
        active_events: list[WeatherEvent],
        now_utc: datetime,
    ) -> set[str]:
        """Select up to ``max_ensemble_fetches_per_cycle`` stalest stations needing refresh."""
        candidates: dict[str, datetime | None] = {}
        for event in active_events:
            icao = event.station.icao.upper()
            if icao in candidates:
                continue
            cached = self._ensemble_cache.get(icao)
            if cached is None:
                candidates[icao] = None
                continue
            if self._is_station_ensemble_due(event, cached, now_utc, active_events):
                candidates[icao] = ensure_utc(cached.fetched_at_utc)
        if not candidates:
            return set()
        # Missing cache first, then oldest fetched_at_utc, then deterministic ICAO tie-breaker
        ordered = sorted(
            candidates.items(),
            key=lambda kv: (kv[1] is not None, kv[1] or datetime.min.replace(tzinfo=timezone.utc), kv[0]),
        )
        return {icao for icao, _ in ordered[: self.max_ensemble_fetches_per_cycle]}

    async def _maybe_save_prob_snapshot(
        self,
        db: Database,
        prob_snap: Any,
        now_utc: datetime,
    ) -> bool:
        """Persist EventProbabilitySnapshot only on material drift, impossibility flip, or heartbeat."""
        prob_sig = tuple(
            (b.bucket_id, float(b.fair_probability), bool(b.is_impossible))
            for b in prob_snap.buckets
        )
        sig_key = (prob_snap.event_id, prob_snap.model_version)
        prev_saved = self._last_saved_prob_sig.get(sig_key)
        should_save = prev_saved is None
        if not should_save and prev_saved is not None:
            prev_sig, prev_ts = prev_saved
            if (now_utc - prev_ts) >= timedelta(minutes=self.prediction_save_heartbeat_minutes):
                should_save = True
            elif len(prev_sig) != len(prob_sig):
                should_save = True
            else:
                min_delta = self.prediction_save_min_delta
                for (p_bid, p_prob, p_imp), (c_bid, c_prob, c_imp) in zip(prev_sig, prob_sig):
                    if p_bid != c_bid or p_imp != c_imp or abs(c_prob - p_prob) >= min_delta:
                        should_save = True
                        break
        if should_save:
            await save_event_probability_snapshot(db, prob_snap)
            self._last_saved_prob_sig[sig_key] = (prob_sig, now_utc)
            return True
        return False

    async def archive_orderbooks_once(self) -> int:
        """Flush current in-memory CLOB orderbook snapshots to Parquet without blocking on _cycle_lock."""
        clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
        now_utc = ensure_utc(clock.now())
        events = list(self._reactive_events_by_id.values())
        if not events:
            db: Database = self.app.state.db
            events = [
                ev
                for ev in await db.list_weather_events(active_only=True)
                if settlement_close_utc(ev) > now_utc
            ]
        else:
            events = [ev for ev in events if settlement_close_utc(ev) > now_utc]
        if not events:
            return 0
        strategy_engine = getattr(self.app.state, "strategy_engine", None)
        stale_threshold = (
            strategy_engine.manifest.stale_feed_seconds
            if strategy_engine is not None and hasattr(strategy_engine, "manifest")
            else 30
        )
        stream = self._get_clob_stream()
        book_snapshots = [
            snap
            for event in events
            for bucket in event.buckets
            if (
                snap := stream.get_snapshot(
                    bucket.token_id,
                    now=now_utc,
                    stale_threshold_seconds=stale_threshold,
                )
            )
            is not None
        ]
        if not book_snapshots:
            return 0
        archive = self._get_archive_store()
        await archive.awrite_orderbook_snapshots(book_snapshots)
        return len(book_snapshots)

    async def _enrich_and_maybe_archive_cached(
        self,
        *,
        cached: EnsembleSnapshot,
        event: WeatherEvent,
        archive: ParquetArchiveStore,
        now_utc: datetime,
        target_dates: list[Any],
        active_events: list[WeatherEvent] | None,
        mos_hub: ExternalMosFeedHub | None,
        shadow_hub: ShadowModelFeedHub | None,
        direct_nwp_feed: DirectNwpShadowFeed | None,
        wn3_gee_feed: WeatherNextGeeShadowFeed | None,
        allow_enrichment: bool,
        archive_if_unseen: bool,
    ) -> EnsembleSnapshot:
        """Enrich cached station snapshot without touching fetched_at_utc, deduplicating archive writes by cycle."""
        icao = event.station.icao.upper()
        now_u = ensure_utc(now_utc)
        arch_key = (icao, ensure_utc(cached.fetched_at_utc).isoformat())
        prev_shadow_ts = ((cached.metadata or {}).get("shadow_models") or {}).get("fetched_at_utc")
        baseline_core_sig = self._archived_enrichment_sigs.get(arch_key)
        if baseline_core_sig is None:
            baseline_core_sig = _compute_enrichment_core_sig(cached.metadata)
            if arch_key in self._archived_ensemble_keys:
                self._archived_enrichment_sigs[arch_key] = baseline_core_sig

        event_snap = (
            cached
            if cached.event_id == event.event_id
            else cached.model_copy(update={"event_id": event.event_id})
        )
        if allow_enrichment:
            if mos_hub is not None:
                self._set_cycle_stage(f"mos_hub:{icao}")
                event_snap = await mos_hub.enrich_ensemble_for_dates(
                    event_snap,
                    event.station,
                    target_dates,
                    primary_date=event.local_date,
                )
                self._ensemble_cache[icao] = event_snap
            if shadow_hub is not None:
                self._set_cycle_stage(f"shadow_hub:{icao}")
                event_snap = await shadow_hub.enrich_ensemble(event_snap, event.station)
                self._ensemble_cache[icao] = event_snap
            if direct_nwp_feed is not None:
                self._set_cycle_stage(f"direct_nwp:{icao}")
                direct_payload = await direct_nwp_feed.get_shadow_payload(
                    event.station,
                    active_events=active_events or (),
                )
                if direct_payload:
                    merged_meta = dict(event_snap.metadata or {})
                    merged_meta["direct_nwp"] = direct_payload
                    event_snap = event_snap.model_copy(update={"metadata": merged_meta})
                    self._ensemble_cache[icao] = event_snap
            if wn3_gee_feed is not None and wn3_gee_feed.enabled:
                self._set_cycle_stage(f"wn3_gee:{icao}")
                wn3_payload = await wn3_gee_feed.get_shadow_payload(event.station)
                if wn3_payload:
                    merged_meta = dict(event_snap.metadata or {})
                    merged_meta["weathernext3_gee"] = merge_wn3_shadow_payload(
                        merged_meta.get("weathernext3_gee"),
                        wn3_payload,
                        event.station.timezone,
                        now_u,
                    )
                    event_snap = event_snap.model_copy(update={"metadata": merged_meta})
                    self._ensemble_cache[icao] = event_snap

        new_shadow_ts = ((event_snap.metadata or {}).get("shadow_models") or {}).get("fetched_at_utc")
        shadow_models_updated = new_shadow_ts is not None and new_shadow_ts != prev_shadow_ts
        if shadow_models_updated:
            event_snap = event_snap.model_copy(update={"ingested_at_utc": now_u})
            self._ensemble_cache[icao] = event_snap

        new_core_sig = _compute_enrichment_core_sig(event_snap.metadata)
        primary_sig_changed = new_core_sig[:3] != baseline_core_sig[:3]
        dnwp_sig_changed = new_core_sig[3] != baseline_core_sig[3]
        dnwp_updated_and_due = False
        if dnwp_sig_changed:
            prev_dnwp_utc = self._last_direct_nwp_archived.get(icao)
            dnwp_updated_and_due = bool(
                prev_dnwp_utc is None
                or (now_u - prev_dnwp_utc).total_seconds() >= self.direct_nwp_archive_min_interval_seconds
            )

        lead_temp_c = _extract_intraday_lead_temp_c(event_snap.metadata)
        lead_updated_and_due = False
        if lead_temp_c is not None:
            prev_lead = self._last_intraday_lead_archived.get(icao)
            if prev_lead is None:
                lead_updated_and_due = True
            else:
                prev_temp_c, prev_arch_utc = prev_lead
                temp_changed = abs(lead_temp_c - prev_temp_c) >= 0.05
                elapsed_sec = (now_u - prev_arch_utc).total_seconds()
                lead_updated_and_due = bool(
                    temp_changed and elapsed_sec >= self.intraday_lead_archive_min_interval_seconds
                )

        enrichment_changed = (
            shadow_models_updated or primary_sig_changed or dnwp_updated_and_due or lead_updated_and_due
        )
        not_yet_archived = archive_if_unseen and arch_key not in self._archived_ensemble_keys
        if not_yet_archived or enrichment_changed:
            self._archived_ensemble_keys.add(arch_key)
            self._archived_enrichment_sigs[arch_key] = new_core_sig
            if new_core_sig[3]:
                self._last_direct_nwp_archived[icao] = now_u
            if lead_temp_c is not None:
                self._last_intraday_lead_archived[icao] = (lead_temp_c, now_u)
            archive_snap = (
                event_snap
                if (not enrichment_changed or ensure_utc(event_snap.ingested_at_utc) == now_u)
                else event_snap.model_copy(update={"ingested_at_utc": now_u})
            )
            await archive.awrite_ensemble_snapshots([archive_snap])
        return event_snap

    async def _ensure_event_ensemble(
        self,
        event: WeatherEvent,
        fetcher: EnsembleFetcherPort,
        archive: ParquetArchiveStore,
        now_utc: Any,
        *,
        mos_hub: ExternalMosFeedHub | None = None,
        shadow_hub: ShadowModelFeedHub | None = None,
        direct_nwp_feed: DirectNwpShadowFeed | None = None,
        wn3_gee_feed: WeatherNextGeeShadowFeed | None = None,
        station_active_dates: list[Any] | None = None,
        active_events: list[WeatherEvent] | None = None,
        allow_network_fetch: bool = True,
        allow_enrichment: bool = True,
        inter_fetch_delay_seconds: float = 0.0,
    ) -> EnsembleSnapshot | None:
        icao = event.station.icao.upper()
        target_dates = station_active_dates or [event.local_date]
        cached = self._ensemble_cache.get(icao)
        if cached is not None:
            is_due = self._is_station_ensemble_due(
                event,
                cached,
                ensure_utc(now_utc),
                active_events if active_events is not None else [event],
            )
            if not is_due:
                event_snap = await self._enrich_and_maybe_archive_cached(
                    cached=cached,
                    event=event,
                    archive=archive,
                    now_utc=ensure_utc(now_utc),
                    target_dates=target_dates,
                    active_events=active_events,
                    mos_hub=mos_hub,
                    shadow_hub=shadow_hub,
                    direct_nwp_feed=direct_nwp_feed,
                    wn3_gee_feed=wn3_gee_feed,
                    allow_enrichment=allow_enrichment,
                    archive_if_unseen=True,
                )
                return apply_date_mos_anchors(event_snap, event.local_date)

        in_cooldown = (
            self._ensemble_cooldown_until is not None
            and ensure_utc(now_utc) < self._ensemble_cooldown_until
        )
        if not allow_network_fetch or in_cooldown:
            if cached is None:
                return None
            fallback = await self._enrich_and_maybe_archive_cached(
                cached=cached,
                event=event,
                archive=archive,
                now_utc=ensure_utc(now_utc),
                target_dates=target_dates,
                active_events=active_events,
                mos_hub=mos_hub,
                shadow_hub=shadow_hub,
                direct_nwp_feed=direct_nwp_feed,
                wn3_gee_feed=wn3_gee_feed,
                allow_enrichment=allow_enrichment,
                archive_if_unseen=False,
            )
            if not _ensemble_covers_event_date(fallback, event):
                return None
            return apply_date_mos_anchors(fallback, event.local_date)

        try:
            if inter_fetch_delay_seconds > 0.0:
                await asyncio.sleep(inter_fetch_delay_seconds)
            self._set_cycle_stage(f"fetch_ensemble:{icao}")
            snap = await fetcher.fetch_ensemble(
                station=event.station,
                event_id=event.event_id,
                local_date=None,
            )
            self._ensemble_consecutive_429s = 0
            if allow_enrichment:
                if mos_hub is not None:
                    self._set_cycle_stage(f"mos_hub:{icao}")
                    snap = await mos_hub.enrich_ensemble_for_dates(
                        snap,
                        event.station,
                        target_dates,
                        primary_date=event.local_date,
                    )
                if shadow_hub is not None:
                    self._set_cycle_stage(f"shadow_hub:{icao}")
                    snap = await shadow_hub.enrich_ensemble(snap, event.station)
                if direct_nwp_feed is not None:
                    self._set_cycle_stage(f"direct_nwp:{icao}")
                    direct_payload = await direct_nwp_feed.get_shadow_payload(
                        event.station,
                        active_events=active_events or (),
                    )
                    if direct_payload:
                        merged_meta = dict(snap.metadata or {})
                        merged_meta["direct_nwp"] = direct_payload
                        snap = snap.model_copy(update={"metadata": merged_meta})
                if wn3_gee_feed is not None and wn3_gee_feed.enabled:
                    self._set_cycle_stage(f"wn3_gee:{icao}")
                    wn3_payload = await wn3_gee_feed.get_shadow_payload(event.station)
                    if wn3_payload:
                        merged_meta = dict(snap.metadata or {})
                        prev_wn3 = (cached.metadata or {}).get("weathernext3_gee") if cached is not None else None
                        merged_meta["weathernext3_gee"] = merge_wn3_shadow_payload(
                            prev_wn3,
                            wn3_payload,
                            event.station.timezone,
                            ensure_utc(now_utc),
                        )
                        snap = snap.model_copy(update={"metadata": merged_meta})
            self._ensemble_cache[icao] = snap
            arch_key = (icao, ensure_utc(snap.fetched_at_utc).isoformat())
            self._archived_ensemble_keys.add(arch_key)
            fresh_sig = _compute_enrichment_core_sig(snap.metadata)
            self._archived_enrichment_sigs[arch_key] = fresh_sig
            if fresh_sig[3]:
                self._last_direct_nwp_archived[icao] = ensure_utc(now_utc)
            lead_t = _extract_intraday_lead_temp_c(snap.metadata)
            if lead_t is not None:
                self._last_intraday_lead_archived[icao] = (lead_t, ensure_utc(now_utc))
            await archive.awrite_ensemble_snapshots([snap])
            if not _ensemble_covers_event_date(snap, event):
                return None
            return apply_date_mos_anchors(snap, event.local_date)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                self._ensemble_consecutive_429s += 1
                backoff_sec = min(1800, 180 * (2 ** (self._ensemble_consecutive_429s - 1)))
                retry_after = exc.response.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        backoff_sec = max(backoff_sec, min(3600, int(float(retry_after))))
                    except ValueError:
                        pass
                self._ensemble_cooldown_until = ensure_utc(now_utc) + timedelta(seconds=backoff_sec)
                logger.warning(
                    "Open-Meteo rate-limited (429 #%d); cooling down for %ds and using cached ensembles",
                    self._ensemble_consecutive_429s,
                    backoff_sec,
                )
            else:
                logger.exception("Ensemble fetch failed for %s", event.event_id)
            if cached is None or not _ensemble_covers_event_date(cached, event):
                return None
            return (
                cached.model_copy(update={"event_id": event.event_id})
                if cached.event_id != event.event_id
                else cached
            )
        except Exception:
            logger.exception("Ensemble fetch failed for %s", event.event_id)
            if cached is None or not _ensemble_covers_event_date(cached, event):
                return None
            return (
                cached.model_copy(update={"event_id": event.event_id})
                if cached.event_id != event.event_id
                else cached
            )

    async def run_cycle(self) -> dict[str, int]:
        """Run one complete sync -> Parquet -> CLOB -> Probability/MOS -> Strategy -> Alert cycle."""
        self._priority_waiters += 1
        self._priority_clear_event.clear()
        try:
            return await self._run_cycle_locked()
        finally:
            self._priority_waiters = max(0, self._priority_waiters - 1)
            if self._priority_waiters == 0:
                self._priority_clear_event.set()

    async def _run_cycle_locked(self) -> dict[str, int]:
        async with self._acquire_cycle_lock():
            db: Database = self.app.state.db
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            radar = self.app.state.radar_service
            now_utc = ensure_utc(clock.now())

            # 1. Discovery + Routine METAR sync
            self._set_cycle_stage("radar_sync")
            state = await radar.sync_once()
            events = [entry.event for entry in state.stations]
            latest_metars = await db.list_latest_metar_by_station()

            archive = self._get_archive_store()
            bot = getattr(self.app.state, "telegram_bot", None)
            await self._archive_new_metars(db, latest_metars, archive, bot, now_utc)

            # 2. Register ONLY active (unexpired) events on CLOB stream, refresh cold/stale books via REST fallback
            strategy_engine = await self._get_strategy_engine()
            stale_threshold = strategy_engine.manifest.stale_feed_seconds
            stream = self._get_clob_stream()
            active_events = [e for e in events if settlement_close_utc(e) > now_utc]
            sync_active_fn = getattr(stream, "sync_active_events", None)
            if callable(sync_active_fn):
                sync_active_fn(active_events)
            else:
                stream.register_events(active_events)
            active_token_ids = [b.token_id for e in active_events for b in e.buckets]
            stale_tokens = stream.stale_token_ids(
                active_token_ids,
                now=now_utc,
                stale_threshold_seconds=stale_threshold,
            )
            if stale_tokens:
                self._set_cycle_stage("clob_resync")
                try:
                    await stream.resync_snapshots(token_ids=stale_tokens)
                except Exception:
                    logger.warning(
                        "CLOB REST /books fallback failed for %d stale token(s); continuing with WS stream",
                        len(stale_tokens),
                        exc_info=True,
                    )
                if (
                    stream.last_ws_message_at_utc is not None
                    and (now_utc - ensure_utc(stream.last_ws_message_at_utc)).total_seconds()
                    >= self.stale_feed_alert_seconds
                ):
                    stream.request_reconnect()

            still_stale = stream.stale_token_ids(
                active_token_ids,
                now=now_utc,
                stale_threshold_seconds=stale_threshold,
            )
            if still_stale:
                if self._stale_feed_since_utc is None:
                    self._stale_feed_since_utc = now_utc
                max_age = stream.max_staleness_seconds(still_stale, now=now_utc)
                tracked_dead = (now_utc - self._stale_feed_since_utc).total_seconds()
                dead_seconds = max(tracked_dead, max_age or 0.0)
                if dead_seconds >= self.stale_feed_alert_seconds:
                    stream.request_reconnect()
                    if bot is not None and hasattr(bot, "notify_stale_feed"):
                        try:
                            await bot.notify_stale_feed(
                                stale_count=len(still_stale),
                                total_count=len(active_token_ids),
                                dead_seconds=dead_seconds,
                                last_error=stream.last_error,
                                now_utc=now_utc,
                            )
                        except Exception:
                            logger.exception("Failed sending STALE_FEED alert")
            else:
                self._stale_feed_since_utc = None

            await radar.broadcast_live_tick(0.0)

            if self._orderbook_archive_task is None or self._orderbook_archive_task.done():
                book_snapshots = [
                    snap
                    for event in active_events
                    for bucket in event.buckets
                    if (
                        snap := stream.get_snapshot(
                            bucket.token_id,
                            now=now_utc,
                            stale_threshold_seconds=stale_threshold,
                        )
                    )
                    is not None
                ]
                if book_snapshots:
                    await archive.awrite_orderbook_snapshots(book_snapshots)

            # 3. Ensembles + Fair Probability (MOS when active & covered, else 3-layer baseline)
            await self._warm_ensemble_cache(archive, now_utc)
            active_model_rec = await db.get_active_model_version()
            active_mv = active_model_rec.model_version
            mos_provider = await load_mos_provider_for_version(
                db,
                active_mv,
                existing_provider=getattr(self.app.state, "mos_provider", None),
            )
            if mos_provider is not None:
                self.app.state.mos_provider = mos_provider

            fetcher = self._get_ensemble_fetcher()
            prob_engine = self._get_probability_engine(active_model_rec)
            if not prob_engine.warmstart_prewarmed:
                await asyncio.to_thread(prob_engine.prewarm_warmstart_caches)
            probs_computed = 0
            self._set_cycle_stage("hist_ensembles")
            hist_ensembles = await self._load_hist_ensembles(archive, prob_engine, now_utc)
            mos_hub = self._get_mos_feed_hub()
            shadow_hub = self._get_shadow_feed_hub()
            shadow_hub.begin_cycle()
            direct_nwp_feed = self._get_direct_nwp_shadow_feed()
            wn3_gee_feed = self._get_weathernext_gee_feed(
                enable_overlay=bool(prob_engine.enable_wn3_gee_overlay)
            )
            if (
                not self._hist_ensembles_degraded
                and wn3_gee_feed is not None
                and wn3_gee_feed.enabled
                and not wn3_gee_feed.warmed_from_archive
            ):
                seed_snaps = [*hist_ensembles, *self._ensemble_cache.values()]
                await asyncio.to_thread(
                    wn3_gee_feed.seed_daily_extremes_from_snapshots,
                    seed_snaps,
                    now_utc=now_utc,
                )

            # Build per-event station bias and cross-station hierarchical global bias pool off the event loop
            live_events = [ev for ev in events if settlement_close_utc(ev) > now_utc]
            event_metars_cache: dict[str, list[MetarObservation]] = {}
            station_bias_by_event: dict[str, list[DailyBiasObservation]] = {}
            global_bias_by_polarity: dict[Polarity, list[DailyBiasObservation]] = {
                Polarity.HIGHEST: [],
                Polarity.LOWEST: [],
            }
            if not self._hist_ensembles_degraded:
                self._set_cycle_stage("bias_pools")
                for event in live_events:
                    icao = event.station.icao.upper()
                    if icao not in event_metars_cache:
                        event_metars_cache[icao] = await list_station_routine_metars(db, icao)
                station_bias_by_event, global_bias_by_polarity = await asyncio.to_thread(
                    self._build_cycle_bias_pools_sync,
                    prob_engine=prob_engine,
                    live_events=live_events,
                    hist_ensembles=hist_ensembles,
                    event_metars_cache=event_metars_cache,
                    now_utc=now_utc,
                )
                self._global_bias_by_polarity_cache = global_bias_by_polarity

            active_dates_by_icao: dict[str, list[Any]] = {}
            for ev in live_events:
                active_dates_by_icao.setdefault(ev.station.icao.upper(), []).append(ev.local_date)

            due_ensemble_icaos = self._select_due_ensemble_stations(active_events, now_utc)
            enriched_icaos: set[str] = set()
            fetched_network_count = 0

            for event in live_events:
                ev_icao = event.station.icao.upper()
                can_fetch_here = ev_icao in due_ensemble_icaos
                can_enrich_here = ev_icao not in enriched_icaos
                delay_sec = 0.25 if (can_fetch_here and fetched_network_count > 0 and isinstance(clock, SystemClock)) else 0.0
                prev_cached = self._ensemble_cache.get(ev_icao)
                ensemble = await self._ensure_event_ensemble(
                    event,
                    fetcher,
                    archive,
                    now_utc,
                    mos_hub=mos_hub,
                    shadow_hub=shadow_hub,
                    direct_nwp_feed=direct_nwp_feed,
                    wn3_gee_feed=wn3_gee_feed,
                    station_active_dates=active_dates_by_icao.get(ev_icao),
                    active_events=active_events,
                    allow_network_fetch=can_fetch_here,
                    allow_enrichment=can_enrich_here,
                    inter_fetch_delay_seconds=delay_sec,
                )
                if can_enrich_here:
                    enriched_icaos.add(ev_icao)
                if can_fetch_here:
                    due_ensemble_icaos.discard(ev_icao)
                    if ensemble is not None and ensemble is not prev_cached:
                        fetched_network_count += 1
                if self._hist_ensembles_degraded:
                    # Archive collection continues above, but probability/trading safely skip without usable history
                    continue
                if ensemble is None:
                    continue
                intraday_metars = event_metars_cache.get(event.station.icao.upper(), [])
                recent_bias_obs = station_bias_by_event.get(event.event_id, [])
                self._set_cycle_stage(f"compute_probabilities:{event.station.icao.upper()}")
                try:
                    if mos_provider is not None and mos_provider.is_station_covered(event.station.icao):
                        prob_snap = await asyncio.to_thread(
                            mos_provider.compute_probabilities,
                            station=event.station,
                            event=event,
                            ensemble=ensemble,
                            recent_bias_obs=recent_bias_obs,
                            intraday_metars=intraday_metars,
                            clock=clock,
                        )
                    else:
                        prob_snap = await asyncio.to_thread(
                            prob_engine.compute_probabilities,
                            station=event.station,
                            event=event,
                            ensemble=ensemble,
                            recent_bias_obs=recent_bias_obs,
                            intraday_metars=intraday_metars,
                            clock=clock,
                            model_version=active_mv,
                            global_bias_obs=global_bias_by_polarity.get(event.polarity, ()),
                        )
                except (ValueError, ZoneInfoNotFoundError) as exc:
                    logger.warning(
                        "Skipping probability computation for event %s (%s %s): %s",
                        event.event_id,
                        event.station.icao,
                        event.local_date.isoformat(),
                        exc,
                    )
                    continue
                await self._maybe_save_prob_snapshot(db, prob_snap, now_utc)
                if prob_engine.enable_wn3_gee_overlay:
                    self._last_wn3_ready_by_event[event.event_id] = self._resolve_wn3_coverage_ready(
                        event, now_utc, ensemble=ensemble
                    )
                probs_computed += 1

            # 3b. Settle expired live positions whose local settlement day has closed
            settled_count = 0
            open_pos = await strategy_engine.store.list_positions(status="OPEN")
            open_rest = await strategy_engine.store.list_resting_orders()
            open_event_ids = {p.event_id for p in open_pos} | {o.event_id for o in open_rest}
            if open_event_ids:
                expired_events: list[WeatherEvent] = []
                for ev_id in sorted(open_event_ids):
                    ev_obj = await db.get_weather_event(ev_id, active_only=False)
                    if ev_obj is not None and now_utc >= settlement_close_utc(ev_obj):
                        expired_events.append(ev_obj)
                if expired_events:
                    expired_metars: list[MetarObservation] = []
                    seen_icaos: set[str] = set()
                    for ev in expired_events:
                        icao = ev.station.icao.upper()
                        if icao not in seen_icaos:
                            seen_icaos.add(icao)
                            expired_metars.extend(await list_station_routine_metars(db, icao))
                    settled_count = await settle_expired_events(
                        strategy_engine.store,
                        expired_events,
                        expired_metars,
                        now_utc,
                    )
                    if settled_count > 0:
                        logger.info("Auto-settled %d expired live position(s)", settled_count)

            # 4. Strategy cycle + PaperExecutor + Telegram signal alerts
            # Evaluate only live/future events plus any expired event that still has an open position or resting order
            # (avoids iterating over 1,400+ historical events and bloating strategy_audit_log with PRE_SETTLEMENT_CUTOFF).
            remaining_open_ids = (
                {p.event_id for p in await strategy_engine.store.list_positions(status="OPEN")}
                | {o.event_id for o in await strategy_engine.store.list_resting_orders()}
                if settled_count > 0
                else open_event_ids
            )
            active_event_ids = {ev.event_id for ev in active_events}
            strategy_events = list(active_events)
            missing_open_ids = remaining_open_ids - active_event_ids
            if missing_open_ids:
                by_id = {ev.event_id: ev for ev in events}
                for ev_id in sorted(missing_open_ids):
                    if ev_id in by_id:
                        strategy_events.append(by_id[ev_id])
            signals_count = 0
            fills_count = 0
            if self._hist_ensembles_degraded:
                logger.warning("Skipping strategy_engine.run_cycle while historical ensemble cache is unavailable")
            else:
                wn3_enabled = bool(prob_engine.enable_wn3_gee_overlay)
                wn3_ready_by_event = (
                    {
                        ev.event_id: self._resolve_wn3_coverage_ready(ev, now_utc)
                        for ev in strategy_events
                    }
                    if wn3_enabled
                    else None
                )
                self._set_cycle_stage("strategy_run_cycle")
                tick_results = await strategy_engine.run_cycle(
                    strategy_events,
                    stream,
                    latest_metars=latest_metars,
                    model_version=active_mv,
                    speci_alerts=getattr(radar, "latest_speci_alerts", None),
                    wn3_overlay_enabled=wn3_enabled,
                    wn3_coverage_ready_by_event=wn3_ready_by_event,
                )
                signals_count, fills_count = await self._dispatch_tick_alerts(tick_results, strategy_events, bot)
                await self._refresh_reactive_watch_state(strategy_events, strategy_engine)

            # 5. Once-per-UTC-day (after 01:02Z so prior-day Parquet files are >= 60m old)
            #    in-memory cache eviction, lossless compaction of completed prior Parquet days & SQLite noise hygiene
            today_str = now_utc.date().isoformat()
            if self._last_maintenance_date_utc != today_str and (now_utc.hour, now_utc.minute) >= (1, 2):
                self._last_maintenance_date_utc = today_str
                keep_event_ids = active_event_ids | remaining_open_ids
                keep_token_ids = {b.token_id for ev in strategy_events for b in ev.buckets}
                self.prune_ephemeral_caches(
                    now_utc=now_utc,
                    active_or_open_event_ids=keep_event_ids,
                    active_token_ids=keep_token_ids,
                    mos_hub=mos_hub,
                    strategy_engine=strategy_engine,
                )
                if db.db_path != ":memory:":
                    self._set_cycle_stage("parquet_compaction")
                    try:
                        report = await archive.acompact_completed_partitions(
                            before_date_utc=now_utc.date(),
                            min_age_minutes=60.0,
                            dry_run=False,
                        )
                        compacted_cnt = sum(1 for p in report.partitions if p.status == "compacted")
                        if compacted_cnt > 0:
                            logger.info(
                                "Losslessly compacted %d completed Parquet partition(s): %d -> %d files, saved %.2f MB (0 rows dropped)",
                                compacted_cnt,
                                report.total_files_before,
                                report.total_files_after,
                                report.bytes_saved / (1024 * 1024),
                            )
                    except Exception:
                        logger.warning("Daily completed-partition Parquet compaction skipped", exc_info=True)
                    try:
                        pruned = await db.prune_ephemeral_noise(now_utc=now_utc)
                        if pruned["deleted_skip_audit_rows"] or pruned["deleted_superseded_predictions"]:
                            logger.info("SQLite ephemeral hygiene pruned: %s", pruned)
                    except Exception:
                        logger.warning("Daily SQLite ephemeral hygiene skipped", exc_info=True)

            await radar.broadcast_state(await radar.get_state())
            return {
                "events_count": len(events),
                "probabilities_computed": probs_computed,
                "signals_count": signals_count,
                "fills_count": fills_count,
            }

    def prune_ephemeral_caches(
        self,
        *,
        now_utc: datetime,
        active_or_open_event_ids: set[str],
        active_token_ids: set[str],
        mos_hub: ExternalMosFeedHub | None = None,
        strategy_engine: StrategyEngine | None = None,
    ) -> dict[str, int]:
        """Evict expired/inactive keys across runtime, ExternalMosFeedHub, and StrategyEngine RAM caches."""
        ref_u = ensure_utc(now_utc)
        ens_cutoff = ref_u - timedelta(days=3)
        metar_cutoff = ref_u - timedelta(days=8)
        prob_cutoff = ref_u - timedelta(days=2)
        ws_cutoff = ref_u - timedelta(days=1)

        stale_ens_keys = [
            k
            for k in self._archived_ensemble_keys
            if (dt := _parse_iso_utc_safe(k[1])) is not None and dt < ens_cutoff
        ]
        for k in stale_ens_keys:
            self._archived_ensemble_keys.discard(k)
            self._archived_enrichment_sigs.pop(k, None)

        orphan_sig_keys = [
            k
            for k in self._archived_enrichment_sigs
            if k not in self._archived_ensemble_keys
            and (dt := _parse_iso_utc_safe(k[1])) is not None
            and dt < ens_cutoff
        ]
        for k in orphan_sig_keys:
            self._archived_enrichment_sigs.pop(k, None)

        stale_metar_keys = [
            k
            for k in self._archived_metar_keys
            if (dt := _parse_iso_utc_safe(k[1])) is not None and dt < metar_cutoff
        ]
        for k in stale_metar_keys:
            self._archived_metar_keys.discard(k)

        stale_prob_keys = [
            k
            for k, (_, saved_ts) in self._last_saved_prob_sig.items()
            if k[0] not in active_or_open_event_ids and ensure_utc(saved_ts) < prob_cutoff
        ]
        for k in stale_prob_keys:
            self._last_saved_prob_sig.pop(k, None)

        stale_book_tokens = [tok for tok in self._last_book_top if tok not in active_token_ids]
        for tok in stale_book_tokens:
            self._last_book_top.pop(tok, None)

        stale_ws_events = [
            ev_id
            for ev_id, ts in self._last_ws_reaction_utc.items()
            if ev_id not in active_or_open_event_ids and ensure_utc(ts) < ws_cutoff
        ]
        for ev_id in stale_ws_events:
            self._last_ws_reaction_utc.pop(ev_id, None)
        for ev_id in [eid for eid in self._last_wn3_ready_by_event if eid not in active_or_open_event_ids]:
            self._last_wn3_ready_by_event.pop(ev_id, None)

        stale_leads = [
            icao
            for icao, (_, ts) in self._last_intraday_lead_archived.items()
            if ensure_utc(ts) < prob_cutoff
        ]
        for icao in stale_leads:
            self._last_intraday_lead_archived.pop(icao, None)

        stale_dnwp = [
            icao
            for icao, ts in self._last_direct_nwp_archived.items()
            if ensure_utc(ts) < prob_cutoff
        ]
        for icao in stale_dnwp:
            self._last_direct_nwp_archived.pop(icao, None)

        self._station_bias_memo.clear()

        prune_mos_fn = getattr(mos_hub, "prune_stale_entries", None)
        mos_pruned = prune_mos_fn(ref_u) if callable(prune_mos_fn) else 0
        prune_skip_fn = getattr(strategy_engine, "prune_stale_skips", None)
        skip_pruned = prune_skip_fn(active_or_open_event_ids) if callable(prune_skip_fn) else 0
        return {
            "archived_ensemble_keys": len(stale_ens_keys),
            "archived_metar_keys": len(stale_metar_keys),
            "last_saved_prob_sig": len(stale_prob_keys),
            "last_book_top": len(stale_book_tokens),
            "last_ws_reaction_utc": len(stale_ws_events),
            "mos_hub_cache": mos_pruned,
            "strategy_last_skip": skip_pruned,
        }

    async def _dispatch_tick_alerts(
        self,
        tick_results: list[Any],
        events: list[WeatherEvent],
        bot: Any,
    ) -> tuple[int, int]:
        event_by_id = {e.event_id: e for e in events}
        signals_count = 0
        fills_count = 0
        for res in tick_results:
            signals_count += len(res.signals)
            fills_count += len(res.fills)
            if bot is not None:
                for sig in res.signals:
                    await bot.send_signal(sig, event=event_by_id.get(sig.event_id))
                for fill in res.fills:
                    await bot.notify_fill(fill, event=event_by_id.get(fill.event_id))
        return signals_count, fills_count

    async def _refresh_watched_event_ids(self, strategy_engine: StrategyEngine) -> None:
        open_pos = await strategy_engine.store.list_positions(status="OPEN")
        open_rest = await strategy_engine.store.list_resting_orders()
        self._watched_event_ids = {p.event_id for p in open_pos} | {o.event_id for o in open_rest}

    async def _refresh_reactive_watch_state(
        self,
        events: list[WeatherEvent],
        strategy_engine: StrategyEngine,
    ) -> None:
        self._reactive_events_by_id = {e.event_id: e for e in events}
        await self._refresh_watched_event_ids(strategy_engine)

    def _should_react_to_snapshot(self, snap: OrderBookSnapshot, now_utc: datetime) -> bool:
        if not snap.event_id or snap.event_id not in self._reactive_events_by_id:
            return False
        prev_top = self._last_book_top.get(snap.token_id)
        curr_top = (snap.best_bid, snap.best_ask, bool(snap.is_stale))
        self._last_book_top[snap.token_id] = curr_top
        if prev_top == curr_top:
            return False

        is_watched = snap.event_id in self._watched_event_ids
        is_crash_or_jump = False
        if snap.best_ask is not None and snap.best_ask <= 0.05:
            if prev_top is None or prev_top[1] is None or prev_top[1] > 0.05:
                is_crash_or_jump = True
        if not is_crash_or_jump and prev_top is not None:
            p_bid, p_ask, p_stale = prev_top
            if p_stale != bool(snap.is_stale):
                is_crash_or_jump = True
            elif snap.best_bid is not None and p_bid is not None and abs(snap.best_bid - p_bid) >= 0.02 - 1e-9:
                is_crash_or_jump = True
            elif snap.best_ask is not None and p_ask is not None and abs(snap.best_ask - p_ask) >= 0.02 - 1e-9:
                is_crash_or_jump = True

        if not (is_watched or is_crash_or_jump):
            return False
        last_t = self._last_ws_reaction_utc.get(snap.event_id)
        if last_t is not None and (now_utc - last_t).total_seconds() < self.ws_reaction_cooldown_seconds:
            return False
        return True

    async def _drain_ws_queue(self) -> None:
        while self._pending_ws_event_ids:
            if self._priority_waiters > 0:
                await self._priority_clear_event.wait()
                continue
            event_id = next(iter(self._pending_ws_event_ids))
            self._pending_ws_event_ids.pop(event_id, None)
            try:
                await self.react_to_event(event_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("AutonomousRuntime WS reaction failed for %s", event_id)

    async def react_to_book_snapshot(self, snap: OrderBookSnapshot) -> bool:
        """Schedule a coalesced, debounced StrategyEngine reaction on live WS orderbook shifts."""
        clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
        now_utc = ensure_utc(clock.now())
        if not self._should_react_to_snapshot(snap, now_utc):
            return False
        self._last_ws_reaction_utc[snap.event_id] = now_utc
        self._pending_ws_event_ids[snap.event_id] = None
        if self._ws_drain_task is None or self._ws_drain_task.done():
            self._ws_drain_task = asyncio.create_task(self._drain_ws_queue())
        return True

    async def react_to_event(self, event_id: str) -> dict[str, int]:
        """Immediately evaluate one Weather Event against the latest probability & live WS books."""
        async with self._cycle_lock:
            if self._hist_ensembles_degraded:
                return {"evaluated": 0, "signals_count": 0, "fills_count": 0, "cancelled_count": 0}
            db: Database = self.app.state.db
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            radar = self.app.state.radar_service
            now_utc = ensure_utc(clock.now())
            event = self._reactive_events_by_id.get(event_id)
            if event is None:
                event = await db.get_weather_event(event_id, active_only=True)
            if event is None or settlement_close_utc(event) <= now_utc:
                return {"evaluated": 0, "signals_count": 0, "fills_count": 0, "cancelled_count": 0}

            strategy_engine = await self._get_strategy_engine()
            stream = self._get_clob_stream()
            stream.register_event(event)
            active_model_rec = await db.get_active_model_version()
            active_mv = active_model_rec.model_version
            prob_snap = await get_latest_event_probability_snapshot(
                db,
                event_id=event.event_id,
                model_version=active_mv,
            )
            if prob_snap is None:
                return {"evaluated": 0, "signals_count": 0, "fills_count": 0, "cancelled_count": 0}

            stale_threshold = strategy_engine.manifest.stale_feed_seconds
            books = {
                b.bucket_id: snap
                for b in event.buckets
                if (
                    snap := stream.get_snapshot(
                        b.token_id,
                        now=now_utc,
                        stale_threshold_seconds=stale_threshold,
                    )
                )
                is not None
            }
            latest_metars = await db.list_latest_metar_by_station(station_icao=event.station.icao)
            latest_metar = latest_metars.get(event.station.icao.upper())
            speci_alerts = getattr(radar, "latest_speci_alerts", None)
            speci_alert = speci_alerts.get(event.station.icao.upper()) if speci_alerts else None
            wn3_enabled = bool((active_model_rec.config_json or {}).get("enable_wn3_gee_overlay", False))
            wn3_ready = (
                self._resolve_wn3_coverage_ready(event, now_utc)
                if wn3_enabled
                else None
            )
            res = await strategy_engine.tick_event(
                event,
                prob_snap,
                books,
                latest_metar=latest_metar,
                speci_alert=speci_alert,
                wn3_overlay_enabled=wn3_enabled,
                wn3_coverage_ready=wn3_ready,
            )
            bot = getattr(self.app.state, "telegram_bot", None)
            signals_count, fills_count = await self._dispatch_tick_alerts([res], [event], bot)
            await self._refresh_watched_event_ids(strategy_engine)
            await radar.broadcast_live_tick(1.0)
            return {
                "evaluated": 1,
                "signals_count": signals_count,
                "fills_count": fills_count,
                "cancelled_count": len(res.cancelled),
            }

    async def run_metar_poll_once(self) -> dict[str, int]:
        """Lightweight 15-20s METAR/SPECI poll; recomputes & ticks only affected stations on change."""
        self._priority_waiters += 1
        self._priority_clear_event.clear()
        try:
            return await self._run_metar_poll_once_locked()
        finally:
            self._priority_waiters = max(0, self._priority_waiters - 1)
            if self._priority_waiters == 0:
                self._priority_clear_event.set()

    async def _run_metar_poll_once_locked(self) -> dict[str, int]:
        async with self._acquire_cycle_lock():
            db: Database = self.app.state.db
            clock: Clock = getattr(self.app.state, "clock", None) or SystemClock()
            radar = self.app.state.radar_service
            poll_fn = getattr(radar, "poll_metar_only", None)
            if not callable(poll_fn):
                return {"changed_stations": 0, "speci_alerts": 0, "events_reacted": 0, "cancelled_count": 0}
            now_utc = ensure_utc(clock.now())
            new_routine_icaos, new_speci_icaos = await poll_fn()
            changed_icaos = new_routine_icaos | new_speci_icaos
            if not changed_icaos:
                return {"changed_stations": 0, "speci_alerts": 0, "events_reacted": 0, "cancelled_count": 0}

            latest_metars = await db.list_latest_metar_by_station()
            archive = self._get_archive_store()
            bot = getattr(self.app.state, "telegram_bot", None)
            await self._archive_new_metars(db, latest_metars, archive, bot, now_utc)

            events = await db.list_weather_events(active_only=True)
            affected_events = [
                ev
                for ev in events
                if settlement_close_utc(ev) > now_utc and ev.station.icao.upper() in changed_icaos
            ]
            if not affected_events:
                return {
                    "changed_stations": len(new_routine_icaos),
                    "speci_alerts": len(new_speci_icaos),
                    "events_reacted": 0,
                    "cancelled_count": 0,
                }

            await self._warm_ensemble_cache(archive, now_utc)
            active_model_rec = await db.get_active_model_version()
            active_mv = active_model_rec.model_version
            mos_provider = await load_mos_provider_for_version(
                db,
                active_mv,
                existing_provider=getattr(self.app.state, "mos_provider", None),
            )
            prob_engine = self._get_probability_engine(active_model_rec)
            if not prob_engine.warmstart_prewarmed:
                await asyncio.to_thread(prob_engine.prewarm_warmstart_caches)
            mos_hub = self._get_mos_feed_hub()
            shadow_hub = self._get_shadow_feed_hub()
            shadow_hub.begin_cycle()
            direct_nwp_feed = self._get_direct_nwp_shadow_feed()
            wn3_gee_feed = self._get_weathernext_gee_feed(
                enable_overlay=bool(prob_engine.enable_wn3_gee_overlay)
            )
            fetcher = self._get_ensemble_fetcher()
            hist_ensembles = await self._load_hist_ensembles(archive, prob_engine, now_utc)
            if (
                not self._hist_ensembles_degraded
                and wn3_gee_feed is not None
                and wn3_gee_feed.enabled
                and not wn3_gee_feed.warmed_from_archive
            ):
                seed_snaps = [*hist_ensembles, *self._ensemble_cache.values()]
                await asyncio.to_thread(
                    wn3_gee_feed.seed_daily_extremes_from_snapshots,
                    seed_snaps,
                    now_utc=now_utc,
                )

            strategy_engine = await self._get_strategy_engine()
            stream = self._get_clob_stream()
            stale_threshold = strategy_engine.manifest.stale_feed_seconds
            speci_alerts = getattr(radar, "latest_speci_alerts", None)

            active_events = [ev for ev in events if settlement_close_utc(ev) > now_utc]
            active_dates_by_icao: dict[str, list[Any]] = {}
            for ev in active_events:
                active_dates_by_icao.setdefault(ev.station.icao.upper(), []).append(ev.local_date)

            reacted_results: list[Any] = []
            station_metars_cache: dict[str, list[MetarObservation]] = {}
            hist_by_icao: dict[str, list[EnsembleSnapshot]] = {}
            for _snap in hist_ensembles:
                hist_by_icao.setdefault(_snap.station_icao.strip().upper(), []).append(_snap)
            bias_cfg_sig = self._bias_engine_config_sig(prob_engine)
            metar_fp_cache: dict[
                tuple[str, str, bool],
                tuple[date, tuple[tuple[date, int, float, float, datetime], ...]] | None,
            ] = {}
            enriched_icaos: set[str] = set()
            for event in affected_events:
                icao = event.station.icao.upper()
                if icao not in station_metars_cache:
                    station_metars_cache[icao] = await list_station_routine_metars(db, icao)
                intraday_metars = station_metars_cache[icao]
                prob_snap = None
                if icao in new_routine_icaos:
                    can_enrich_here = icao not in enriched_icaos
                    ensemble = await self._ensure_event_ensemble(
                        event,
                        fetcher,
                        archive,
                        now_utc,
                        mos_hub=mos_hub,
                        shadow_hub=shadow_hub,
                        direct_nwp_feed=direct_nwp_feed,
                        wn3_gee_feed=wn3_gee_feed,
                        station_active_dates=active_dates_by_icao.get(icao),
                        active_events=active_events,
                        allow_network_fetch=False,
                        allow_enrichment=can_enrich_here,
                    )
                    if can_enrich_here:
                        enriched_icaos.add(icao)
                    if self._hist_ensembles_degraded:
                        continue
                    if ensemble is not None:
                        s_bias = await asyncio.to_thread(
                            self._build_station_bias_obs_memoized,
                            prob_engine,
                            event,
                            hist_by_icao.get(icao, ()),
                            intraday_metars,
                            now_utc,
                            cfg_sig=bias_cfg_sig,
                            metar_fp_cache=metar_fp_cache,
                        )
                        try:
                            if mos_provider is not None and mos_provider.is_station_covered(event.station.icao):
                                prob_snap = await asyncio.to_thread(
                                    mos_provider.compute_probabilities,
                                    station=event.station,
                                    event=event,
                                    ensemble=ensemble,
                                    recent_bias_obs=s_bias,
                                    intraday_metars=intraday_metars,
                                    clock=clock,
                                )
                            else:
                                prob_snap = await asyncio.to_thread(
                                    prob_engine.compute_probabilities,
                                    station=event.station,
                                    event=event,
                                    ensemble=ensemble,
                                    recent_bias_obs=s_bias,
                                    intraday_metars=intraday_metars,
                                    clock=clock,
                                    model_version=active_mv,
                                    global_bias_obs=self._global_bias_by_polarity_cache.get(event.polarity, ()),
                                )
                            await self._maybe_save_prob_snapshot(db, prob_snap, now_utc)
                            if prob_engine.enable_wn3_gee_overlay:
                                self._last_wn3_ready_by_event[event.event_id] = self._resolve_wn3_coverage_ready(
                                    event, now_utc, ensemble=ensemble
                                )
                        except (ValueError, ZoneInfoNotFoundError):
                            prob_snap = None

                if self._hist_ensembles_degraded:
                    continue
                if prob_snap is None:
                    prob_snap = await get_latest_event_probability_snapshot(
                        db,
                        event_id=event.event_id,
                        model_version=active_mv,
                    )
                if prob_snap is None:
                    continue
                books = {
                    b.bucket_id: snap
                    for b in event.buckets
                    if (
                        snap := stream.get_snapshot(
                            b.token_id,
                            now=now_utc,
                            stale_threshold_seconds=stale_threshold,
                        )
                    )
                    is not None
                }
                wn3_enabled_m = bool(prob_engine.enable_wn3_gee_overlay)
                wn3_ready_m = (
                    self._resolve_wn3_coverage_ready(event, now_utc)
                    if wn3_enabled_m
                    else None
                )
                res = await strategy_engine.tick_event(
                    event,
                    prob_snap,
                    books,
                    latest_metar=latest_metars.get(icao),
                    speci_alert=speci_alerts.get(icao) if speci_alerts else None,
                    wn3_overlay_enabled=wn3_enabled_m,
                    wn3_coverage_ready=wn3_ready_m,
                )
                reacted_results.append(res)

            await self._dispatch_tick_alerts(reacted_results, affected_events, bot)
            await self._refresh_reactive_watch_state(events, strategy_engine)
            await radar.broadcast_state(await radar.get_state())
            return {
                "changed_stations": len(new_routine_icaos),
                "speci_alerts": len(new_speci_icaos),
                "events_reacted": len(reacted_results),
                "cancelled_count": sum(len(r.cancelled) for r in reacted_results),
            }

    def start(self, interval_seconds: int = 60) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(interval_seconds))
        if self.metar_poll_interval_seconds > 0 and (self._metar_task is None or self._metar_task.done()):
            self._metar_task = asyncio.create_task(self._metar_loop(self.metar_poll_interval_seconds))
        if self.orderbook_archive_interval_seconds > 0 and (
            self._orderbook_archive_task is None or self._orderbook_archive_task.done()
        ):
            self._orderbook_archive_task = asyncio.create_task(
                self._orderbook_archive_loop(self.orderbook_archive_interval_seconds)
            )
        if (
            self.stall_watchdog_poll_seconds > 0.0
            and self.stall_watchdog_threshold_seconds > 0.0
            and (self._stall_watchdog_task is None or self._stall_watchdog_task.done())
        ):
            self._stall_watchdog_task = asyncio.create_task(
                self._stall_watchdog_loop(self.stall_watchdog_poll_seconds)
            )
        if not self._ws_callback_attached:
            stream = getattr(self.app.state, "clob_stream", None)
            add_cb = getattr(stream, "add_snapshot_callback", None)
            if callable(add_cb):
                add_cb(self.react_to_book_snapshot)
                self._ws_callback_attached = True

    async def stop(self) -> None:
        for task_attr in ("_task", "_metar_task", "_orderbook_archive_task", "_stall_watchdog_task"):
            task = getattr(self, task_attr, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                setattr(self, task_attr, None)
        self._pending_ws_event_ids.clear()
        if self._ws_drain_task is not None and not self._ws_drain_task.done():
            self._ws_drain_task.cancel()
            try:
                await self._ws_drain_task
            except BaseException:
                pass
        self._ws_drain_task = None
        self._priority_waiters = 0
        self._priority_clear_event.set()

    async def _loop(self, interval_seconds: int) -> None:
        while True:
            try:
                await self.run_cycle()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("AutonomousRuntime cycle failed")
            await asyncio.sleep(interval_seconds)

    async def _metar_loop(self, interval_seconds: int) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                await self.run_metar_poll_once()
            except asyncio.CancelledError:
                raise
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                logger.warning(
                    "AutonomousRuntime METAR/SPECI poll transient network error (%s: %s); will retry",
                    type(exc).__name__,
                    exc,
                )
            except Exception:
                logger.exception("AutonomousRuntime METAR/SPECI reactive poll failed")

    async def _orderbook_archive_loop(self, interval_seconds: int) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                await self.archive_orderbooks_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("AutonomousRuntime orderbook Parquet snapshot loop failed")

    async def _stall_watchdog_loop(self, interval_seconds: float) -> None:
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                await self.check_cycle_stall_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("AutonomousRuntime stall watchdog loop failed")
