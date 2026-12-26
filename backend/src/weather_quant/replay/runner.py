"""Deterministic Parquet Experiment Replay runner and version promotion."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from weather_quant.archive.parquet_store import (
    OrderBookMetadataScan,
    ParquetArchiveStore,
    compute_book_stamps_sha256,
)
from weather_quant.domain.clock import (
    TemporalIntegrityError,
    VirtualClock,
    assert_before_decision,
    ensure_utc,
)
from weather_quant.domain.models import (
    EnsembleSnapshot,
    EventProbabilitySnapshot,
    ExperimentRunSummary,
    FillRecord,
    MakerOrder,
    MetarObservation,
    ModelVersionRecord,
    OrderBookSnapshot,
    Polarity,
    PositionRecord,
    StrategyVersionRecord,
    WeatherEvent,
)
from weather_quant.feeds.hub import apply_date_mos_anchors
from weather_quant.ml.quantile_mos import (
    MosProbabilityProvider,
    QuantileMosModel,
    is_ml_mos_model,
    load_mos_provider_for_version,
)
from weather_quant.probability.engine import (
    DailyBiasObservation,
    EnsembleProbabilityEngine,
    bucket_distance,
    bucket_effective_bounds,
    build_daily_bias_observations_from_history,
    extract_wn3_gee_extreme_c,
    round_half_away,
    to_event_unit,
)
from weather_quant.replay.metrics import (
    ForecastEvalObservation,
    ReplayDiagnostics,
    compute_brain_slice_metrics,
    compute_strategy_contour_metrics,
    evaluate_replay_gates,
    extract_market_probs,
)
from weather_quant.replay.prob_cache import DEFAULT_PROB_CACHE_DIR, DiskProbabilityCache
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    R_TRADE_EDGE_REALIZED,
    StrategyEngine,
    StrategyParams,
    StrategyStore,
    default_strategy_manifest,
    derive_no_book,
    settlement_close_utc,
    v2_multi_kelly_strict_manifest,
    v3_multi_kelly_strict_manifest,
    v3_1_multi_kelly_strict_manifest,
    v4_multi_kelly_strict_manifest,
    v5_multi_kelly_strict_manifest,
    v6_1_1_multi_kelly_strict_manifest,
    v6_1_2_multi_kelly_strict_manifest,
    v6_2_multi_kelly_strict_manifest,
    v6_3_1_multi_kelly_strict_manifest,
    v6_3_2_multi_kelly_strict_manifest,
    v6_3_3_multi_kelly_strict_manifest,
    v6_4_0_multi_kelly_strict_manifest,
    v6_3_multi_kelly_strict_manifest,
    v6_1_multi_kelly_strict_manifest,
    v6_multi_kelly_strict_manifest,
)
from weather_quant.strategy.paper_executor import PaperExecutor

logger = logging.getLogger(__name__)
_EPS = 1e-9
ReplayProgressCallback = Callable[[dict[str, Any]], None]


def _coalesce_replay_ticks(
    raw_stamps: set[datetime],
    *,
    max_uncoalesced: int = 250,
    min_step: timedelta = timedelta(seconds=60),
) -> list[datetime]:
    """Coalesce dense millisecond WS timestamps into 60s bars while preserving exact endpoints."""
    ordered = sorted(raw_stamps)
    if len(ordered) <= max_uncoalesced:
        return ordered
    coalesced = [ordered[0]]
    for ts in ordered[1:-1]:
        if ts - coalesced[-1] >= min_step:
            coalesced.append(ts)
    if ordered[-1] > coalesced[-1]:
        coalesced.append(ordered[-1])
    return coalesced


class ReplayTradeEntry(BaseModel):
    """Normalized chronological trade log entry produced during an Experiment Replay."""

    trade_id: str
    order_id: str
    event_id: str
    station_icao: str
    bucket_id: str
    side: Literal["BUY", "SELL"]
    outcome_side: Literal["YES", "NO"] = "YES"
    fill_price: float
    fill_shares: float
    fill_usd: float
    fee_usd: float
    is_maker: bool
    expected_edge: float | None = None
    actual_edge: float | None = None
    model_version: str
    strategy_version: str
    filled_at_utc: datetime


class ReplayEquityPoint(BaseModel):
    """Point on the deterministic replay equity curve."""

    timestamp_utc: datetime
    equity_usd: float
    realized_pnl_usd: float
    unrealized_pnl_usd: float


class ExperimentReplayResult(BaseModel):
    """Complete output of a deterministic Experiment Replay run."""

    summary: ExperimentRunSummary
    trade_log: list[ReplayTradeEntry] = Field(default_factory=list)
    equity_curve: list[ReplayEquityPoint] = Field(default_factory=list)
    order_count: int = 0
    filled_order_count: int = 0
    sharpe_ratio: float = 0.0
    avg_expected_edge: float | None = None
    avg_actual_edge: float | None = None


class ExitModeMetrics(BaseModel):
    """Summary risk/return metrics for one exit regime in a head-to-head replay comparison."""

    mode: Literal["hold_to_expiry", "dynamic_early_exit"]
    strategy_version: str
    net_pnl_usd: float
    net_return_pct: float
    max_drawdown_usd: float
    sharpe_ratio: float
    trade_count: int
    fill_rate: float
    avg_clv: float
    avg_expected_edge: float | None = None
    avg_actual_edge: float | None = None
    summary: ExperimentRunSummary


class ExitModeComparisonResult(BaseModel):
    """Deterministic comparison of Hold-to-Expiry vs Dynamic Early-Exit (Post-Only Sell-to-Crowd)."""

    model_version: str
    base_strategy_version: str
    enable_buy_no: bool = False
    take_profit_min_profit: float = 0.03
    take_profit_premium: float = 0.02
    hold_to_expiry: ExitModeMetrics
    dynamic_early_exit: ExitModeMetrics
    delta_pnl_usd: float
    delta_max_drawdown_usd: float
    delta_sharpe_ratio: float
    winner_by_sharpe: Literal["hold_to_expiry", "dynamic_early_exit", "tie"]
    summary_log: str


def compute_equity_sharpe(equity_curve: Sequence[ReplayEquityPoint]) -> float:
    """Compute a deterministic Sharpe ratio from an Experiment Replay equity curve.

    Uses end-of-day UTC equity returns annualized by ``sqrt(365)`` when >= 7 distinct days
    are observed (avoiding small-sample inflation on 2-day transitions); otherwise uses
    non-zero step returns scaled by ``sqrt(N)`` for short/intraday runs.
    """
    if len(equity_curve) < 2:
        return 0.0

    by_day: dict[str, float] = {}
    for pt in equity_curve:
        day_key = _ensure_utc(pt.timestamp_utc).strftime("%Y-%m-%d")
        by_day[day_key] = pt.equity_usd

    if len(by_day) >= 7:
        ordered_eq = [by_day[k] for k in sorted(by_day)]
        returns = [
            (ordered_eq[i] - ordered_eq[i - 1]) / ordered_eq[i - 1]
            for i in range(1, len(ordered_eq))
            if ordered_eq[i - 1] > _EPS
        ]
        scale = math.sqrt(365.0)
    else:
        returns = [
            (equity_curve[i].equity_usd - equity_curve[i - 1].equity_usd) / equity_curve[i - 1].equity_usd
            for i in range(1, len(equity_curve))
            if equity_curve[i - 1].equity_usd > _EPS
            and abs(equity_curve[i].equity_usd - equity_curve[i - 1].equity_usd) > _EPS
        ]
        scale = math.sqrt(float(len(returns))) if returns else 0.0

    if len(returns) < 2:
        return 0.0
    mean_r = sum(returns) / len(returns)
    var = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
    std = math.sqrt(var)
    if std <= 1e-12:
        return 0.0
    return round((mean_r / std) * scale, 4)


def format_exit_mode_comparison(
    *,
    hold: ExitModeMetrics,
    dynamic: ExitModeMetrics,
    enable_buy_no: bool,
) -> str:
    """Format a compact operator log comparing Hold-to-Expiry vs Dynamic Early-Exit."""
    def _fmt_edge(val: float | None) -> str:
        return "n/a" if val is None else f"{val * 100:+.2f}c"

    lines = [
        f"Exit Mode Comparison (BUY_NO={'ON' if enable_buy_no else 'OFF'}):",
        "Mode                |   Net PnL | Max DD  |  Sharpe | Trades | Exp Edge | Act Edge",
        "--------------------+-----------+---------+---------+--------+----------+---------",
        (
            f"Hold-to-Expiry      | ${hold.net_pnl_usd:+8.2f} | ${hold.max_drawdown_usd:6.2f} "
            f"| {hold.sharpe_ratio:+7.3f} | {hold.trade_count:6d} "
            f"| {_fmt_edge(hold.avg_expected_edge):>8s} | {_fmt_edge(hold.avg_actual_edge):>8s}"
        ),
        (
            f"Dynamic Early-Exit  | ${dynamic.net_pnl_usd:+8.2f} | ${dynamic.max_drawdown_usd:6.2f} "
            f"| {dynamic.sharpe_ratio:+7.3f} | {dynamic.trade_count:6d} "
            f"| {_fmt_edge(dynamic.avg_expected_edge):>8s} | {_fmt_edge(dynamic.avg_actual_edge):>8s}"
        ),
    ]
    return "\n".join(lines)


def _ensure_utc(ts: datetime) -> datetime:
    return ensure_utc(ts)


def _metar_available_at_utc(m: MetarObservation) -> datetime:
    """Earliest strict-temporal UTC timestamp where both ingested and nominal observed times have passed."""
    ing = _ensure_utc(m.ingested_at_utc)
    obs = _ensure_utc(m.observed_at_utc)
    return ing if ing >= obs else obs


def _deterministic_run_id(
    *,
    model_version: str,
    strategy_version: str,
    dataset_start_utc: datetime,
    dataset_end_utc: datetime,
    events: Sequence[WeatherEvent],
    books: Sequence[OrderBookSnapshot],
    ensembles: Sequence[EnsembleSnapshot],
    metars: Sequence[MetarObservation],
    book_count: int | None = None,
    book_stamps_sha256: str | None = None,
    replay_mode: Literal["full", "fast", "brain_only"] = "full",
) -> str:
    payload: dict[str, Any] = {
        "model_version": model_version,
        "strategy_version": strategy_version,
        "start": _ensure_utc(dataset_start_utc).isoformat(),
        "end": _ensure_utc(dataset_end_utc).isoformat(),
        "events": sorted(e.event_id for e in events),
        "books": book_count if book_count is not None else len(books),
        "book_stamps_sha256": (
            book_stamps_sha256
            if book_stamps_sha256 is not None
            else compute_book_stamps_sha256(books)
        ),
        "ensembles": [
            (e.event_id, _ensure_utc(e.ingested_at_utc).isoformat(), e.member_count)
            for e in ensembles
        ],
        "metars": [
            (m.station_icao, _ensure_utc(m.observed_at_utc).isoformat(), m.temp_c)
            for m in metars
        ],
    }
    if replay_mode != "full":
        payload["replay_mode"] = replay_mode
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"exp-{digest[:12]}"


def _build_prob_engine(model_rec: ModelVersionRecord) -> EnsembleProbabilityEngine:
    return EnsembleProbabilityEngine.from_model_config(model_rec.config_json)


_TZ_CACHE: dict[str, Any] = {}


def _get_zoneinfo(tz_name: str) -> Any:
    cached = _TZ_CACHE.get(tz_name)
    if cached is not None:
        return cached
    try:
        tz: Any = ZoneInfo(tz_name)
    except Exception:
        tz = timezone.utc
    _TZ_CACHE[tz_name] = tz
    return tz


def _group_routine_metars_by_station(
    metars: Sequence[MetarObservation],
) -> dict[str, list[MetarObservation]]:
    grouped: dict[str, list[MetarObservation]] = {}
    for obs in metars:
        if not obs.is_routine or obs.raw_report.strip().upper().startswith("SPECI"):
            continue
        grouped.setdefault(obs.station_icao.strip().upper(), []).append(obs)
    return grouped


def _resolve_winning_bucket_index(
    event: WeatherEvent,
    metars: Sequence[MetarObservation],
    cutoff_utc: datetime,
    *,
    metars_by_station: Mapping[str, Sequence[MetarObservation]] | None = None,
) -> int | None:
    """Determine winning Bucket index for a settled event from Routine METARs."""
    station_tz = _get_zoneinfo(event.station.timezone)
    icao_up = event.station.icao.strip().upper()
    station_metars = metars_by_station.get(icao_up, ()) if metars_by_station is not None else metars

    day_temps_c: list[float] = []
    for obs in station_metars:
        if not obs.is_routine or obs.raw_report.strip().upper().startswith("SPECI"):
            continue
        if metars_by_station is None and obs.station_icao.strip().upper() != icao_up:
            continue
        obs_utc = _ensure_utc(obs.observed_at_utc)
        if obs_utc > cutoff_utc:
            continue
        if obs_utc.astimezone(station_tz).date() != event.local_date:
            continue
        day_temps_c.append(
            EnsembleProbabilityEngine.obs_settlement_temp_c(obs, event.remark_tenths_enabled)
        )

    if not day_temps_c or not event.buckets:
        return None

    extreme_c = max(day_temps_c) if event.polarity == Polarity.HIGHEST else min(day_temps_c)
    extreme_unit = to_event_unit(extreme_c, event.unit)

    bounds = [bucket_effective_bounds(b) for b in event.buckets]
    is_integer = any(b[2] for b in bounds)
    test_val = float(round_half_away(extreme_unit)) if is_integer else extreme_unit

    for idx, (low, high, _) in enumerate(bounds):
        if low <= test_val < high:
            return idx
    return min(range(len(bounds)), key=lambda i: bucket_distance(test_val, bounds[i][0], bounds[i][1]))


def _compute_brier_score(
    events: Sequence[WeatherEvent],
    latest_probs: Mapping[str, EventProbabilitySnapshot],
    metars: Sequence[MetarObservation],
    dataset_end_utc: datetime,
    *,
    metars_by_station: Mapping[str, Sequence[MetarObservation]] | None = None,
) -> float:
    by_st = metars_by_station if metars_by_station is not None else _group_routine_metars_by_station(metars)
    scores: list[float] = []
    for event in events:
        snap = latest_probs.get(event.event_id)
        if snap is None or not snap.buckets:
            continue
        true_idx = _resolve_winning_bucket_index(event, metars, dataset_end_utc, metars_by_station=by_st)
        if true_idx is None:
            continue
        prob_by_bucket = {b.bucket_id: b.fair_probability for b in snap.buckets}
        event_score = 0.0
        for idx, bucket in enumerate(event.buckets):
            p = prob_by_bucket.get(bucket.bucket_id, 0.0)
            y = 1.0 if idx == true_idx else 0.0
            event_score += (p - y) ** 2
        scores.append(event_score)
    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 6)


def _compute_log_loss(
    events: Sequence[WeatherEvent],
    latest_probs: Mapping[str, EventProbabilitySnapshot],
    metars: Sequence[MetarObservation],
    dataset_end_utc: datetime,
    *,
    metars_by_station: Mapping[str, Sequence[MetarObservation]] | None = None,
) -> float | None:
    by_st = metars_by_station if metars_by_station is not None else _group_routine_metars_by_station(metars)
    losses: list[float] = []
    for event in events:
        snap = latest_probs.get(event.event_id)
        if snap is None or not snap.buckets:
            continue
        true_idx = _resolve_winning_bucket_index(event, metars, dataset_end_utc, metars_by_station=by_st)
        if true_idx is None or true_idx >= len(event.buckets):
            continue
        prob_by_bucket = {b.bucket_id: b.fair_probability for b in snap.buckets}
        true_bucket_id = event.buckets[true_idx].bucket_id
        p_true = prob_by_bucket.get(true_bucket_id, 0.0)
        losses.append(-math.log(max(1e-6, min(1.0, p_true))))
    if not losses:
        return None
    return round(sum(losses) / len(losses), 6)


async def settle_expired_events(
    store: StrategyStore,
    events: Sequence[WeatherEvent],
    metars: Sequence[MetarObservation],
    now: datetime,
    *,
    metars_by_station: Mapping[str, Sequence[MetarObservation]] | None = None,
) -> int:
    """Settle open positions and cancel leftover resting orders for closed events with METARs."""
    now_utc = _ensure_utc(now)
    all_resting = await store.list_resting_orders()
    all_open = await store.list_positions(status="OPEN")
    if not all_resting and not all_open:
        return 0

    resting_by_ev: dict[str, list[MakerOrder]] = {}
    for ro in all_resting:
        resting_by_ev.setdefault(ro.event_id, []).append(ro)
    open_by_ev: dict[str, list[PositionRecord]] = {}
    for pos in all_open:
        if pos.shares > _EPS:
            open_by_ev.setdefault(pos.event_id, []).append(pos)

    active_event_ids = set(resting_by_ev) | set(open_by_ev)
    if not active_event_ids:
        return 0

    metars_by_icao: Mapping[str, Sequence[MetarObservation]] = (
        metars_by_station if metars_by_station is not None else _group_routine_metars_by_station(metars)
    )

    settled_count = 0
    for event in events:
        if event.event_id not in active_event_ids:
            continue
        close_utc = settlement_close_utc(event)
        if now_utc < close_utc:
            continue
        true_idx = _resolve_winning_bucket_index(event, metars, now_utc, metars_by_station=metars_by_icao)
        if true_idx is None:
            continue
        winning_bucket_id = event.buckets[true_idx].bucket_id
        # Cancel any stale resting orders left open on the expired event
        resting_orders = resting_by_ev.get(event.event_id, ())
        for ro in resting_orders:
            await store.set_order_status(ro.order_id, "EXPIRED", now_utc)
        open_positions = open_by_ev.get(event.event_id, ())
        for pos in open_positions:
            if pos.outcome_side == "NO":
                payout = 0.0 if pos.bucket_id == winning_bucket_id else 1.0
            else:
                payout = 1.0 if pos.bucket_id == winning_bucket_id else 0.0
            settled_shares = pos.shares
            pos.realized_pnl_usd += (payout - pos.avg_entry_price) * settled_shares
            actual_edge = round(payout - pos.avg_entry_price, 6)
            pos.realized_edge = actual_edge
            pos.shares = 0.0
            pos.cost_basis_usd = 0.0
            pos.mark_price = payout
            pos.unrealized_pnl_usd = 0.0
            pos.status = "SETTLED"
            pos.updated_at_utc = now_utc
            await store.upsert_position(pos)
            settled_count += 1
            await store.add_audit(
                decision=R_TRADE_EDGE_REALIZED,
                reason_codes=[R_TRADE_EDGE_REALIZED],
                model_version=pos.model_version,
                strategy_version=pos.strategy_version,
                now=now_utc,
                event_id=pos.event_id,
                bucket_id=pos.bucket_id,
                detail={
                    "position_id": pos.position_id,
                    "outcome_side": pos.outcome_side,
                    "settlement_payout": payout,
                    "entry_price": round(pos.avg_entry_price, 6),
                    "exit_price": payout,
                    "shares": round(settled_shares, 6),
                    "expected_edge": pos.expected_edge,
                    "actual_edge": actual_edge,
                    "edge_diff": (
                        round(actual_edge - pos.expected_edge, 6)
                        if pos.expected_edge is not None
                        else None
                    ),
                    "realized_pnl_usd": round(pos.realized_pnl_usd, 6),
                },
            )
        if store.db is not None and (resting_orders or open_positions):
            await store.db.conn.commit()
    return settled_count


_settle_expired_events = settle_expired_events


def _ensemble_covers_local_date(
    ens: EnsembleSnapshot,
    event: WeatherEvent,
    ev_tz: Any,
    *,
    cover_cache: dict[tuple[int, Any, str], bool] | None = None,
) -> bool:
    """Return True if *ens* covers a full local day (>= 23h) on *event.local_date*."""
    from weather_quant.probability.engine import MIN_FULL_LOCAL_DAY_HOURS

    if cover_cache is not None:
        ck = (id(ens), event.local_date, event.station.timezone)
        cached = cover_cache.get(ck)
        if cached is not None:
            return cached

    if not ens.hourly_timestamps_utc:
        res = False
    else:
        count = sum(
            1
            for ts in ens.hourly_timestamps_utc
            if _ensure_utc(ts).astimezone(ev_tz).date() == event.local_date
        )
        res = count >= MIN_FULL_LOCAL_DAY_HOURS

    if cover_cache is not None:
        cover_cache[(id(ens), event.local_date, event.station.timezone)] = res
    return res


def _select_freshest_ensemble(
    event: WeatherEvent,
    by_event: EnsembleSnapshot | None,
    by_station: EnsembleSnapshot | None,
    ev_tz: Any,
    *,
    cover_cache: dict[tuple[int, Any, str], bool] | None = None,
) -> EnsembleSnapshot | None:
    """Pick the freshest available full-day ensemble covering *event.local_date* and project its date MOS anchors."""
    candidates: list[EnsembleSnapshot] = []
    if by_event is not None:
        candidates.append(by_event)
    if by_station is not None and by_station is not by_event:
        candidates.append(by_station)
    if not candidates:
        return None
    covering = [c for c in candidates if _ensemble_covers_local_date(c, event, ev_tz, cover_cache=cover_cache)]
    if not covering:
        return None
    chosen = max(covering, key=lambda c: _ensure_utc(c.ingested_at_utc))
    return apply_date_mos_anchors(chosen, event.local_date)


async def _execute_brain_only_replay(
    *,
    events_sorted: list[WeatherEvent],
    model_rec: ModelVersionRecord,
    strategy_rec: StrategyVersionRecord,
    books_sorted: list[OrderBookSnapshot],
    ensembles_sorted: list[EnsembleSnapshot],
    metars_sorted: list[MetarObservation],
    prior_ensembles: Sequence[EnsembleSnapshot],
    prior_metars: Sequence[MetarObservation],
    start_utc: datetime,
    end_utc: datetime,
    strict_temporal: bool,
    mos_model: QuantileMosModel | None,
    recent_bias_by_station: Mapping[str, Sequence[DailyBiasObservation]] | None,
    progress_cb: ReplayProgressCallback | None,
    prob_cache: Any,
    book_scan: OrderBookMetadataScan | None,
    run_id: str,
) -> ExperimentReplayResult:
    """Fast Brain-Only evaluation: skips StrategyEngine/SQLite/JSON book decoding and evaluates Premarket + Intraday."""
    if progress_cb is not None:
        progress_cb(
            {
                "stage": "simulating",
                "label": "Brain-Only: scanning scalar market books...",
                "current": 0,
                "total": max(1, len(events_sorted)),
                "pct": 20,
            }
        )

    base_prob_engine = _build_prob_engine(model_rec)
    mos_provider = (
        MosProbabilityProvider(mos_model=mos_model, baseline_engine=base_prob_engine)
        if mos_model is not None
        else None
    )

    prior_ens_sorted = sorted(
        (pe for pe in prior_ensembles if _ensure_utc(pe.ingested_at_utc) <= start_utc),
        key=lambda e: (_ensure_utc(e.ingested_at_utc), e.event_id),
    )
    prior_met_sorted = sorted(
        (pm for pm in prior_metars if _metar_available_at_utc(pm) <= start_utc),
        key=_metar_available_at_utc,
    )
    all_metars_dedup: list[MetarObservation] = []
    seen_mk: set[tuple[str, datetime, str]] = set()
    for m in (*prior_met_sorted, *metars_sorted):
        mk = (m.station_icao.strip().upper(), _ensure_utc(m.observed_at_utc), m.raw_report)
        if mk not in seen_mk:
            seen_mk.add(mk)
            all_metars_dedup.append(m)
    all_metars_dedup.sort(key=_metar_available_at_utc)

    metars_by_icao = _group_routine_metars_by_station(all_metars_dedup)
    metars_win_by_icao = _group_routine_metars_by_station(metars_sorted)
    ens_by_icao: dict[str, list[EnsembleSnapshot]] = {}
    for e in (*prior_ens_sorted, *ensembles_sorted):
        ens_by_icao.setdefault(e.station_icao.strip().upper(), []).append(e)
    for lst in ens_by_icao.values():
        lst.sort(key=lambda x: _ensure_utc(x.ingested_at_utc))

    close_by_event = {e.event_id: settlement_close_utc(e) for e in events_sorted}
    event_tz_by_id = {e.event_id: _get_zoneinfo(e.station.timezone) for e in events_sorted}

    winning_idx_by_event: dict[str, int] = {}
    entry_winning_idx_by_event: dict[str, int] = {}
    target_events: list[WeatherEvent] = []
    for ev in events_sorted:
        close_utc = close_by_event[ev.event_id]
        if end_utc < close_utc or start_utc > close_utc:
            continue
        ev_tz = event_tz_by_id[ev.event_id]
        local_day_start_utc = datetime(
            ev.local_date.year, ev.local_date.month, ev.local_date.day, 0, 0, tzinfo=ev_tz
        ).astimezone(timezone.utc)
        w_full = _resolve_winning_bucket_index(ev, all_metars_dedup, end_utc, metars_by_station=metars_by_icao)
        if w_full is None:
            continue
        if start_utc <= local_day_start_utc + timedelta(hours=2):
            w_pm = _resolve_winning_bucket_index(ev, metars_sorted, end_utc, metars_by_station=metars_win_by_icao)
            if w_pm is not None:
                winning_idx_by_event[ev.event_id] = w_pm
        entry_winning_idx_by_event[ev.event_id] = w_full
        target_events.append(ev)

    # Read lightweight scalar book quotes via PyArrow pushdown (or in-memory books)
    ob_rows_by_ev: dict[str, list[tuple[datetime, str, str, float | None, float | None, float | None, bool]]] = {}
    target_eids = [e.event_id for e in target_events]
    if target_eids:
        if book_scan is not None and book_scan.file_ranges:
            target_eid_set = set(target_eids)
            for fpath, f_min, f_max in book_scan.file_ranges:
                if f_max < start_utc or f_min > end_utc:
                    continue
                try:
                    tbl = pq.read_table(
                        fpath,
                        columns=[
                            "event_id",
                            "bucket_id",
                            "token_id",
                            "best_bid",
                            "best_ask",
                            "midpoint",
                            "ingested_at_utc",
                            "is_stale",
                        ],
                        filters=[("event_id", "in", target_eids)],
                    )
                except Exception:
                    continue
                if tbl.num_rows == 0:
                    continue
                for eid, bid, tid, b_bid, b_ask, mid, ts, st in zip(
                    tbl["event_id"].to_pylist(),
                    tbl["bucket_id"].to_pylist(),
                    tbl["token_id"].to_pylist(),
                    tbl["best_bid"].to_pylist(),
                    tbl["best_ask"].to_pylist(),
                    tbl["midpoint"].to_pylist(),
                    tbl["ingested_at_utc"].to_pylist(),
                    tbl["is_stale"].to_pylist(),
                ):
                    if eid not in target_eid_set:
                        continue
                    ts_u = _ensure_utc(ts)
                    if start_utc <= ts_u <= end_utc:
                        ob_rows_by_ev.setdefault(str(eid), []).append(
                            (ts_u, str(bid), str(tid), b_bid, b_ask, mid, bool(st))
                        )
        else:
            target_eid_set = set(target_eids)
            for b in books_sorted:
                if b.event_id in target_eid_set:
                    ts_u = _ensure_utc(b.ingested_at_utc)
                    if start_utc <= ts_u <= end_utc:
                        ob_rows_by_ev.setdefault(b.event_id, []).append(
                            (ts_u, b.bucket_id, b.token_id, b.best_bid, b.best_ask, b.midpoint, bool(b.is_stale))
                        )
        for lst in ob_rows_by_ev.values():
            lst.sort(key=lambda x: x[0])

    ens_cover_cache: dict[tuple[int, Any, str], bool] = {}
    rolling_bias_cache: dict[tuple[str, Any, Any, Any], list[DailyBiasObservation]] = {}
    station_by_icao = {ev.station.icao.strip().upper(): ev.station for ev in events_sorted}
    premarket_obs_list: list[ForecastEvalObservation] = []
    decision_obs_list: list[ForecastEvalObservation] = []

    def _make_light_books(
        ev: WeatherEvent,
        state: dict[str, tuple[datetime, str, float | None, float | None, float | None, bool]],
    ) -> dict[str, OrderBookSnapshot]:
        out: dict[str, OrderBookSnapshot] = {}
        for bid_id, (ts_u, tid, b_bid, b_ask, mid, st) in state.items():
            spread = round(b_ask - b_bid, 6) if (b_bid is not None and b_ask is not None) else None
            out[bid_id] = OrderBookSnapshot(
                event_id=ev.event_id,
                bucket_id=bid_id,
                token_id=tid,
                bids=[],
                asks=[],
                best_bid=b_bid,
                best_ask=b_ask,
                midpoint=mid,
                spread=spread,
                tick_size=0.01,
                ingested_at_utc=ts_u,
                is_stale=st,
            )
        return out

    def _compute_snap_for_time(
        ev: WeatherEvent,
        ev_tz: Any,
        dec_time: datetime,
    ) -> tuple[EventProbabilitySnapshot | None, int]:
        icao_ev = ev.station.icao.strip().upper()
        cands = [e for e in ens_by_icao.get(icao_ev, ()) if _ensure_utc(e.ingested_at_utc) < dec_time]
        ens: EnsembleSnapshot | None = None
        for cand in reversed(cands):
            chosen = _select_freshest_ensemble(ev, cand, None, ev_tz, cover_cache=ens_cover_cache)
            if chosen is not None:
                ens = chosen
                break
        if ens is None:
            return None, 0
        station_metars = [
            m for m in metars_by_icao.get(icao_ev, ()) if _metar_available_at_utc(m) < dec_time
        ]
        local_day_metars = sum(
            1 for m in station_metars if _ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == ev.local_date
        )
        tick_local_day = dec_time.astimezone(ev_tz).date()
        shared_key = (model_rec.model_version, ev.event_id, _ensure_utc(ens.ingested_at_utc), len(station_metars), tick_local_day)
        if prob_cache is not None and shared_key in prob_cache:
            return prob_cache[shared_key].model_copy(update={"computed_at_utc": dec_time}), local_day_metars

        if recent_bias_by_station is not None:
            bias_obs: Sequence[DailyBiasObservation] = recent_bias_by_station.get(icao_ev, ())
            global_bias_obs = [obs for lst in recent_bias_by_station.values() for obs in lst]
        else:
            ck = (icao_ev, ev.polarity.value, ev.local_date, tick_local_day)
            if ck not in rolling_bias_cache:
                rolling_bias_cache[ck] = build_daily_bias_observations_from_history(
                    station=ev.station,
                    polarity=ev.polarity,
                    remark_tenths_enabled=ev.remark_tenths_enabled,
                    ensembles=[e for e in ens_by_icao.get(icao_ev, ()) if _ensure_utc(e.ingested_at_utc) < dec_time],
                    metars=station_metars,
                    before_local_date=ev.local_date,
                    window_days=base_prob_engine.bias_window_days,
                    decision_time_utc=dec_time,
                    use_regional_nwp_weights=base_prob_engine.use_regional_nwp_weights,
                    regional_nwp_weights=base_prob_engine.regional_nwp_weights,
                    use_shadow_phys_ai=base_prob_engine.use_shadow_phys_ai,
                    regional_family_weights=base_prob_engine.regional_family_weights,
                    shadow_model_weights=base_prob_engine.shadow_model_weights,
                    use_family_variance=base_prob_engine.use_family_variance,
                    regional_het_var=base_prob_engine.regional_het_var,
                    regional_family_het_var=base_prob_engine.regional_family_het_var,
                    select_freshest_premarket=base_prob_engine.use_freshest_premarket_bias,
                    enable_phase0_drop1_cleanup=base_prob_engine.enable_phase0_drop1_cleanup,
                    enable_ncep_aigefs025_slot=base_prob_engine.enable_ncep_aigefs025_slot,
                    include_taf_shadow_slot=base_prob_engine.enable_intl_taf_anchor,
                    include_wn3_gee_slot=base_prob_engine.enable_wn3_gee_overlay,
                )
            bias_obs = rolling_bias_cache[ck]
            global_bias_obs = []
            seen_gk: set[tuple[str, Any]] = set()
            for other_icao, other_station in station_by_icao.items():
                o_tz = _get_zoneinfo(other_station.timezone)
                o_day = dec_time.astimezone(o_tz).date()
                ok = (other_icao, ev.polarity.value, ev.local_date, o_day)
                if ok not in rolling_bias_cache:
                    rolling_bias_cache[ok] = build_daily_bias_observations_from_history(
                        station=other_station,
                        polarity=ev.polarity,
                        remark_tenths_enabled=ev.remark_tenths_enabled,
                        ensembles=[e for e in ens_by_icao.get(other_icao, ()) if _ensure_utc(e.ingested_at_utc) < dec_time],
                        metars=[m for m in metars_by_icao.get(other_icao, ()) if _metar_available_at_utc(m) < dec_time],
                        before_local_date=ev.local_date,
                        window_days=base_prob_engine.bias_window_days,
                        decision_time_utc=dec_time,
                        use_regional_nwp_weights=base_prob_engine.use_regional_nwp_weights,
                        regional_nwp_weights=base_prob_engine.regional_nwp_weights,
                        use_shadow_phys_ai=base_prob_engine.use_shadow_phys_ai,
                        regional_family_weights=base_prob_engine.regional_family_weights,
                        shadow_model_weights=base_prob_engine.shadow_model_weights,
                        use_family_variance=base_prob_engine.use_family_variance,
                        regional_het_var=base_prob_engine.regional_het_var,
                        regional_family_het_var=base_prob_engine.regional_family_het_var,
                        select_freshest_premarket=base_prob_engine.use_freshest_premarket_bias,
                        enable_phase0_drop1_cleanup=base_prob_engine.enable_phase0_drop1_cleanup,
                        enable_ncep_aigefs025_slot=base_prob_engine.enable_ncep_aigefs025_slot,
                        include_taf_shadow_slot=base_prob_engine.enable_intl_taf_anchor,
                        include_wn3_gee_slot=base_prob_engine.enable_wn3_gee_overlay,
                    )
                for b_item in rolling_bias_cache[ok]:
                    gk = (other_icao, b_item.local_date)
                    if gk not in seen_gk:
                        seen_gk.add(gk)
                        global_bias_obs.append(b_item)

        clock = VirtualClock(dec_time)
        try:
            if mos_provider is not None and mos_provider.is_station_covered(ev.station.icao):
                snap = mos_provider.compute_probabilities(
                    station=ev.station,
                    event=ev,
                    ensemble=ens,
                    recent_bias_obs=bias_obs,
                    intraday_metars=station_metars,
                    clock=clock,
                    strict_temporal=strict_temporal,
                )
            else:
                snap = base_prob_engine.compute_probabilities(
                    station=ev.station,
                    event=ev,
                    ensemble=ens,
                    recent_bias_obs=bias_obs,
                    intraday_metars=station_metars,
                    clock=clock,
                    model_version=model_rec.model_version,
                    strict_temporal=strict_temporal,
                    global_bias_obs=global_bias_obs,
                )
        except TemporalIntegrityError:
            raise
        except (ValueError, ZoneInfoNotFoundError):
            return None, local_day_metars

        if prob_cache is not None:
            prob_cache[shared_key] = snap
        return snap, local_day_metars

    total_ev = max(1, len(target_events))
    for idx_ev, ev in enumerate(target_events, start=1):
        ev_tz = event_tz_by_id[ev.event_id]
        icao_ev = ev.station.icao.strip().upper()
        day_m = [
            m
            for m in metars_by_icao.get(icao_ev, ())
            if _ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == ev.local_date
            and _metar_available_at_utc(m) <= end_utc
        ]
        if not day_m:
            continue
        first_m_ts = min(_metar_available_at_utc(m) for m in day_m)
        midday_cutoff = datetime(
            ev.local_date.year, ev.local_date.month, ev.local_date.day, 12, 30, tzinfo=ev_tz
        ).astimezone(timezone.utc)

        state: dict[str, tuple[datetime, str, float | None, float | None, float | None, bool]] = {}
        pm_choice: tuple[datetime, dict[str, OrderBookSnapshot]] | None = None
        intra_choice: tuple[datetime, dict[str, OrderBookSnapshot]] | None = None
        n_b = len(ev.buckets)
        for ts_u, bid_id, tid, b_bid, b_ask, mid, st in ob_rows_by_ev.get(ev.event_id, ()):
            state[bid_id] = (ts_u, tid, b_bid, b_ask, mid, st)
            if len(state) < n_b:
                continue
            if ts_u < first_m_ts:
                lbooks = _make_light_books(ev, state)
                if extract_market_probs(ev, lbooks, reference_utc=ts_u, max_book_age_seconds=3600.0) is not None:
                    pm_choice = (ts_u, lbooks)
            elif ts_u <= midday_cutoff:
                lbooks = _make_light_books(ev, state)
                if extract_market_probs(ev, lbooks, reference_utc=ts_u, max_book_age_seconds=3600.0) is not None:
                    intra_choice = (ts_u, lbooks)

        if pm_choice is not None:
            pm_ts, pm_books = pm_choice
            dec_t = pm_ts + timedelta(milliseconds=1)
            snap, m_cnt = _compute_snap_for_time(ev, ev_tz, dec_t)
            if snap is not None and m_cnt == 0:
                premarket_obs_list.append(
                    ForecastEvalObservation(
                        event=ev,
                        prob_snapshot=snap,
                        books=pm_books,
                        captured_at_utc=dec_t,
                        metar_count_local_day=0,
                    )
                )

        if intra_choice is not None:
            in_ts, in_books = intra_choice
            dec_t = in_ts + timedelta(milliseconds=1)
            snap, m_cnt = _compute_snap_for_time(ev, ev_tz, dec_t)
            if snap is not None:
                decision_obs_list.append(
                    ForecastEvalObservation(
                        event=ev,
                        prob_snapshot=snap,
                        books=in_books,
                        captured_at_utc=dec_t,
                        metar_count_local_day=m_cnt,
                    )
                )

        if progress_cb is not None and (idx_ev % max(1, total_ev // 10) == 0 or idx_ev == total_ev):
            progress_cb(
                {
                    "stage": "simulating",
                    "label": f"Brain-Only: {idx_ev} / {total_ev} events",
                    "current": idx_ev,
                    "total": total_ev,
                    "pct": 25 + int(70 * (idx_ev / total_ev)),
                }
            )

    is_ml_model = mos_provider is not None or is_ml_mos_model(model_rec)
    covered_stations: set[str] | None = None
    if is_ml_model:
        if mos_model is not None and getattr(mos_model, "covered_stations", None):
            covered_stations = {str(s).strip().upper() for s in mos_model.covered_stations}
        elif isinstance((model_rec.config_json or {}).get("covered_stations"), list):
            covered_stations = {str(s).strip().upper() for s in model_rec.config_json["covered_stations"]}

    premarket_metrics = compute_brain_slice_metrics(
        label="premarket",
        observations=premarket_obs_list,
        winning_idx_by_event=winning_idx_by_event,
        train_end_utc=model_rec.train_end_utc,
    )
    decision_metrics = compute_brain_slice_metrics(
        label="decision_entry",
        observations=decision_obs_list,
        winning_idx_by_event=entry_winning_idx_by_event,
        train_end_utc=model_rec.train_end_utc,
    )
    ml_cov_premarket = (
        compute_brain_slice_metrics(
            label="ml_covered_premarket",
            observations=premarket_obs_list,
            winning_idx_by_event=winning_idx_by_event,
            train_end_utc=model_rec.train_end_utc,
            allowed_stations=covered_stations,
        )
        if covered_stations
        else None
    )
    ml_cov_decision = (
        compute_brain_slice_metrics(
            label="ml_covered_decision_entry",
            observations=decision_obs_list,
            winning_idx_by_event=entry_winning_idx_by_event,
            train_end_utc=model_rec.train_end_utc,
            allowed_stations=covered_stations,
        )
        if covered_stations
        else None
    )
    primary_slice_name: Literal["premarket", "decision_entry"] = (
        "premarket"
        if (premarket_metrics.market_sample_count > 0 or decision_metrics.market_sample_count == 0)
        else "decision_entry"
    )
    primary_brain = premarket_metrics if primary_slice_name == "premarket" else decision_metrics
    brier_score = (
        premarket_metrics.model_brier
        if premarket_metrics.model_brier is not None
        else (decision_metrics.model_brier if decision_metrics.model_brier is not None else 0.0)
    )
    log_loss = (
        premarket_metrics.model_log_loss
        if premarket_metrics.model_log_loss is not None
        else decision_metrics.model_log_loss
    )
    strategy_metrics = compute_strategy_contour_metrics(
        clvs=[],
        fills=[],
        positions=[],
        equity_points=[(start_utc, strategy_rec.reference_bankroll), (end_utc, strategy_rec.reference_bankroll)],
        initial_bankroll=strategy_rec.reference_bankroll,
        final_equity=strategy_rec.reference_bankroll,
        max_drawdown_usd=0.0,
        net_return_pct=0.0,
    )
    gates = evaluate_replay_gates(
        primary_brain=primary_brain,
        strategy=strategy_metrics,
        fill_rate=0.0,
        trade_count=0,
        min_sub_markout_samples=3,
    )
    diagnostics = ReplayDiagnostics(
        replay_mode="brain_only",
        primary_brain_slice=primary_slice_name,
        is_ml_model=is_ml_model,
        train_end_utc=model_rec.train_end_utc,
        premarket=premarket_metrics,
        decision_entry=decision_metrics,
        ml_covered_premarket=ml_cov_premarket,
        ml_covered_decision_entry=ml_cov_decision,
        strategy=strategy_metrics,
        gates=gates,
    )
    summary = ExperimentRunSummary(
        run_id=run_id,
        model_version=model_rec.model_version,
        strategy_version=strategy_rec.strategy_version,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        brier_score=brier_score,
        log_loss=log_loss,
        sharpe_ratio=0.0,
        avg_clv=0.0,
        fill_rate=0.0,
        trade_count=0,
        max_drawdown_usd=0.0,
        net_pnl_usd=0.0,
        net_return_pct=0.0,
        is_promoted=False,
        created_at_utc=end_utc,
        diagnostics=diagnostics.model_dump(mode="json"),
    )
    return ExperimentReplayResult(
        summary=summary,
        trade_log=[],
        equity_curve=[],
        order_count=0,
        filled_order_count=0,
        sharpe_ratio=0.0,
    )


async def _execute_replay_isolated(
    *,
    events: list[WeatherEvent],
    model_rec: ModelVersionRecord,
    strategy_rec: StrategyVersionRecord,
    books: Sequence[OrderBookSnapshot] = (),
    ensembles: list[EnsembleSnapshot],
    metars: list[MetarObservation],
    dataset_start_utc: datetime,
    dataset_end_utc: datetime,
    decision_times: list[datetime] | None,
    strict_temporal: bool,
    mos_model: QuantileMosModel | None,
    recent_bias_by_station: Mapping[str, Sequence[DailyBiasObservation]] | None,
    prior_ensembles: Sequence[EnsembleSnapshot] = (),
    prior_metars: Sequence[MetarObservation] = (),
    progress_cb: ReplayProgressCallback | None = None,
    prob_cache: Any = None,
    book_scan: OrderBookMetadataScan | None = None,
    book_chunk_iter_fn: Callable[[Sequence[datetime]], Iterator[tuple[int, int, list[OrderBookSnapshot]]]] | None = None,
    replay_mode: Literal["full", "fast", "brain_only"] = "full",
    prob_cache_dir: Path | str | None = None,
) -> ExperimentReplayResult:
    start_utc = _ensure_utc(dataset_start_utc)
    end_utc = _ensure_utc(dataset_end_utc)

    # Sort all streams deterministically
    events_sorted = sorted(events, key=lambda e: e.event_id)
    use_streaming_books = book_scan is not None and book_chunk_iter_fn is not None
    books_sorted: list[OrderBookSnapshot] = (
        []
        if use_streaming_books
        else sorted(
            books,
            key=lambda b: (_ensure_utc(b.ingested_at_utc), b.event_id, b.bucket_id, b.token_id),
        )
    )
    ensembles_sorted = sorted(
        ensembles,
        key=lambda e: (_ensure_utc(e.ingested_at_utc), e.event_id),
    )
    metars_sorted = sorted(
        metars,
        key=lambda m: (
            _metar_available_at_utc(m),
            _ensure_utc(m.ingested_at_utc),
            _ensure_utc(m.observed_at_utc),
            m.station_icao,
            m.raw_report,
        ),
    )

    run_id = _deterministic_run_id(
        model_version=model_rec.model_version,
        strategy_version=strategy_rec.strategy_version,
        dataset_start_utc=start_utc,
        dataset_end_utc=end_utc,
        events=events_sorted,
        books=books_sorted,
        ensembles=ensembles_sorted,
        metars=metars_sorted,
        book_count=book_scan.row_count if use_streaming_books and book_scan is not None else None,
        book_stamps_sha256=(
            book_scan.book_stamps_sha256 if use_streaming_books and book_scan is not None else None
        ),
        replay_mode=replay_mode,
    )

    owned_disk_cache: DiskProbabilityCache | None = None
    if replay_mode in ("fast", "brain_only") and prob_cache is None:
        owned_disk_cache = DiskProbabilityCache(
            model_rec,
            cache_dir=prob_cache_dir if prob_cache_dir is not None else DEFAULT_PROB_CACHE_DIR,
        )
        owned_disk_cache.load()
        prob_cache = owned_disk_cache

    if replay_mode == "brain_only":
        try:
            return await _execute_brain_only_replay(
                events_sorted=events_sorted,
                model_rec=model_rec,
                strategy_rec=strategy_rec,
                books_sorted=books_sorted,
                ensembles_sorted=ensembles_sorted,
                metars_sorted=metars_sorted,
                prior_ensembles=prior_ensembles,
                prior_metars=prior_metars,
                start_utc=start_utc,
                end_utc=end_utc,
                strict_temporal=strict_temporal,
                mos_model=mos_model,
                recent_bias_by_station=recent_bias_by_station,
                progress_cb=progress_cb,
                prob_cache=prob_cache,
                book_scan=book_scan,
                run_id=run_id,
            )
        finally:
            if owned_disk_cache is not None:
                owned_disk_cache.flush()

    if decision_times is not None:
        ticks = sorted(_ensure_utc(t) for t in decision_times)
        if strict_temporal and ticks:
            max_tick = ticks[-1]
            if use_streaming_books:
                assert book_scan is not None
                if book_scan.max_ingested_at_utc is not None:
                    assert_before_decision(book_scan.max_ingested_at_utc, max_tick, label="orderbook")
            else:
                for b in books_sorted:
                    assert_before_decision(b.ingested_at_utc, max_tick, label="orderbook")
            for e in ensembles_sorted:
                assert_before_decision(e.ingested_at_utc, max_tick, label="ensemble")
            for m in metars_sorted:
                assert_before_decision(m.ingested_at_utc, max_tick, label="metar_ingested")
                assert_before_decision(m.observed_at_utc, max_tick, label="metar_observed")
    else:
        raw_stamps: set[datetime] = set()
        if use_streaming_books:
            assert book_scan is not None
            for ts in book_scan.unique_timestamps:
                raw_stamps.add(_ensure_utc(ts) + timedelta(milliseconds=1))
        else:
            for b in books_sorted:
                raw_stamps.add(_ensure_utc(b.ingested_at_utc) + timedelta(milliseconds=1))
        for e in ensembles_sorted:
            raw_stamps.add(_ensure_utc(e.ingested_at_utc) + timedelta(milliseconds=1))
        for m in metars_sorted:
            raw_stamps.add(_metar_available_at_utc(m) + timedelta(milliseconds=1))
        tick_step = timedelta(minutes=5) if replay_mode == "fast" else timedelta(seconds=60)
        ticks = _coalesce_replay_ticks(
            raw_stamps,
            max_uncoalesced=0 if replay_mode == "fast" else 250,
            min_step=tick_step,
        )

    iso_db = Database(":memory:")
    await iso_db.initialize()
    try:
        # Seed isolated DB with model, strategy, and events
        await iso_db.conn.execute(
            """
            INSERT OR IGNORE INTO model_versions (
                model_version, model_type, description, feature_schema_hash,
                train_start_utc, train_end_utc, brier_score, pinball_loss,
                config_json, is_active, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_rec.model_version,
                model_rec.model_type,
                model_rec.description,
                model_rec.feature_schema_hash,
                model_rec.train_start_utc.isoformat() if model_rec.train_start_utc else None,
                model_rec.train_end_utc.isoformat() if model_rec.train_end_utc else None,
                model_rec.brier_score,
                model_rec.pinball_loss,
                json.dumps(model_rec.config_json),
                1,
                _ensure_utc(model_rec.created_at_utc).isoformat(),
            ),
        )
        await iso_db.conn.commit()
        for event in events_sorted:
            await iso_db.upsert_weather_event(event)

        clock = VirtualClock(ticks[0] if ticks else start_utc)
        store = StrategyStore(iso_db)
        strat_params = StrategyParams.from_manifest(strategy_rec)
        executor = PaperExecutor(
            db=iso_db,
            clock=clock,
            store=store,
            strict_maker_fills=strat_params.strict_maker_fills,
            stale_feed_seconds=(
                float(strategy_rec.stale_feed_seconds)
                if strat_params.enforce_fresh_executor_books
                else None
            ),
        )
        engine = StrategyEngine(
            db=iso_db,
            executor=executor,
            clock=clock,
            manifest=strategy_rec,
            store=store,
        )
        await engine.initialize()

        base_prob_engine = _build_prob_engine(model_rec)
        mos_provider = (
            MosProbabilityProvider(mos_model=mos_model, baseline_engine=base_prob_engine)
            if mos_model is not None
            else None
        )

        book_idx = 0
        ens_idx = 0
        metar_idx = 0

        latest_books: dict[str, dict[str, OrderBookSnapshot]] = {}
        latest_ensembles: dict[str, EnsembleSnapshot] = {}
        latest_ensembles_by_station: dict[str, EnsembleSnapshot] = {}
        metars_by_station: dict[str, list[MetarObservation]] = {}
        ens_history_by_station: dict[str, list[EnsembleSnapshot]] = {}
        metar_history_by_station: dict[str, list[MetarObservation]] = {}
        prior_ens_sorted = sorted(
            (pe for pe in prior_ensembles if _ensure_utc(pe.ingested_at_utc) <= start_utc),
            key=lambda e: (_ensure_utc(e.ingested_at_utc), e.event_id),
        )
        for pe in prior_ens_sorted:
            icao_pe = pe.station_icao.strip().upper()
            ens_history_by_station.setdefault(icao_pe, []).append(pe)
            if pe.event_id:
                latest_ensembles[pe.event_id] = pe
            latest_ensembles_by_station[icao_pe] = pe

        prior_met_sorted = sorted(
            (pm for pm in prior_metars if _metar_available_at_utc(pm) <= start_utc),
            key=_metar_available_at_utc,
        )
        seed_cutoff_utc = start_utc - timedelta(hours=48)
        seen_live_metar_keys: set[tuple[str, datetime, str]] = set()
        for pm in prior_met_sorted:
            icao_pm = pm.station_icao.strip().upper()
            metar_history_by_station.setdefault(icao_pm, []).append(pm)
            if _metar_available_at_utc(pm) >= seed_cutoff_utc:
                mk = (icao_pm, _ensure_utc(pm.observed_at_utc), pm.raw_report)
                if mk not in seen_live_metar_keys:
                    seen_live_metar_keys.add(mk)
                    metars_by_station.setdefault(icao_pm, []).append(pm)

        seen_settle_metar_keys: set[tuple[str, datetime, str]] = set()
        all_metars_for_settlement: list[MetarObservation] = []
        for sm in (*prior_met_sorted, *metars_sorted):
            mk = (sm.station_icao.strip().upper(), _ensure_utc(sm.observed_at_utc), sm.raw_report)
            if mk not in seen_settle_metar_keys:
                seen_settle_metar_keys.add(mk)
                all_metars_for_settlement.append(sm)
        all_metars_for_settlement.sort(key=_metar_available_at_utc)
        settlement_metars_by_icao = _group_routine_metars_by_station(all_metars_for_settlement)
        metars_sorted_by_icao = _group_routine_metars_by_station(metars_sorted)
        ens_cover_cache: dict[tuple[int, Any, str], bool] = {}
        rolling_bias_cache: dict[tuple[str, Any, Any], list[DailyBiasObservation]] = {}
        station_by_icao: dict[str, Any] = {
            ev.station.icao.strip().upper(): ev.station for ev in events_sorted
        }
        latest_probs: dict[str, EventProbabilitySnapshot] = {}
        latest_wn3_ready: dict[str, bool] = {}
        last_prob_input_stamp: dict[str, tuple[datetime | None, int]] = {}
        premarket_eval: dict[str, ForecastEvalObservation] = {}
        premarket_model_only: dict[str, ForecastEvalObservation] = {}
        decision_entry_evals: list[ForecastEvalObservation] = []
        seen_entry_order_ids: set[str] = set()
        decision_order_evals: list[ForecastEvalObservation] = []
        event_tz_by_id: dict[str, Any] = {}
        for ev in events_sorted:
            try:
                event_tz_by_id[ev.event_id] = ZoneInfo(ev.station.timezone)
            except Exception:
                event_tz_by_id[ev.event_id] = timezone.utc

        equity_curve: list[ReplayEquityPoint] = [
            ReplayEquityPoint(
                timestamp_utc=ticks[0] if ticks else start_utc,
                equity_usd=strategy_rec.reference_bankroll,
                realized_pnl_usd=0.0,
                unrealized_pnl_usd=0.0,
            )
        ]
        peak_equity = strategy_rec.reference_bankroll
        max_drawdown = 0.0
        close_by_event = {e.event_id: settlement_close_utc(e) for e in events_sorted}
        events_by_icao: dict[str, list[str]] = {}
        for ev in events_sorted:
            events_by_icao.setdefault(ev.station.icao.upper(), []).append(ev.event_id)
        checked_close_events: set[str] = set()
        total_ticks = len(ticks)
        progress_step = max(1, total_ticks // 50) if total_ticks > 0 else 1
        if progress_cb is not None:
            progress_cb(
                {
                    "stage": "simulating",
                    "label": f"Simulating 0 / {total_ticks} ticks",
                    "current": 0,
                    "total": total_ticks,
                    "pct": 15,
                }
            )

        chunk_iter = (
            iter(book_chunk_iter_fn(ticks))
            if use_streaming_books and book_chunk_iter_fn is not None
            else iter(((0, len(ticks), books_sorted),))
        )
        event_by_id = {ev.event_id: ev for ev in events_sorted}
        resting_event_ids: set[str] = set()
        resting_by_bucket: dict[tuple[str, str], list[MakerOrder]] = {}

        async def _sync_resting_event(ev_id: str) -> None:
            for k in [k for k in resting_by_bucket if k[0] == ev_id]:
                del resting_by_bucket[k]
            cur_orders = await store.list_resting_orders(ev_id)
            if cur_orders:
                resting_event_ids.add(ev_id)
                for ro in cur_orders:
                    resting_by_bucket.setdefault((ev_id, ro.bucket_id), []).append(ro)
            else:
                resting_event_ids.discard(ev_id)

        chunk_i1 = 0
        chunk_books: Sequence[OrderBookSnapshot] = ()
        book_idx = 0

        for tick_idx, tick_time in enumerate(ticks, start=1):
            tick_pos = tick_idx - 1
            while tick_pos >= chunk_i1:
                _ci0, chunk_i1, chunk_books = next(chunk_iter)
                book_idx = 0
            clock.set(tick_time)
            dirty_events: set[str] = set()
            metar_arrived = False

            while book_idx < len(chunk_books) and _ensure_utc(chunk_books[book_idx].ingested_at_utc) < tick_time:
                b = chunk_books[book_idx]
                assert_before_decision(b.ingested_at_utc, tick_time, label="orderbook")
                latest_books.setdefault(b.event_id, {})[b.bucket_id] = b
                dirty_events.add(b.event_id)
                if replay_mode == "fast":
                    resting_sub = resting_by_bucket.get((b.event_id, b.bucket_id))
                    if resting_sub:
                        crossed = False
                        for r_ord in resting_sub:
                            if r_ord.side == "BUY":
                                eff_ask = (
                                    (round(1.0 - b.best_bid, 6) if b.best_bid is not None else None)
                                    if r_ord.outcome_side == "NO" and b.token_id != r_ord.token_id
                                    else b.best_ask
                                )
                                if eff_ask is not None and eff_ask <= r_ord.limit_price + _EPS:
                                    crossed = True
                                    break
                            else:
                                eff_bid = (
                                    (round(1.0 - b.best_ask, 6) if b.best_ask is not None else None)
                                    if r_ord.outcome_side == "NO" and b.token_id != r_ord.token_id
                                    else b.best_bid
                                )
                                if eff_bid is not None and eff_bid >= r_ord.limit_price - _EPS:
                                    crossed = True
                                    break
                        if not crossed:
                            executor.observe_passive_book(b)
                        else:
                            ev_sub = event_by_id.get(b.event_id)
                            b_time = _ensure_utc(b.ingested_at_utc) + timedelta(milliseconds=1)
                            if ev_sub is not None and b_time <= tick_time:
                                executor.register_event(ev_sub)
                                clock.set(b_time)
                                b_meta = next((bk for bk in ev_sub.buckets if bk.bucket_id == b.bucket_id), None)
                                for r_ord in list(resting_sub):
                                    max_age = strat_params.max_order_age_minutes
                                    if (
                                        max_age is not None
                                        and (b_time - _ensure_utc(r_ord.created_at_utc)).total_seconds()
                                        > max_age * 60.0 + _EPS
                                    ):
                                        await executor.cancel_order(r_ord.order_id)
                                        continue
                                    if r_ord.side == "BUY":
                                        eff_b = (
                                            derive_no_book(b, no_token_id=b_meta.no_token_id if b_meta else None)
                                            if r_ord.outcome_side == "NO"
                                            else b
                                        )
                                        crash_thr = strat_params.crash_cancel_ask_threshold
                                        drop_ratio = strat_params.crash_cancel_drop_ratio
                                        if eff_b.best_ask is not None and (
                                            (r_ord.limit_price >= 0.06 - _EPS and eff_b.best_ask <= crash_thr + _EPS)
                                            or (drop_ratio is not None and eff_b.best_ask <= r_ord.limit_price * drop_ratio + _EPS)
                                        ):
                                            await executor.cancel_order(r_ord.order_id)
                                sub_fills = await executor.on_book(b)
                                await _sync_resting_event(b.event_id)
                                sub_buys = [sf for sf in sub_fills if sf.side == "BUY"]
                                if sub_buys:
                                    ev_prob_sub = latest_probs.get(b.event_id)
                                    if ev_prob_sub is not None:
                                        ev_tz_s = event_tz_by_id[b.event_id]
                                        icao_s = ev_sub.station.icao.upper()
                                        loc_mets = sum(
                                            1
                                            for m in metars_by_station.get(icao_s, [])
                                            if m.is_routine
                                            and not m.raw_report.strip().upper().startswith("SPECI")
                                            and _ensure_utc(m.observed_at_utc) < b_time
                                            and _ensure_utc(m.observed_at_utc).astimezone(ev_tz_s).date() == ev_sub.local_date
                                        )
                                        snap_books = dict(latest_books.get(b.event_id, {}))
                                        for sf in sub_buys:
                                            if sf.order_id not in seen_entry_order_ids:
                                                seen_entry_order_ids.add(sf.order_id)
                                                decision_entry_evals.append(
                                                    ForecastEvalObservation(
                                                        event=ev_sub,
                                                        prob_snapshot=ev_prob_sub,
                                                        books=snap_books,
                                                        captured_at_utc=b_time,
                                                        metar_count_local_day=loc_mets,
                                                    )
                                                )
                book_idx += 1
            clock.set(tick_time)

            while ens_idx < len(ensembles_sorted) and _ensure_utc(ensembles_sorted[ens_idx].ingested_at_utc) < tick_time:
                e = ensembles_sorted[ens_idx]
                assert_before_decision(e.ingested_at_utc, tick_time, label="ensemble")
                latest_ensembles[e.event_id] = e
                icao_up = e.station_icao.upper()
                latest_ensembles_by_station[icao_up] = e
                ens_history_by_station.setdefault(icao_up, []).append(e)
                dirty_events.add(e.event_id)
                for ev_id in events_by_icao.get(icao_up, ()):
                    dirty_events.add(ev_id)
                ens_idx += 1

            while metar_idx < len(metars_sorted) and _metar_available_at_utc(metars_sorted[metar_idx]) < tick_time:
                m = metars_sorted[metar_idx]
                assert_before_decision(m.ingested_at_utc, tick_time, label="metar_ingested")
                if strict_temporal:
                    assert_before_decision(m.observed_at_utc, tick_time, label="metar_observed")
                icao_m = m.station_icao.upper()
                mk = (icao_m, _ensure_utc(m.observed_at_utc), m.raw_report)
                if mk not in seen_live_metar_keys:
                    seen_live_metar_keys.add(mk)
                    metars_by_station.setdefault(icao_m, []).append(m)
                    metar_history_by_station.setdefault(icao_m, []).append(m)
                for ev_id in events_by_icao.get(icao_m, ()):
                    dirty_events.add(ev_id)
                metar_arrived = True
                metar_idx += 1

            newly_expired = [
                ev
                for ev in events_sorted
                if ev.event_id not in checked_close_events and tick_time >= close_by_event[ev.event_id]
            ]
            for ev in newly_expired:
                checked_close_events.add(ev.event_id)
                dirty_events.add(ev.event_id)

            for event in events_sorted:
                if event.event_id not in dirty_events:
                    continue
                ev_tz = event_tz_by_id[event.event_id]
                icao_ev = event.station.icao.upper()
                ens = _select_freshest_ensemble(
                    event,
                    latest_ensembles.get(event.event_id),
                    latest_ensembles_by_station.get(icao_ev),
                    ev_tz,
                    cover_cache=ens_cover_cache,
                )
                if ens is None:
                    continue

                station_metars = [
                    m
                    for m in metars_by_station.get(icao_ev, [])
                    if _ensure_utc(m.observed_at_utc) < tick_time
                ]
                tick_local_day = tick_time.astimezone(ev_tz).date()
                prob_key = (_ensure_utc(ens.ingested_at_utc), len(station_metars), tick_local_day)
                if last_prob_input_stamp.get(event.event_id) != prob_key:
                    shared_key = (model_rec.model_version, event.event_id, *prob_key)
                    if prob_cache is not None and shared_key in prob_cache:
                        latest_probs[event.event_id] = prob_cache[shared_key].model_copy(
                            update={"computed_at_utc": tick_time}
                        )
                        last_prob_input_stamp[event.event_id] = prob_key
                        if base_prob_engine.enable_wn3_gee_overlay:
                            latest_wn3_ready[event.event_id] = (
                                extract_wn3_gee_extreme_c(
                                    ens,
                                    event.local_date,
                                    event.station.timezone,
                                    event.polarity,
                                    decision_time_utc=tick_time,
                                )
                                is not None
                            )
                    else:
                        if recent_bias_by_station is not None:
                            bias_obs: Sequence[DailyBiasObservation] = recent_bias_by_station.get(icao_ev, ())
                            global_bias_obs = [
                                obs
                                for obs_list in recent_bias_by_station.values()
                                for obs in obs_list
                            ]
                        else:
                            cache_key = (icao_ev, event.polarity.value, event.local_date, tick_local_day)
                            if cache_key not in rolling_bias_cache:
                                rolling_bias_cache[cache_key] = build_daily_bias_observations_from_history(
                                    station=event.station,
                                    polarity=event.polarity,
                                    remark_tenths_enabled=event.remark_tenths_enabled,
                                    ensembles=ens_history_by_station.get(icao_ev, ()),
                                    metars=metar_history_by_station.get(icao_ev, ()),
                                    before_local_date=event.local_date,
                                    window_days=base_prob_engine.bias_window_days,
                                    decision_time_utc=tick_time,
                                    use_regional_nwp_weights=base_prob_engine.use_regional_nwp_weights,
                                    regional_nwp_weights=base_prob_engine.regional_nwp_weights,
                                    use_shadow_phys_ai=base_prob_engine.use_shadow_phys_ai,
                                    regional_family_weights=base_prob_engine.regional_family_weights,
                                    shadow_model_weights=base_prob_engine.shadow_model_weights,
                                    use_family_variance=base_prob_engine.use_family_variance,
                                    regional_het_var=base_prob_engine.regional_het_var,
                                    regional_family_het_var=base_prob_engine.regional_family_het_var,
                                    select_freshest_premarket=base_prob_engine.use_freshest_premarket_bias,
                                    enable_phase0_drop1_cleanup=base_prob_engine.enable_phase0_drop1_cleanup,
                                    enable_ncep_aigefs025_slot=base_prob_engine.enable_ncep_aigefs025_slot,
                                    include_taf_shadow_slot=base_prob_engine.enable_intl_taf_anchor,
                                    include_wn3_gee_slot=base_prob_engine.enable_wn3_gee_overlay,
                                )
                            bias_obs = rolling_bias_cache[cache_key]
                            # Hierarchical cross-station pool strictly prior to tick_time
                            global_bias_obs = []
                            seen_gk: set[tuple[str, Any]] = set()
                            for other_icao, other_station in station_by_icao.items():
                                o_tz = _get_zoneinfo(other_station.timezone)
                                o_day = tick_time.astimezone(o_tz).date()
                                ok = (other_icao, event.polarity.value, event.local_date, o_day)
                                if ok not in rolling_bias_cache:
                                    rolling_bias_cache[ok] = build_daily_bias_observations_from_history(
                                        station=other_station,
                                        polarity=event.polarity,
                                        remark_tenths_enabled=event.remark_tenths_enabled,
                                        ensembles=ens_history_by_station.get(other_icao, ()),
                                        metars=metar_history_by_station.get(other_icao, ()),
                                        before_local_date=event.local_date,
                                        window_days=base_prob_engine.bias_window_days,
                                        decision_time_utc=tick_time,
                                        use_regional_nwp_weights=base_prob_engine.use_regional_nwp_weights,
                                        regional_nwp_weights=base_prob_engine.regional_nwp_weights,
                                        use_shadow_phys_ai=base_prob_engine.use_shadow_phys_ai,
                                        regional_family_weights=base_prob_engine.regional_family_weights,
                                        shadow_model_weights=base_prob_engine.shadow_model_weights,
                                        use_family_variance=base_prob_engine.use_family_variance,
                                        regional_het_var=base_prob_engine.regional_het_var,
                                        regional_family_het_var=base_prob_engine.regional_family_het_var,
                                        select_freshest_premarket=base_prob_engine.use_freshest_premarket_bias,
                                        enable_phase0_drop1_cleanup=base_prob_engine.enable_phase0_drop1_cleanup,
                                        enable_ncep_aigefs025_slot=base_prob_engine.enable_ncep_aigefs025_slot,
                                        include_taf_shadow_slot=base_prob_engine.enable_intl_taf_anchor,
                                        include_wn3_gee_slot=base_prob_engine.enable_wn3_gee_overlay,
                                    )
                                for b_item in rolling_bias_cache[ok]:
                                    gk = (other_icao, b_item.local_date)
                                    if gk not in seen_gk:
                                        seen_gk.add(gk)
                                        global_bias_obs.append(b_item)
                        try:
                            if mos_provider is not None and mos_provider.is_station_covered(event.station.icao):
                                snap = mos_provider.compute_probabilities(
                                    station=event.station,
                                    event=event,
                                    ensemble=ens,
                                    recent_bias_obs=bias_obs,
                                    intraday_metars=station_metars,
                                    clock=clock,
                                    strict_temporal=strict_temporal,
                                )
                                if snap.model_version != model_rec.model_version:
                                    snap = snap.model_copy(
                                        update={
                                            "model_version": model_rec.model_version,
                                            "buckets": [
                                                b.model_copy(update={"model_version": model_rec.model_version})
                                                for b in snap.buckets
                                            ],
                                        }
                                    )
                            else:
                                snap = base_prob_engine.compute_probabilities(
                                    station=event.station,
                                    event=event,
                                    ensemble=ens,
                                    recent_bias_obs=bias_obs,
                                    intraday_metars=station_metars,
                                    clock=clock,
                                    model_version=model_rec.model_version,
                                    strict_temporal=strict_temporal,
                                    global_bias_obs=global_bias_obs,
                                )
                        except TemporalIntegrityError:
                            raise
                        except (ValueError, ZoneInfoNotFoundError):
                            continue
                        latest_probs[event.event_id] = snap
                        last_prob_input_stamp[event.event_id] = prob_key
                        if base_prob_engine.enable_wn3_gee_overlay:
                            latest_wn3_ready[event.event_id] = (
                                extract_wn3_gee_extreme_c(
                                    ens,
                                    event.local_date,
                                    event.station.timezone,
                                    event.polarity,
                                    decision_time_utc=tick_time,
                                )
                                is not None
                            )
                        if prob_cache is not None:
                            prob_cache[shared_key] = snap

                event_prob = latest_probs.get(event.event_id)
                event_books = latest_books.get(event.event_id, {})
                if event_prob is not None and event_books:
                    if tick_time < close_by_event[event.event_id]:
                        ev_tz = event_tz_by_id[event.event_id]
                        local_day_metars = sum(
                            1
                            for m in station_metars
                            if m.is_routine
                            and not m.raw_report.strip().upper().startswith("SPECI")
                            and _ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == event.local_date
                        )
                        if local_day_metars == 0:
                            obs = ForecastEvalObservation(
                                event=event,
                                prob_snapshot=event_prob,
                                books=dict(event_books),
                                captured_at_utc=tick_time,
                                metar_count_local_day=0,
                            )
                            premarket_model_only[event.event_id] = obs
                            if (
                                extract_market_probs(
                                    event,
                                    event_books,
                                    reference_utc=tick_time,
                                    max_book_age_seconds=3600.0,
                                )
                                is not None
                            ):
                                premarket_eval[event.event_id] = obs
                    latest_routine = next(
                        (
                            m
                            for m in reversed(station_metars)
                            if m.is_routine and not m.raw_report.strip().upper().startswith("SPECI")
                        ),
                        None,
                    )
                    tick_res = await engine.tick_event(
                        event,
                        event_prob,
                        event_books,
                        latest_routine,
                        ensemble_ingested_at_utc=ens.ingested_at_utc,
                        wn3_overlay_enabled=bool(base_prob_engine.enable_wn3_gee_overlay),
                        wn3_coverage_ready=(
                            latest_wn3_ready.get(event.event_id)
                            if base_prob_engine.enable_wn3_gee_overlay
                            else None
                        ),
                    )
                    if (
                        tick_res.placed
                        or tick_res.cancelled
                        or tick_res.fills
                        or event.event_id in resting_event_ids
                    ):
                        await _sync_resting_event(event.event_id)
                    buy_fills_now = [f for f in tick_res.fills if f.side == "BUY"]
                    new_entry_order_ids: list[str] = []
                    for f in buy_fills_now:
                        if f.order_id not in seen_entry_order_ids:
                            seen_entry_order_ids.add(f.order_id)
                            new_entry_order_ids.append(f.order_id)
                    if new_entry_order_ids:
                        ev_tz = event_tz_by_id[event.event_id]
                        local_day_metars = sum(
                            1
                            for m in station_metars
                            if m.is_routine
                            and not m.raw_report.strip().upper().startswith("SPECI")
                            and _ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == event.local_date
                        )
                        book_copy = dict(event_books)
                        for _ in new_entry_order_ids:
                            decision_entry_evals.append(
                                ForecastEvalObservation(
                                    event=event,
                                    prob_snapshot=event_prob,
                                    books=book_copy,
                                    captured_at_utc=tick_time,
                                    metar_count_local_day=local_day_metars,
                                )
                            )
                    elif any(o.side == "BUY" for o in tick_res.placed):
                        ev_tz = event_tz_by_id[event.event_id]
                        local_day_metars = sum(
                            1
                            for m in station_metars
                            if m.is_routine
                            and not m.raw_report.strip().upper().startswith("SPECI")
                            and _ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == event.local_date
                        )
                        decision_order_evals.append(
                            ForecastEvalObservation(
                                event=event,
                                prob_snapshot=event_prob,
                                books=dict(event_books),
                                captured_at_utc=tick_time,
                                metar_count_local_day=local_day_metars,
                            )
                        )

            if metar_arrived or newly_expired:
                settled_cnt = await _settle_expired_events(
                    store,
                    events_sorted,
                    all_metars_for_settlement,
                    tick_time,
                    metars_by_station=settlement_metars_by_icao,
                )
                if settled_cnt > 0 and resting_event_ids:
                    for r_ev_id in list(resting_event_ids):
                        await _sync_resting_event(r_ev_id)

            portfolio = await engine.portfolio(model_version=model_rec.model_version)
            peak_equity = max(peak_equity, portfolio.equity_usd)
            max_drawdown = max(max_drawdown, peak_equity - portfolio.equity_usd)
            equity_curve.append(
                ReplayEquityPoint(
                    timestamp_utc=tick_time,
                    equity_usd=round(portfolio.equity_usd, 6),
                    realized_pnl_usd=round(portfolio.realized_pnl_usd, 6),
                    unrealized_pnl_usd=round(portfolio.unrealized_pnl_usd, 6),
                )
            )
            if progress_cb is not None and (tick_idx % progress_step == 0 or tick_idx == total_ticks):
                progress_cb(
                    {
                        "stage": "simulating",
                        "label": f"Tick {tick_idx} / {total_ticks}",
                        "current": tick_idx,
                        "total": total_ticks,
                        "pct": 15 + int(80 * (tick_idx / max(1, total_ticks))),
                    }
                )

        if progress_cb is not None:
            progress_cb(
                {
                    "stage": "finalizing",
                    "label": "Computing metrics & saving...",
                    "current": total_ticks,
                    "total": total_ticks,
                    "pct": 97,
                }
            )

        # Final settlement check at dataset_end_utc
        clock.set(end_utc)
        await _settle_expired_events(
            store,
            events_sorted,
            all_metars_for_settlement,
            end_utc,
            metars_by_station=settlement_metars_by_icao,
        )

        final_portfolio = await engine.portfolio(model_version=model_rec.model_version)
        peak_equity = max(peak_equity, final_portfolio.equity_usd)
        max_drawdown = max(max_drawdown, peak_equity - final_portfolio.equity_usd)

        orders = await store.list_orders(limit=100_000)
        fills = await store.list_fills(limit=100_000)
        clvs = await store.list_clv(limit=100_000)
        all_positions = await store.list_positions()

        # Chronological sort for deterministic ID normalization
        orders_chron = sorted(
            orders,
            key=lambda o: (_ensure_utc(o.created_at_utc), o.event_id, o.bucket_id, o.side, o.limit_price),
        )
        fills_chron = sorted(
            fills,
            key=lambda f: (_ensure_utc(f.filled_at_utc), f.event_id, f.bucket_id, f.side, f.fill_price),
        )

        order_id_map: dict[str, str] = {}
        for idx, o in enumerate(orders_chron, start=1):
            order_id_map[o.order_id] = f"ord-{idx:04d}"

        trade_log: list[ReplayTradeEntry] = []
        filled_order_ids: set[str] = set()
        for idx, f in enumerate(fills_chron, start=1):
            filled_order_ids.add(f.order_id)
            trade_log.append(
                ReplayTradeEntry(
                    trade_id=f"trd-{idx:04d}",
                    order_id=order_id_map.get(f.order_id, f.order_id),
                    event_id=f.event_id,
                    station_icao=f.station_icao,
                    bucket_id=f.bucket_id,
                    side=f.side,
                    outcome_side=f.outcome_side,
                    fill_price=round(f.fill_price, 6),
                    fill_shares=round(f.fill_shares, 6),
                    fill_usd=round(f.fill_usd, 6),
                    fee_usd=round(f.fee_usd, 6),
                    is_maker=f.is_maker,
                    expected_edge=f.expected_edge,
                    actual_edge=f.realized_edge,
                    model_version=f.model_version,
                    strategy_version=f.strategy_version,
                    filled_at_utc=_ensure_utc(f.filled_at_utc),
                )
            )

        expected_edges = [
            p.expected_edge for p in all_positions if p.expected_edge is not None
        ]
        actual_edges = [
            p.realized_edge for p in all_positions if p.realized_edge is not None
        ]
        avg_expected_edge = (
            round(sum(expected_edges) / len(expected_edges), 6) if expected_edges else None
        )
        avg_actual_edge = (
            round(sum(actual_edges) / len(actual_edges), 6) if actual_edges else None
        )
        sharpe_ratio = compute_equity_sharpe(equity_curve)

        denom_orders = len(orders_chron)
        fill_rate = round(len(filled_order_ids) / denom_orders, 6) if denom_orders > 0 else 0.0

        avg_clv = round(sum(c.clv for c in clvs) / len(clvs), 6) if clvs else 0.0
        legacy_brier = _compute_brier_score(
            events_sorted,
            latest_probs,
            all_metars_for_settlement,
            end_utc,
            metars_by_station=settlement_metars_by_icao,
        )
        legacy_log_loss = _compute_log_loss(
            events_sorted,
            latest_probs,
            all_metars_for_settlement,
            end_utc,
            metars_by_station=settlement_metars_by_icao,
        )

        net_pnl = round(final_portfolio.equity_usd - strategy_rec.reference_bankroll, 6)
        net_return_pct = (
            round((net_pnl / strategy_rec.reference_bankroll) * 100.0, 4)
            if strategy_rec.reference_bankroll > 0
            else 0.0
        )

        # Resolve winning Bucket indices strictly for fully covered & settled local days
        # (excludes truncated first-day partial archives and still-open current-day events)
        winning_idx_by_event: dict[str, int] = {}
        for event in events_sorted:
            close_utc = close_by_event[event.event_id]
            if end_utc < close_utc:
                continue
            ev_tz = event_tz_by_id[event.event_id]
            local_day_start_utc = datetime(
                event.local_date.year,
                event.local_date.month,
                event.local_date.day,
                0,
                0,
                tzinfo=ev_tz,
            ).astimezone(timezone.utc)
            if start_utc > local_day_start_utc + timedelta(hours=2):
                continue
            win_idx = _resolve_winning_bucket_index(
                event, metars_sorted, end_utc, metars_by_station=metars_sorted_by_icao
            )
            if win_idx is not None:
                winning_idx_by_event[event.event_id] = win_idx

        entry_winning_idx_by_event: dict[str, int] = dict(winning_idx_by_event)
        if prior_metars:
            for event in events_sorted:
                if event.event_id in entry_winning_idx_by_event:
                    continue
                if end_utc < close_by_event[event.event_id]:
                    continue
                ev_tz = event_tz_by_id[event.event_id]
                icao_up = event.station.icao.strip().upper()
                day_routine_count = sum(
                    1
                    for m in settlement_metars_by_icao.get(icao_up, ())
                    if _ensure_utc(m.observed_at_utc).astimezone(ev_tz).date() == event.local_date
                )
                if day_routine_count >= 6:
                    win_idx = _resolve_winning_bucket_index(
                        event,
                        all_metars_for_settlement,
                        end_utc,
                        metars_by_station=settlement_metars_by_icao,
                    )
                    if win_idx is not None:
                        entry_winning_idx_by_event[event.event_id] = win_idx

        # Honest Premarket slice (only 0 local-day METARs observations; never leaks intraday)
        premarket_obs_list: list[ForecastEvalObservation] = []
        for event in events_sorted:
            obs = premarket_eval.get(event.event_id) or premarket_model_only.get(event.event_id)
            if obs is not None:
                premarket_obs_list.append(obs)

        decision_obs_list = decision_entry_evals if decision_entry_evals else decision_order_evals

        is_ml_model = mos_provider is not None or is_ml_mos_model(model_rec)
        covered_stations: set[str] | None = None
        if is_ml_model:
            if mos_model is not None and getattr(mos_model, "covered_stations", None):
                covered_stations = {str(s).strip().upper() for s in mos_model.covered_stations}
            elif isinstance((model_rec.config_json or {}).get("covered_stations"), list):
                covered_stations = {
                    str(s).strip().upper()
                    for s in model_rec.config_json["covered_stations"]
                }

        premarket_metrics = compute_brain_slice_metrics(
            label="premarket",
            observations=premarket_obs_list,
            winning_idx_by_event=winning_idx_by_event,
            train_end_utc=model_rec.train_end_utc,
        )
        decision_metrics = compute_brain_slice_metrics(
            label="decision_entry",
            observations=decision_obs_list,
            winning_idx_by_event=entry_winning_idx_by_event,
            train_end_utc=model_rec.train_end_utc,
        )

        ml_cov_premarket = (
            compute_brain_slice_metrics(
                label="ml_covered_premarket",
                observations=premarket_obs_list,
                winning_idx_by_event=winning_idx_by_event,
                train_end_utc=model_rec.train_end_utc,
                allowed_stations=covered_stations,
            )
            if covered_stations
            else None
        )
        ml_cov_decision = (
            compute_brain_slice_metrics(
                label="ml_covered_decision_entry",
                observations=decision_obs_list,
                winning_idx_by_event=entry_winning_idx_by_event,
                train_end_utc=model_rec.train_end_utc,
                allowed_stations=covered_stations,
            )
            if covered_stations
            else None
        )

        primary_slice_name: Literal["premarket", "decision_entry"] = (
            "premarket"
            if (premarket_metrics.market_sample_count > 0 or decision_metrics.market_sample_count == 0)
            else "decision_entry"
        )
        primary_brain = (
            premarket_metrics if primary_slice_name == "premarket" else decision_metrics
        )

        # Headline Brier & Log-Loss reflect honest Premarket (or Decision) forecast rather than post-METAR end-of-day
        brier_score = (
            premarket_metrics.model_brier
            if premarket_metrics.model_brier is not None
            else (
                decision_metrics.model_brier
                if decision_metrics.model_brier is not None
                else legacy_brier
            )
        )
        log_loss = (
            premarket_metrics.model_log_loss
            if premarket_metrics.model_log_loss is not None
            else (
                decision_metrics.model_log_loss
                if decision_metrics.model_log_loss is not None
                else legacy_log_loss
            )
        )

        strategy_metrics = compute_strategy_contour_metrics(
            clvs=clvs,
            fills=fills_chron,
            positions=all_positions,
            equity_points=[(pt.timestamp_utc, pt.equity_usd) for pt in equity_curve],
            initial_bankroll=strategy_rec.reference_bankroll,
            final_equity=final_portfolio.equity_usd,
            max_drawdown_usd=max_drawdown,
            net_return_pct=net_return_pct,
        )
        gates = evaluate_replay_gates(
            primary_brain=primary_brain,
            strategy=strategy_metrics,
            fill_rate=fill_rate,
            trade_count=len(fills_chron),
            min_sub_markout_samples=3,
        )
        diagnostics = ReplayDiagnostics(
            replay_mode=replay_mode,
            primary_brain_slice=primary_slice_name,
            is_ml_model=is_ml_model,
            train_end_utc=model_rec.train_end_utc,
            premarket=premarket_metrics,
            decision_entry=decision_metrics,
            ml_covered_premarket=ml_cov_premarket,
            ml_covered_decision_entry=ml_cov_decision,
            strategy=strategy_metrics,
            gates=gates,
        )

        summary = ExperimentRunSummary(
            run_id=run_id,
            model_version=model_rec.model_version,
            strategy_version=strategy_rec.strategy_version,
            dataset_start_utc=start_utc,
            dataset_end_utc=end_utc,
            brier_score=brier_score,
            log_loss=log_loss,
            sharpe_ratio=sharpe_ratio,
            avg_clv=avg_clv,
            fill_rate=fill_rate,
            trade_count=len(fills_chron),
            max_drawdown_usd=round(max_drawdown, 6),
            net_pnl_usd=net_pnl,
            net_return_pct=net_return_pct,
            is_promoted=False,
            created_at_utc=end_utc,
            diagnostics=diagnostics.model_dump(mode="json"),
        )

        return ExperimentReplayResult(
            summary=summary,
            trade_log=trade_log,
            equity_curve=equity_curve,
            order_count=len(orders_chron),
            filled_order_count=len(filled_order_ids),
            sharpe_ratio=sharpe_ratio,
            avg_expected_edge=avg_expected_edge,
            avg_actual_edge=avg_actual_edge,
        )
    finally:
        if owned_disk_cache is not None:
            owned_disk_cache.flush()
        await iso_db.close()


execute_replay_isolated = _execute_replay_isolated


def load_replay_archive_inputs(
    *,
    archive_store: ParquetArchiveStore,
    events: Sequence[WeatherEvent],
    model_rec: ModelVersionRecord,
    dataset_start_utc: datetime | None = None,
    dataset_end_utc: datetime | None = None,
    load_prior_history: bool = True,
) -> tuple[
    OrderBookMetadataScan,
    list[EnsembleSnapshot],
    list[MetarObservation],
    list[EnsembleSnapshot],
    list[MetarObservation],
    datetime,
    datetime,
]:
    """Load non-orderbook streams plus a lightweight metadata scan of archived orderbooks."""
    event_ids = {e.event_id for e in events}
    icaos = {e.station.icao.upper() for e in events} if event_ids else set()

    book_scan = archive_store.scan_orderbook_metadata(
        start_utc=dataset_start_utc,
        end_utc=dataset_end_utc,
        event_ids=event_ids or None,
    )
    compact_replay = not bool((model_rec.config_json or {}).get("use_atmo_residual_lgb", False))
    all_ensembles = archive_store.read_ensemble_snapshots(
        start_utc=dataset_start_utc,
        end_utc=dataset_end_utc,
        dedupe_by_station_fetch=True,
        compact_for_hist_bias=compact_replay,
    )
    all_metars = archive_store.read_metar_observations(
        start_utc=dataset_start_utc,
        end_utc=dataset_end_utc,
    )
    if event_ids:
        all_ensembles = [
            e for e in all_ensembles if e.event_id in event_ids or e.station_icao.upper() in icaos
        ]
        all_metars = [m for m in all_metars if m.station_icao.upper() in icaos]

    all_stamps: list[datetime] = []
    if book_scan.min_ingested_at_utc is not None:
        all_stamps.append(book_scan.min_ingested_at_utc)
    if book_scan.max_ingested_at_utc is not None:
        all_stamps.append(book_scan.max_ingested_at_utc)
    all_stamps.extend(_ensure_utc(e.ingested_at_utc) for e in all_ensembles)
    all_stamps.extend(_metar_available_at_utc(m) for m in all_metars)

    resolved_start = (
        _ensure_utc(dataset_start_utc)
        if dataset_start_utc is not None
        else (min(all_stamps) if all_stamps else datetime.now(timezone.utc))
    )
    resolved_end = (
        _ensure_utc(dataset_end_utc)
        if dataset_end_utc is not None
        else (max(all_stamps) + timedelta(seconds=1) if all_stamps else resolved_start)
    )

    prior_ens: list[EnsembleSnapshot] = []
    prior_met: list[MetarObservation] = []
    if load_prior_history:
        bias_days = int(
            (model_rec.config_json or {}).get(
                "bias_window_days", (model_rec.config_json or {}).get("bias_days", 45)
            )
        )
        prior_start = resolved_start - timedelta(days=max(1, bias_days) + 2)
        prior_end = resolved_start - timedelta(microseconds=1)
        use_freshest_premarket = bool((model_rec.config_json or {}).get("use_freshest_premarket_bias", False))
        prior_ens = archive_store.read_latest_ensemble_snapshots(
            start_utc=prior_start,
            end_utc=prior_end,
            dedupe_by="station_day",
            keep="latest" if use_freshest_premarket else "earliest",
            compact_for_hist_bias=compact_replay,
        )
        recent_ens_start = max(prior_start, resolved_start - timedelta(hours=36))
        recent_prior_ens = archive_store.read_ensemble_snapshots(
            start_utc=recent_ens_start,
            end_utc=prior_end,
            dedupe_by_station_fetch=True,
            compact_for_hist_bias=compact_replay,
        )
        prior_met = archive_store.read_metar_observations(
            start_utc=prior_start,
            end_utc=prior_end,
        )
        if icaos:
            prior_ens = [e for e in prior_ens if e.station_icao.upper() in icaos]
            recent_prior_ens = [e for e in recent_prior_ens if e.station_icao.upper() in icaos]
            prior_met = [m for m in prior_met if m.station_icao.upper() in icaos]
        merged_prior_ens: dict[tuple[str, datetime, datetime], EnsembleSnapshot] = {}
        for e in prior_ens:
            ek = (
                e.station_icao.strip().upper(),
                _ensure_utc(e.fetched_at_utc),
                _ensure_utc(e.ingested_at_utc),
            )
            merged_prior_ens[ek] = e
        for e in recent_prior_ens:
            ek = (
                e.station_icao.strip().upper(),
                _ensure_utc(e.fetched_at_utc),
                _ensure_utc(e.ingested_at_utc),
            )
            merged_prior_ens[ek] = e
        prior_ens = sorted(merged_prior_ens.values(), key=lambda e: _ensure_utc(e.ingested_at_utc))

    return book_scan, all_ensembles, all_metars, prior_ens, prior_met, resolved_start, resolved_end


def _run_replay_sync(kwargs: dict[str, Any]) -> ExperimentReplayResult:
    return asyncio.run(_execute_replay_isolated(**kwargs))


async def save_experiment_run(db: Database, summary: ExperimentRunSummary) -> None:
    """Persist an ExperimentRunSummary in the main SQLite experiment_runs table."""
    diag_json = (
        json.dumps(summary.diagnostics, separators=(",", ":"))
        if summary.diagnostics is not None
        else None
    )
    await db.conn.execute(
        """
        INSERT INTO experiment_runs (
            run_id, model_version, strategy_version, dataset_start_utc, dataset_end_utc,
            brier_score, log_loss, sharpe_ratio, avg_clv, fill_rate, trade_count,
            max_drawdown_usd, net_pnl_usd, net_return_pct, is_promoted, created_at_utc,
            diagnostics_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
            brier_score = excluded.brier_score,
            log_loss = excluded.log_loss,
            sharpe_ratio = excluded.sharpe_ratio,
            avg_clv = excluded.avg_clv,
            fill_rate = excluded.fill_rate,
            trade_count = excluded.trade_count,
            max_drawdown_usd = excluded.max_drawdown_usd,
            net_pnl_usd = excluded.net_pnl_usd,
            net_return_pct = excluded.net_return_pct,
            created_at_utc = excluded.created_at_utc,
            diagnostics_json = excluded.diagnostics_json
        """,
        (
            summary.run_id,
            summary.model_version,
            summary.strategy_version,
            _ensure_utc(summary.dataset_start_utc).isoformat(),
            _ensure_utc(summary.dataset_end_utc).isoformat(),
            summary.brier_score,
            summary.log_loss,
            summary.sharpe_ratio,
            summary.avg_clv,
            summary.fill_rate,
            summary.trade_count,
            summary.max_drawdown_usd,
            summary.net_pnl_usd,
            summary.net_return_pct,
            int(summary.is_promoted),
            _ensure_utc(summary.created_at_utc).isoformat(),
            diag_json,
        ),
    )
    await db.conn.commit()


async def list_experiment_runs(
    db: Database,
    *,
    model_version: str | None = None,
    strategy_version: str | None = None,
    limit: int = 100,
) -> list[ExperimentRunSummary]:
    """List ExperimentRunSummary records ordered by newest first."""
    clauses: list[str] = []
    params: list[Any] = []
    if model_version is not None:
        clauses.append("model_version = ?")
        params.append(model_version)
    if strategy_version is not None:
        clauses.append("strategy_version = ?")
        params.append(strategy_version)
    sql = "SELECT * FROM experiment_runs"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY is_promoted DESC, created_at_utc DESC, rowid DESC LIMIT ?"
    params.append(limit)

    async with db.conn.execute(sql, params) as cur:
        rows = await cur.fetchall()
    def _opt_float(row: Any, key: str) -> float | None:
        try:
            val = row[key]
            return None if val is None else float(val)
        except (KeyError, IndexError):
            return None

    def _opt_json(row: Any, key: str) -> dict[str, Any] | None:
        try:
            raw = row[key]
            if not raw:
                return None
            parsed = json.loads(str(raw))
            return parsed if isinstance(parsed, dict) else None
        except (KeyError, IndexError, json.JSONDecodeError):
            return None

    return [
        ExperimentRunSummary(
            run_id=str(r["run_id"]),
            model_version=str(r["model_version"]),
            strategy_version=str(r["strategy_version"]),
            dataset_start_utc=_ensure_utc(datetime.fromisoformat(str(r["dataset_start_utc"]))),
            dataset_end_utc=_ensure_utc(datetime.fromisoformat(str(r["dataset_end_utc"]))),
            brier_score=float(r["brier_score"]),
            log_loss=_opt_float(r, "log_loss"),
            sharpe_ratio=_opt_float(r, "sharpe_ratio"),
            avg_clv=float(r["avg_clv"]),
            fill_rate=float(r["fill_rate"]),
            trade_count=int(r["trade_count"]),
            max_drawdown_usd=float(r["max_drawdown_usd"]),
            net_pnl_usd=float(r["net_pnl_usd"]),
            net_return_pct=float(r["net_return_pct"]),
            is_promoted=bool(r["is_promoted"]),
            created_at_utc=_ensure_utc(datetime.fromisoformat(str(r["created_at_utc"]))),
            diagnostics=_opt_json(r, "diagnostics_json"),
        )
        for r in rows
    ]


async def promote_versions(
    db: Database,
    model_version: str,
    strategy_version: str,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Promote a candidate (model_version, strategy_version) pair to active live execution.

    All historical predictions, signals, orders, fills, positions, CLV, and runs remain intact.
    """
    models = {m.model_version: m for m in await db.list_model_versions()}
    if model_version not in models:
        raise ValueError(f"Unknown model_version: {model_version!r}")

    strategies = {s.strategy_version: s for s in await db.list_strategy_versions()}
    if strategy_version not in strategies:
        raise ValueError(f"Unknown strategy_version: {strategy_version!r}")

    if run_id is not None:
        async with db.conn.execute(
            "SELECT run_id, diagnostics_json FROM experiment_runs WHERE run_id = ?", (run_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            raise ValueError(f"Unknown experiment run_id: {run_id!r}")
        raw_diag = row["diagnostics_json"]
        if raw_diag:
            try:
                parsed_diag = json.loads(str(raw_diag))
            except json.JSONDecodeError:
                parsed_diag = None
            if isinstance(parsed_diag, dict):
                r_mode = parsed_diag.get("replay_mode")
                if r_mode in ("fast", "brain_only"):
                    raise PermissionError(
                        f"Cannot promote run {run_id!r} with replay_mode={r_mode!r}; "
                        "run a full Experiment Replay before promoting to live."
                    )

    await db.conn.execute("UPDATE model_versions SET is_active = 0")
    await db.conn.execute(
        "UPDATE model_versions SET is_active = 1 WHERE model_version = ?",
        (model_version,),
    )
    await db.conn.execute("UPDATE strategy_versions SET is_active = 0")
    await db.conn.execute(
        "UPDATE strategy_versions SET is_active = 1 WHERE strategy_version = ?",
        (strategy_version,),
    )

    promoted_run_id = run_id
    await db.conn.execute("UPDATE experiment_runs SET is_promoted = 0")
    if run_id is not None:
        await db.conn.execute(
            "UPDATE experiment_runs SET is_promoted = 1 WHERE run_id = ?",
            (run_id,),
        )
    else:
        async with db.conn.execute(
            """
            SELECT run_id FROM experiment_runs
            WHERE model_version = ? AND strategy_version = ?
            ORDER BY created_at_utc DESC, rowid DESC LIMIT 1
            """,
            (model_version, strategy_version),
        ) as cur:
            match = await cur.fetchone()
        if match is not None:
            promoted_run_id = str(match["run_id"])
            await db.conn.execute(
                "UPDATE experiment_runs SET is_promoted = 1 WHERE run_id = ?",
                (promoted_run_id,),
            )

    await db.conn.commit()
    return {
        "active_model_version": model_version,
        "active_strategy_version": strategy_version,
        "promoted_run_id": promoted_run_id,
    }


async def run_experiment_replay(
    *,
    db: Database,
    archive_store: ParquetArchiveStore,
    model_version: str,
    strategy_version: str,
    dataset_start_utc: datetime | None = None,
    dataset_end_utc: datetime | None = None,
    events: Sequence[WeatherEvent] | None = None,
    decision_times: Sequence[datetime] | None = None,
    strict_temporal: bool = True,
    mos_model: QuantileMosModel | None = None,
    recent_bias_by_station: Mapping[str, Sequence[DailyBiasObservation]] | None = None,
    persist: bool = True,
    progress_cb: ReplayProgressCallback | None = None,
    replay_mode: Literal["full", "fast", "brain_only"] = "full",
) -> ExperimentReplayResult:
    """Run a deterministic Parquet Experiment Replay off the live event loop."""
    models = {m.model_version: m for m in await db.list_model_versions()}
    model_rec = models.get(model_version)
    if model_rec is None:
        raise ValueError(f"Unknown model_version: {model_version!r}")

    if mos_model is None:
        loaded_provider = await load_mos_provider_for_version(db, model_version)
        if loaded_provider is not None:
            mos_model = loaded_provider.mos_model

    strategies = {s.strategy_version: s for s in await db.list_strategy_versions()}
    strategy_rec = strategies.get(strategy_version)
    if strategy_rec is None:
        builtin_strategies = {
            m.strategy_version: m
            for m in (
                default_strategy_manifest(),
                v2_multi_kelly_strict_manifest(),
                v3_multi_kelly_strict_manifest(),
                v3_1_multi_kelly_strict_manifest(),
                v4_multi_kelly_strict_manifest(),
                v5_multi_kelly_strict_manifest(),
                v6_multi_kelly_strict_manifest(),
                v6_1_multi_kelly_strict_manifest(),
                v6_1_1_multi_kelly_strict_manifest(),
                v6_1_2_multi_kelly_strict_manifest(),
                v6_2_multi_kelly_strict_manifest(),
                v6_3_multi_kelly_strict_manifest(),
                v6_3_1_multi_kelly_strict_manifest(),
                v6_3_2_multi_kelly_strict_manifest(),
                v6_3_3_multi_kelly_strict_manifest(),
                v6_4_0_multi_kelly_strict_manifest(),
            )
        }
        strategy_rec = builtin_strategies.get(strategy_version)
        if strategy_rec is None:
            raise ValueError(f"Unknown strategy_version: {strategy_version!r}")

    event_list = list(events) if events is not None else await db.list_weather_events(active_only=False)
    event_ids = {e.event_id for e in event_list}

    if progress_cb is not None:
        progress_cb(
            {
                "stage": "loading_archive",
                "label": "Scanning Parquet archive...",
                "current": 0,
                "total": 0,
                "pct": 5,
            }
        )

    book_scan, ensembles, metars, prior_ensembles, prior_metars, start_utc, end_utc = await asyncio.to_thread(
        load_replay_archive_inputs,
        archive_store=archive_store,
        events=event_list,
        model_rec=model_rec,
        dataset_start_utc=dataset_start_utc,
        dataset_end_utc=dataset_end_utc,
        load_prior_history=recent_bias_by_station is None,
    )

    result = await asyncio.to_thread(
        _run_replay_sync,
        {
            "events": event_list,
            "model_rec": model_rec,
            "strategy_rec": strategy_rec,
            "ensembles": ensembles,
            "metars": metars,
            "dataset_start_utc": start_utc,
            "dataset_end_utc": end_utc,
            "decision_times": list(decision_times) if decision_times is not None else None,
            "strict_temporal": strict_temporal,
            "mos_model": mos_model,
            "recent_bias_by_station": recent_bias_by_station,
            "prior_ensembles": prior_ensembles,
            "prior_metars": prior_metars,
            "progress_cb": progress_cb,
            "replay_mode": replay_mode,
            "book_scan": book_scan,
            "book_chunk_iter_fn": lambda t: archive_store.iter_orderbook_tick_chunks(
                ticks=t,
                file_ranges=book_scan.file_ranges,
                start_utc=dataset_start_utc,
                end_utc=dataset_end_utc,
                event_ids=event_ids or None,
                include_subbar_extremes=(replay_mode == "fast"),
            ),
        },
    )

    if persist:
        await save_experiment_run(db, result.summary)

    return result


async def compare_exit_modes(
    *,
    db: Database,
    archive_store: ParquetArchiveStore,
    model_version: str,
    strategy_version: str,
    dataset_start_utc: datetime | None = None,
    dataset_end_utc: datetime | None = None,
    events: Sequence[WeatherEvent] | None = None,
    decision_times: Sequence[datetime] | None = None,
    strict_temporal: bool = True,
    mos_model: QuantileMosModel | None = None,
    recent_bias_by_station: Mapping[str, Sequence[DailyBiasObservation]] | None = None,
    enable_buy_no: bool = False,
    take_profit_min_profit: float = 0.03,
    take_profit_premium: float = 0.02,
) -> ExitModeComparisonResult:
    """Compare Hold-to-Expiry vs Dynamic Early-Exit (Post-Only Sell-to-Crowd) on identical archived data."""
    models = {m.model_version: m for m in await db.list_model_versions()}
    model_rec = models.get(model_version)
    if model_rec is None:
        raise ValueError(f"Unknown model_version: {model_version!r}")

    if mos_model is None:
        loaded_provider = await load_mos_provider_for_version(db, model_version)
        if loaded_provider is not None:
            mos_model = loaded_provider.mos_model

    strategies = {s.strategy_version: s for s in await db.list_strategy_versions()}
    base_strategy = strategies.get(strategy_version)
    if base_strategy is None:
        if strategy_version == default_strategy_manifest().strategy_version:
            base_strategy = default_strategy_manifest()
        else:
            raise ValueError(f"Unknown strategy_version: {strategy_version!r}")

    event_list = list(events) if events is not None else await db.list_weather_events(active_only=False)
    event_ids = {e.event_id for e in event_list}

    book_scan, ensembles, metars, prior_ensembles, prior_metars, start_utc, end_utc = await asyncio.to_thread(
        load_replay_archive_inputs,
        archive_store=archive_store,
        events=event_list,
        model_rec=model_rec,
        dataset_start_utc=dataset_start_utc,
        dataset_end_utc=dataset_end_utc,
        load_prior_history=recent_bias_by_station is None,
    )

    base_cfg = dict(base_strategy.config_json or {})
    hold_cfg = {
        **base_cfg,
        "enable_buy_no": enable_buy_no,
        "hold_to_expiry": True,
        "enable_dynamic_take_profit": False,
    }
    dynamic_cfg = {
        **base_cfg,
        "enable_buy_no": enable_buy_no,
        "hold_to_expiry": False,
        "enable_dynamic_take_profit": True,
        "take_profit_min_profit": take_profit_min_profit,
        "take_profit_premium": take_profit_premium,
    }

    hold_strategy = base_strategy.model_copy(
        update={
            "strategy_version": f"{base_strategy.strategy_version}-hold-to-expiry",
            "config_json": hold_cfg,
        }
    )
    dynamic_strategy = base_strategy.model_copy(
        update={
            "strategy_version": f"{base_strategy.strategy_version}-dynamic-early-exit",
            "config_json": dynamic_cfg,
        }
    )

    shared_prob_cache: dict[tuple[Any, ...], EventProbabilitySnapshot] = {}
    common_kwargs: dict[str, Any] = {
        "events": event_list,
        "model_rec": model_rec,
        "ensembles": ensembles,
        "metars": metars,
        "dataset_start_utc": start_utc,
        "dataset_end_utc": end_utc,
        "decision_times": list(decision_times) if decision_times is not None else None,
        "strict_temporal": strict_temporal,
        "mos_model": mos_model,
        "recent_bias_by_station": recent_bias_by_station,
        "prior_ensembles": prior_ensembles,
        "prior_metars": prior_metars,
        "progress_cb": None,
        "prob_cache": shared_prob_cache,
        "book_scan": book_scan,
        "book_chunk_iter_fn": lambda t: archive_store.iter_orderbook_tick_chunks(
            ticks=t,
            file_ranges=book_scan.file_ranges,
            start_utc=dataset_start_utc,
            end_utc=dataset_end_utc,
            event_ids=event_ids or None,
        ),
    }

    hold_res = await asyncio.to_thread(
        _run_replay_sync,
        {**common_kwargs, "strategy_rec": hold_strategy},
    )
    dynamic_res = await asyncio.to_thread(
        _run_replay_sync,
        {**common_kwargs, "strategy_rec": dynamic_strategy},
    )

    hold_metrics = ExitModeMetrics(
        mode="hold_to_expiry",
        strategy_version=hold_strategy.strategy_version,
        net_pnl_usd=hold_res.summary.net_pnl_usd,
        net_return_pct=hold_res.summary.net_return_pct,
        max_drawdown_usd=hold_res.summary.max_drawdown_usd,
        sharpe_ratio=hold_res.sharpe_ratio,
        trade_count=hold_res.summary.trade_count,
        fill_rate=hold_res.summary.fill_rate,
        avg_clv=hold_res.summary.avg_clv,
        avg_expected_edge=hold_res.avg_expected_edge,
        avg_actual_edge=hold_res.avg_actual_edge,
        summary=hold_res.summary,
    )
    dynamic_metrics = ExitModeMetrics(
        mode="dynamic_early_exit",
        strategy_version=dynamic_strategy.strategy_version,
        net_pnl_usd=dynamic_res.summary.net_pnl_usd,
        net_return_pct=dynamic_res.summary.net_return_pct,
        max_drawdown_usd=dynamic_res.summary.max_drawdown_usd,
        sharpe_ratio=dynamic_res.sharpe_ratio,
        trade_count=dynamic_res.summary.trade_count,
        fill_rate=dynamic_res.summary.fill_rate,
        avg_clv=dynamic_res.summary.avg_clv,
        avg_expected_edge=dynamic_res.avg_expected_edge,
        avg_actual_edge=dynamic_res.avg_actual_edge,
        summary=dynamic_res.summary,
    )

    delta_pnl = round(dynamic_metrics.net_pnl_usd - hold_metrics.net_pnl_usd, 6)
    delta_dd = round(dynamic_metrics.max_drawdown_usd - hold_metrics.max_drawdown_usd, 6)
    delta_sharpe = round(dynamic_metrics.sharpe_ratio - hold_metrics.sharpe_ratio, 4)
    if delta_sharpe > 1e-6:
        winner: Literal["hold_to_expiry", "dynamic_early_exit", "tie"] = "dynamic_early_exit"
    elif delta_sharpe < -1e-6:
        winner = "hold_to_expiry"
    else:
        winner = "tie"

    summary_log = format_exit_mode_comparison(
        hold=hold_metrics,
        dynamic=dynamic_metrics,
        enable_buy_no=enable_buy_no,
    )
    logger.info("\n%s", summary_log)

    return ExitModeComparisonResult(
        model_version=model_version,
        base_strategy_version=base_strategy.strategy_version,
        enable_buy_no=enable_buy_no,
        take_profit_min_profit=take_profit_min_profit,
        take_profit_premium=take_profit_premium,
        hold_to_expiry=hold_metrics,
        dynamic_early_exit=dynamic_metrics,
        delta_pnl_usd=delta_pnl,
        delta_max_drawdown_usd=delta_dd,
        delta_sharpe_ratio=delta_sharpe,
        winner_by_sharpe=winner,
        summary_log=summary_log,
    )


# Public helper aliases for baked replay bundles (avoids cross-module private imports).
metar_available_at_utc = _metar_available_at_utc
get_zoneinfo = _get_zoneinfo
group_routine_metars_by_station = _group_routine_metars_by_station
coalesce_replay_ticks = _coalesce_replay_ticks
select_freshest_ensemble = _select_freshest_ensemble
build_prob_engine = _build_prob_engine
resolve_winning_bucket_index = _resolve_winning_bucket_index
compute_brier_score = _compute_brier_score
compute_log_loss = _compute_log_loss
deterministic_run_id = _deterministic_run_id
