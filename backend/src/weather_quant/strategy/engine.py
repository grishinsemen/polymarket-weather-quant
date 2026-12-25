"""Two-phase maker strategy engine, versioned risk guardrails and persistent strategy store.

Phase 1 (``PREMARKET_ENTRY``): passive ``Post-Only`` Maker Order BUY quotes when net Edge >= the
Strategy Version threshold and the Bucket / City Exposure / Intraday Cash Reserve caps permit.

Phase 2 (``INTRADAY_REPRICING``): passive Maker Order SELL exits when the CLOB book converges toward
Fair Probability (profit-taking) or when a fresh Routine METAR erodes the edge (early exit).

Every signal, order, fill, position, PnL update, decision reason and CLV measurement is persisted
with both ``model_version`` and ``strategy_version``.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from weather_quant.clob.fees import calculate_net_edge, calculate_order_fee_usd
from weather_quant.domain.clock import Clock, ensure_utc
from weather_quant.metar.parser import SpeciCancelAlert
from weather_quant.strategy.kelly import (
    is_metar_or_nwp_blackout,
    shrink_probabilities_to_market,
    solve_multi_outcome_kelly,
)
from weather_quant.domain.models import (
    BucketFairProbability,
    ClvSnapshot,
    EventProbabilitySnapshot,
    FillRecord,
    MakerOrder,
    MetarObservation,
    OrderBookSnapshot,
    OrderLevel,
    Polarity,
    PortfolioSummary,
    PositionRecord,
    SignalCard,
    StrategyVersionRecord,
    WeatherEvent,
)
from weather_quant.domain.ports import OrderExecutorPort
from weather_quant.probability.engine import bucket_effective_bounds_c
from weather_quant.probability.student_t_emos import (
    map_student_t_cdf_to_probabilities,
    region_of_station,
)
from weather_quant.storage.database import Database

PHASE_PREMARKET = "PREMARKET_ENTRY"
PHASE_INTRADAY = "INTRADAY_REPRICING"

#: ``horizon_minutes`` sentinel marking the pre-settlement closing-line CLV measurement.
PRE_SETTLEMENT_HORIZON_MINUTES = -1
DEFAULT_CLV_HORIZONS_MINUTES: tuple[int, ...] = (5, 30, 60)

DEFAULT_STRATEGY_VERSION = "conservative-kelly-100-v1"
_EPS = 1e-9


def calculate_liquidation_mark_and_upnl(
    *,
    shares: float,
    cost_basis_usd: float,
    best_bid: float | None,
    is_impossible: bool = False,
) -> tuple[float, float]:
    """Compute liquidation ``(mark_price, unrealized_pnl_usd)`` for an open Bucket position.

    - ``mark_price = 0.0`` when the Bucket is ``ZEROED`` (``is_impossible=True``)
      or has no positive bid (``best_bid is None`` or ``best_bid <= 0``).
    - Otherwise ``mark_price = best_bid``.
    - ``uPnL = shares * mark_price - cost_basis_usd`` with ``-0.0`` normalized to ``0.0``.
    """
    if is_impossible or best_bid is None or best_bid <= 0.0:
        mark_price = 0.0
    else:
        mark_price = float(best_bid)
    upnl = round(shares * mark_price - cost_basis_usd, 6)
    if abs(upnl) <= _EPS:
        upnl = 0.0
    return mark_price, upnl


def resolve_tick_size(book: OrderBookSnapshot | None, default_tick: float = 0.01) -> float:
    """Return the positive CLOB V2 market ``tick_size`` from *book*, falling back to *default_tick*."""
    if book is not None and book.tick_size is not None and math.isfinite(book.tick_size):
        if 0.0 < book.tick_size < 0.5:
            return float(book.tick_size)
    if math.isfinite(default_tick) and 0.0 < default_tick < 0.5:
        return float(default_tick)
    return 0.01


def clamp_order_price(price: float, tick_size: float) -> float | None:
    """Validate an order limit price strictly within ``[tick_size, 1.0 - tick_size]``.

    Returns ``None`` if *price* is non-finite or falls outside ``[tick_size, 1.0 - tick_size]``
    so no order can ever be generated at ``<= 0`` or ``>= 1``.
    """
    if (
        not math.isfinite(price)
        or not math.isfinite(tick_size)
        or tick_size <= 0.0
        or tick_size >= 0.5
    ):
        return None
    min_p = _round_price(tick_size)
    max_p = _round_price(1.0 - tick_size)
    rounded = _round_price(price)
    if rounded < min_p - _EPS or rounded > max_p + _EPS:
        return None
    clamped = min(max_p, max(min_p, rounded))
    if clamped <= 0.0 or clamped >= 1.0:
        return None
    return clamped


def derive_no_book(
    yes_book: OrderBookSnapshot,
    no_token_id: str | None = None,
) -> OrderBookSnapshot:
    """Derive the exact complementary CLOB NO orderbook from a binary YES OrderBookSnapshot.

    On Polymarket's binary CTF CLOB:
    - A resting YES ask at price ``a`` is equivalent to a resting NO bid at ``1 - a``.
    - A resting YES bid at price ``b`` is equivalent to a resting NO ask at ``1 - b``.
    """
    no_bids = sorted(
        (
            OrderLevel(price=_round_price(1.0 - lvl.price), size=lvl.size)
            for lvl in yes_book.asks
            if 0.0 < lvl.price < 1.0 and lvl.size > _EPS
        ),
        key=lambda lvl: lvl.price,
        reverse=True,
    )
    no_asks = sorted(
        (
            OrderLevel(price=_round_price(1.0 - lvl.price), size=lvl.size)
            for lvl in yes_book.bids
            if 0.0 < lvl.price < 1.0 and lvl.size > _EPS
        ),
        key=lambda lvl: lvl.price,
    )
    best_bid: float | None
    if no_bids:
        best_bid = no_bids[0].price
    elif yes_book.best_ask is not None and 0.0 < yes_book.best_ask < 1.0:
        best_bid = _round_price(1.0 - yes_book.best_ask)
    else:
        best_bid = None

    best_ask: float | None
    if no_asks:
        best_ask = no_asks[0].price
    elif yes_book.best_bid is not None and 0.0 < yes_book.best_bid < 1.0:
        best_ask = _round_price(1.0 - yes_book.best_bid)
    else:
        best_ask = None

    midpoint = (
        round((best_bid + best_ask) / 2.0, 6)
        if best_bid is not None and best_ask is not None
        else None
    )
    spread = (
        round(best_ask - best_bid, 6)
        if best_bid is not None and best_ask is not None
        else None
    )
    return OrderBookSnapshot(
        event_id=yes_book.event_id,
        bucket_id=yes_book.bucket_id,
        token_id=no_token_id or f"{yes_book.token_id}:NO",
        bids=no_bids,
        asks=no_asks,
        best_bid=best_bid,
        best_ask=best_ask,
        midpoint=midpoint,
        spread=spread,
        tick_size=yes_book.tick_size,
        ingested_at_utc=yes_book.ingested_at_utc,
        is_stale=yes_book.is_stale,
    )


# --------------------------------------------------------------------------------------------
# Reason codes
# --------------------------------------------------------------------------------------------
R_ENTRY_EDGE = "PREMARKET_NET_EDGE_OK"
R_INTRADAY_ENTRY_EDGE = "INTRADAY_NET_EDGE_OK"
R_BUY_NO_EDGE = "BUY_NO_NET_EDGE_OK"
R_PROFIT_TAKE = "PROFIT_TAKE_CONVERGENCE"
R_DYNAMIC_TAKE_PROFIT = "DYNAMIC_TAKE_PROFIT_POST_ONLY"
R_EARLY_EXIT = "EARLY_EXIT_METAR_EROSION"
R_STALE_FEED = "STALE_FEED"
R_NO_BOOK = "NO_BOOK"
R_NO_PROBABILITY = "NO_PROBABILITY"
R_EMPTY_BOOK = "EMPTY_BOOK"
R_DEPTH = "INSUFFICIENT_DEPTH"
R_BELOW_EDGE = "EDGE_BELOW_MIN"
R_BUCKET_CAP = "BUCKET_CAP_REACHED"
R_CITY_CAP = "CITY_EXPOSURE_CAP_REACHED"
R_RESERVE = "INTRADAY_CASH_RESERVE_PROTECTED"
R_KELLY_SMALL = "KELLY_SIZE_BELOW_MIN"
R_RESTING = "ORDER_ALREADY_RESTING"
R_PAUSED = "OPERATOR_PAUSED"
R_CUTOFF = "PRE_SETTLEMENT_CUTOFF"
R_EDGE_LOST_CANCEL = "EDGE_LOST_CANCEL_RESTING_ENTRY"
R_POST_ONLY_REJECT = "POST_ONLY_WOULD_CROSS"
R_FUTURE_PROB = "PROBABILITY_FROM_FUTURE"
R_SKIP_EXIT_NO_BID = "SKIP_EXIT_NO_BID"
R_MIN_SHARES = "ORDER_SHARES_BELOW_MIN"
R_EXIT_DUST_HOLD = "EXIT_DUST_BELOW_MIN_SHARES"
R_CHEAP_TAIL = "TAIL_PRICE_BELOW_MIN"
R_NO_PRICE_BOUNDS = "NO_PRICE_OUT_OF_RANGE"
R_TRADE_EDGE_REALIZED = "TRADE_EDGE_REALIZED"
R_CRASH_CANCEL = "ADVERSE_SELECTION_CRASH_CANCEL"
R_BLACKOUT_METAR = "BLACKOUT_METAR_RELEASE"
R_BLACKOUT_NWP = "BLACKOUT_NWP_RELEASE"
R_SPECI_CANCEL = "SPECI_ADVERSE_SELECTION_CANCEL"
R_ANOMALY_DIVERGENCE = "ANOMALY_DIVERGENCE_KILL_SWITCH"
R_TTL_EXPIRED = "TTL_EXPIRED_CANCEL_RESTING_ENTRY"
R_REPRICE_SPREAD = "REPRICE_SPREAD_INSIDE"
R_TAKER_EDGE = "SELECTIVE_TAKER_NET_EDGE_OK"
R_TAKER_UNFILLED = "TAKER_UNFILLED_IOC"
R_STALE_EXIT_CANCEL = "STALE_EXIT_CANCEL_EDGE_RECOVERED"
R_MODAL_NO_GUARD = "MODAL_BUCKET_NO_GUARD"
R_HIGH_MAE_STATION_GUARD = "HIGH_MAE_STATION_HIGHEST_GUARD"
R_INTRADAY_NO_GUARD = "INTRADAY_BUY_NO_ADVERSE_SELECTION_GUARD"
R_WIDE_SPREAD_NO = "WIDE_SPREAD_OR_ONE_SIDED_NO"
R_PREMARKET_LEAD_TOO_FAR = "PREMARKET_LEAD_TOO_FAR"
R_CLUSTER_CAP = "SYNOPTIC_CLUSTER_CAP"
R_BUY_NO_TOO_CLOSE_TO_MODE = "BUY_NO_TOO_CLOSE_TO_MARKET_MODE"
R_BUY_NO_CENTER_DISAGREEMENT = "BUY_NO_CENTER_DISAGREEMENT"
R_STALE_CYCLE_CENTER_GAP = "STALE_CYCLE_CENTER_GAP"
R_WAIT_WN3_COVERAGE = "WAIT_WN3_COVERAGE"

SYNOPTIC_CLUSTER_BY_STATION: dict[str, str] = {
    "KLGA": "US_EAST",
    "KATL": "US_EAST",
    "KORD": "US_EAST",
    "KMIA": "US_EAST",
    "CYYZ": "US_EAST",
    "KDFW": "US_CENTRAL",
    "KDAL": "US_CENTRAL",
    "KDEN": "US_CENTRAL",
    "KAUS": "US_CENTRAL",
    "KHOU": "US_CENTRAL",
    "KLAX": "US_WEST",
    "KSFO": "US_WEST",
    "KSEA": "US_WEST",
    "EGLC": "EU_WEST",
    "EGLL": "EU_WEST",
    "LFPB": "EU_WEST",
    "LFPG": "EU_WEST",
    "EHAM": "EU_WEST",
    "EDDM": "EU_WEST",
    "LEMD": "EU_WEST",
    "LSZH": "EU_WEST",
    "LIMC": "EU_WEST",
    "LIRF": "EU_WEST",
    "LOWW": "EU_WEST",
    "UUEE": "EU_EAST",
    "UUWW": "EU_EAST",
    "EPWA": "EU_EAST",
    "EFHK": "EU_EAST",
    "LTFM": "EU_EAST",
    "LTAC": "EU_EAST",
    "RKSI": "ASIA_NE",
    "RKPK": "ASIA_NE",
    "RJTT": "ASIA_NE",
    "ZBAA": "ASIA_NE",
    "ZSQD": "ASIA_NE",
    "ZSPD": "ASIA_NE",
    "ZHHH": "ASIA_CN_INLAND",
    "ZUCK": "ASIA_CN_INLAND",
    "ZUUU": "ASIA_CN_INLAND",
    "ZGGG": "ASIA_SE",
    "ZGSZ": "ASIA_SE",
    "RCSS": "ASIA_SE",
    "RPLL": "ASIA_SE",
    "WMKK": "ASIA_SE",
    "WSSS": "ASIA_SE",
    "RCTP": "ASIA_SE",
    "OEJN": "MENA",
    "OPKC": "SOUTH_ASIA",
    "FACT": "AFRICA_S",
    "MPMG": "LATAM",
}


# --------------------------------------------------------------------------------------------
# Strategy Version manifest
# --------------------------------------------------------------------------------------------
def default_strategy_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return the immutable ``conservative-kelly-100-v1`` manifest (matches the DB seed)."""
    return StrategyVersionRecord(
        strategy_version=DEFAULT_STRATEGY_VERSION,
        description="Two-phase Post-Only Maker strategy calibrated for $100 bankroll",
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={"post_only": True, "phases": [PHASE_PREMARKET, PHASE_INTRADAY]},
        is_active=True,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


class StrategyParams(BaseModel):
    """Execution tunables and feature flags read from ``StrategyVersionRecord.config_json``."""

    tick_size: float = 0.01
    min_order_usd: float = 1.0
    min_order_shares: float = 5.0
    min_entry_shares: float = 6.0
    min_buy_price: float = 0.10
    min_buy_no_price: float = 0.10
    max_buy_no_price: float = 0.90
    convergence_edge: float = 0.02
    erosion_threshold: float = 0.05
    metar_fresh_minutes: int = 90
    clv_horizons_minutes: tuple[int, ...] = DEFAULT_CLV_HORIZONS_MINUTES
    # TICKET-6 feature flags
    enable_buy_yes: bool = True
    enable_buy_no: bool = False
    rank_candidates_by_roi: bool = False
    enable_dynamic_take_profit: bool = False
    hold_to_expiry: bool = False
    take_profit_min_profit: float = 0.03
    profit_take_min_profit: float = 0.0
    take_profit_premium: float = 0.02
    # V2 Level 4 feature flags
    enable_market_shrinkage: bool = False
    market_shrinkage_us: float = 0.30
    market_shrinkage_intl: float = 0.15
    enable_multi_kelly: bool = False
    model_prob_std: float = 0.03
    enable_blackout_windows: bool = False
    max_anomaly_divergence: float | None = None
    strict_maker_fills: bool = False
    # V3 Contour 2 adverse-selection, TTL, intraday anomaly & stale-book fill protections
    enforce_fresh_executor_books: bool = False
    max_order_age_minutes: float | None = None
    crash_cancel_ask_threshold: float = 0.02
    crash_cancel_drop_ratio: float | None = None
    anomaly_divergence_intraday: bool = False
    # V4 Contour 2 spread-inside passive quoting, selective IOC taker & blackout FIFO preservation
    spread_inside_edge_share: float = 0.0
    spread_inside_min_spread: float = 0.04
    spread_inside_max_improve: float = 0.05
    spread_inside_reprice_ticks: int = 0
    spread_inside_buy_yes: bool = True
    spread_inside_buy_no: bool = True
    enable_selective_taker: bool = False
    taker_no_only: bool = False
    taker_min_net_edge: float = 0.12
    taker_max_spread: float = 0.10
    cancel_resting_on_blackout: bool = True
    # V6.1.1 exit hygiene: cancel stale resting SELL orders when edge recovers or NO is guaranteed win
    cancel_stale_exit_orders: bool = False
    # V6.1.2 modal BUY NO guards & entry taker fee accounting
    modal_no_min_edge: float | None = None
    modal_no_kelly_multiplier: float = 1.0
    modal_no_include_neighbors: bool = False
    account_entry_fee_in_profit_take: bool = False
    # V6.2 P2 fixes: prevent taker anti-selection on distorted books & account taker fees in Kelly
    require_valid_market_shrinkage_for_taker: bool = False
    account_fees_in_kelly: bool = False
    # V6.3 P3 Maker-First & anti-Winner's-Curse concentration controls
    taker_forbid_premarket_highest: bool = False
    market_shrinkage_premarket_highest: float | None = None
    max_trades_per_event: int | None = None
    max_event_exposure_usd: float | None = None
    # V6.3.2 OOS selectivity: tighter shrinkage & extra edge on pre-OOS high-MAE HIGHEST stations
    high_mae_highest_stations: tuple[str, ...] = ()
    high_mae_highest_extra_edge: float = 0.0
    high_mae_highest_shrinkage: float | None = None
    # V6.3.4 Premarket-first Maker BUY NO: protect against intraday adverse selection & widen LOWEST premarket cap
    forbid_intraday_buy_no: bool = False
    intraday_buy_no_extra_edge: float = 0.0
    lowest_premarket_max_buy_no_price: float | None = None
    # V6.4.0 selective passive Post-Only Maker BUY YES (LOWEST sweet-spot + Post-Peak Lock)
    enable_buy_yes_lowest: bool = False
    lowest_buy_yes_min_price: float = 0.20
    lowest_buy_yes_max_price: float = 0.55
    enable_buy_yes_post_peak_lock: bool = False
    post_peak_highest_local_hour: float = 16.5
    post_peak_lowest_local_hour: float = 10.0
    post_peak_min_raw_prob: float = 0.70
    post_peak_min_price: float = 0.45
    post_peak_max_price: float = 0.88
    # V6.3.5 / V6.4.1 research upgrades (flag-gated; all default False to keep v6.3.3 unchanged)
    fix_passive_limit_and_modal_quote: bool = False
    use_log_opinion_market_shrinkage: bool = False
    fix_multi_kelly_event_cap: bool = False
    use_logit_as_edge: bool = False
    enable_shoulder_buy_yes: bool = False
    shoulder_yes_min_mode_mid: float = 0.50
    shoulder_yes_min_price: float = 0.12
    shoulder_yes_max_price: float = 0.35
    shoulder_yes_min_edge: float = 0.07
    shoulder_yes_min_hours_to_peak: float = 3.0
    shoulder_yes_max_hours_to_peak: float = 10.0
    # Track B: Premarket strategy & portfolio risk upgrades (all default False/None)
    enable_synoptic_cluster_cap: bool = False
    max_station_exposure_usd: float | None = None
    max_cluster_exposure_usd: float | None = None
    enable_bankroll_compounding: bool = False
    compounding_floor_usd: float = 50.0
    compounding_cap_usd: float = 500.0
    premarket_flb_max_buy_no_price: float | None = None
    # Points 3 & 4: targeted reprice fix, SELL hysteresis, hygiene ablation & cheap near-term FLB BUY NO
    fix_reprice_pass_params: bool = False
    exit_reprice_hysteresis_ticks: int = 0
    require_two_sided_buy_no: bool = False
    max_buy_no_spread: float | None = None
    max_premarket_lead_hours: float | None = None
    early_exit_min_fair_floor: bool = False
    early_exit_min_local_hour_highest: float | None = None
    enable_cheap_flb_buy_no: bool = False
    cheap_flb_min_buy_no_price: float = 0.15
    cheap_flb_max_hours_to_peak: float = 12.0
    cheap_flb_min_edge: float = 0.08
    # Patch B: BUY NO market-mode distance guard, center disagreement gate & premarket μ-anchoring (all default None)
    forbid_lowest_buy_no: bool = False
    min_buy_no_dist_from_market_mode_by_segment: dict[str, int] | None = None
    max_buy_no_center_disagreement_c_by_segment: dict[str, float] | None = None
    buy_no_market_center_anchor_by_segment: dict[str, float] | None = None
    buy_no_market_center_anchor_nu: float = 6.0
    # V6.5.0 exit control flags (opt-in, default False to keep v6.3.4b unchanged)
    disable_profit_take: bool = False
    disable_early_exit: bool = False
    disable_early_exit_highest: bool = False
    # Patch B3 (v4.6.3): Freshness gate for US_HIGHEST / EU_HIGHEST (opt-in, default False)
    enable_us_eu_fresh_cycle_gate: bool = False
    us_eu_fresh_cycle_max_age_hours: float = 4.0
    us_eu_fresh_cycle_max_gap_c: float = 0.8
    # V6.5.5 structural entry safeguards (all strictly opt-in, default disabled for 0-diff v6.5.4)
    use_mass_valid_book_dist: bool = False
    event_level_anomaly_kill_switch: bool = False
    require_wn3_ready_early_premarket_hours: float | None = None

    @classmethod
    def from_manifest(cls, manifest: StrategyVersionRecord) -> "StrategyParams":
        raw = manifest.config_json or {}
        known = {k: raw[k] for k in cls.model_fields if k in raw}
        if "clv_horizons_minutes" in known:
            known["clv_horizons_minutes"] = tuple(int(x) for x in known["clv_horizons_minutes"])
        if "high_mae_highest_stations" in known:
            known["high_mae_highest_stations"] = tuple(
                str(x).strip().upper()
                for x in known["high_mae_highest_stations"]
                if str(x).strip()
            )
        return cls(**known)


def v2_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return the V2 ``kelly-multi-strict-v2`` manifest with market shrinkage, Multi-Kelly & maker guards."""
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v2",
        description="V2 Multi-Outcome Fractional Kelly with market shrinkage, blackout/SPECI guards & strict fills",
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            "post_only": True,
            "phases": [PHASE_PREMARKET, PHASE_INTRADAY],
            "enable_buy_no": True,
            "enable_market_shrinkage": True,
            "enable_multi_kelly": True,
            "enable_blackout_windows": False,
            "strict_maker_fills": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v3_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return the V3 ``kelly-multi-strict-v3`` manifest with Contour 2 blackout, TTL & crash-guard fixes."""
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v3",
        description=(
            "V3 Multi-Outcome Fractional Kelly with blackout windows, 45m resting TTL, "
            "all-day anomaly kill-switch, upgraded crash guard & strict fresh-book fills"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            "post_only": True,
            "phases": [PHASE_PREMARKET, PHASE_INTRADAY],
            "enable_buy_no": True,
            "enable_market_shrinkage": True,
            "market_shrinkage_us": 0.30,
            "market_shrinkage_intl": 0.15,
            "enable_multi_kelly": True,
            "enable_blackout_windows": True,
            "max_anomaly_divergence": 0.18,
            "anomaly_divergence_intraday": True,
            "strict_maker_fills": True,
            "enforce_fresh_executor_books": True,
            "max_order_age_minutes": 45.0,
            "crash_cancel_ask_threshold": 0.05,
            "crash_cancel_drop_ratio": 0.60,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v3_1_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return the V3.1 ``kelly-multi-strict-v3.1`` manifest fixing micro-profit exits & expensive BUY NO."""
    base_cfg = dict(v3_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v3.1",
        description=(
            "V3.1 Patch: V3 protections + minimum +4c convergence take-profit "
            "and max_buy_no_price=0.65 cap against asymmetric heavy-NO drawdowns"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **base_cfg,
            "profit_take_min_profit": 0.04,
            "max_buy_no_price": 0.65,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v4_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return the V4 ``kelly-multi-strict-v4`` manifest with spread-inside quoting & selective IOC taker."""
    base_cfg = dict(v3_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v4",
        description="V4 Multi-Outcome Fractional Kelly with spread-inside quoting & selective IOC taker (>=12c outside blackout)",
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **base_cfg,
            "spread_inside_edge_share": 0.25,
            "spread_inside_min_spread": 0.04,
            "spread_inside_max_improve": 0.05,
            "spread_inside_reprice_ticks": 2,
            "enable_selective_taker": True,
            "taker_min_net_edge": 0.12,
            "taker_max_spread": 0.10,
            "cancel_resting_on_blackout": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v5_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V5 ``kelly-multi-strict-v5``: V4 spread-inside + selective NO-only IOC taker."""
    v4_cfg = dict(v4_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v5",
        description="V5 Multi-Outcome Fractional Kelly with spread-inside quoting & selective NO-only IOC taker (>=12c outside blackout)",
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v4_cfg,
            "taker_no_only": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6 ``kelly-multi-strict-v6``: NO-Only passive bid+1t + selective NO IOC taker."""
    v5_cfg = dict(v5_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6",
        description="V6 Multi-Outcome Fractional Kelly NO-Only passive quoting + selective NO IOC taker (>=12c outside blackout, no spread-inside)",
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v5_cfg,
            "enable_buy_yes": False,
            "spread_inside_edge_share": 0.0,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_1_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.1 ``kelly-multi-strict-v6.1``: V6 NO-Only passive+taker ranked by ROI (edge / limit)."""
    v6_cfg = dict(v6_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.1",
        description="V6.1 Multi-Outcome Fractional Kelly NO-Only + ROI ranking (edge/limit), no spread-inside, selective NO IOC taker",
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_cfg,
            "rank_candidates_by_roi": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_1_1_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.1.1 ``kelly-multi-strict-v6.1.1``: V6.1 + stale SELL exit cancellation guard."""
    v6_1_cfg = dict(v6_1_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.1.1",
        description=(
            "V6.1.1 Patch: V6.1 NO-Only + ROI ranking + cancels stale resting SELL exit orders "
            "when Fair recovers above limit or YES bucket is ZEROED (NO guaranteed $1.00)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_1_cfg,
            "cancel_stale_exit_orders": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_1_2_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.1.2 ``kelly-multi-strict-v6.1.2``: V6.1.1 + modal NO guard (A+B) + entry fee exit floor."""
    v6_1_1_cfg = dict(v6_1_1_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.1.2",
        description=(
            "V6.1.2 Patch: V6.1.1 + min_buy_no_price=0.45 / max_buy_no_price=0.70, "
            "modal-bucket BUY NO guard (min_edge=0.11, 0.5x Kelly), and entry taker fee profit-take floor (+4c)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_1_1_cfg,
            "min_buy_no_price": 0.45,
            "max_buy_no_price": 0.70,
            "modal_no_min_edge": 0.11,
            "modal_no_kelly_multiplier": 0.5,
            "profit_take_min_profit": 0.04,
            "account_entry_fee_in_profit_take": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_2_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.2 ``kelly-multi-strict-v6.2``: Phase P2 fixes (S1 anti-selection, S3 NO band, S4 Kelly fee pricing)."""
    v6_1_2_cfg = dict(v6_1_2_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.2",
        description=(
            "V6.2 Phase P2: restores positive-CLV NO band [0.58, 0.86], fixes US taker anti-selection "
            "(require_valid_market_shrinkage_for_taker + aligned shrinkage=0.25/anomaly=0.24/taker_edge=0.09/"
            "taker_max_spread=0.05), accounts taker fees in Multi-Outcome Kelly, modal NO guard 0.12 / 0.35x"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_1_2_cfg,
            "min_buy_no_price": 0.58,
            "max_buy_no_price": 0.86,
            "modal_no_min_edge": 0.12,
            "modal_no_kelly_multiplier": 0.35,
            "market_shrinkage_us": 0.25,
            "max_anomaly_divergence": 0.24,
            "taker_min_net_edge": 0.09,
            "taker_max_spread": 0.05,
            "require_valid_market_shrinkage_for_taker": True,
            "account_fees_in_kelly": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3 ``kelly-multi-strict-v6.3``: Maker-First & anti-Winner's-Curse guards (Phase P3)."""
    v6_2_cfg = dict(v6_2_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3",
        description=(
            "V6.3 Phase P3: Maker-First execution (forbids IOC taker on Premarket HIGHEST, sniper taker "
            "net_edge>=0.11 & spread<=0.04), anti-anomaly 0.18, Premarket HIGHEST shrinkage=0.30, "
            "max_trades_per_event=2, max_event_exposure_usd=$6.0"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_2_cfg,
            "taker_min_net_edge": 0.11,
            "taker_max_spread": 0.04,
            "taker_forbid_premarket_highest": True,
            "max_anomaly_divergence": 0.18,
            "market_shrinkage_premarket_highest": 0.30,
            "max_trades_per_event": 2,
            "max_event_exposure_usd": 6.0,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_1_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.1 ``kelly-multi-strict-v6.3.1``: V6.3 Maker-First & DD guards + safe NO band [0.45, 0.70]."""
    v6_3_cfg = dict(v6_3_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.1",
        description=(
            "V6.3.1 Patch: V6.3 Maker-First, sniper taker >=11c, anti-anomaly 0.18, max 2 trades/$6 per event "
            "+ safe NO band [0.45, 0.70] matching V6.1.2 tail risk symmetry"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_cfg,
            "min_buy_no_price": 0.45,
            "max_buy_no_price": 0.70,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_2_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.2 ``kelly-multi-strict-v6.3.2``: V6.3.1 + pre-OOS high-MAE HIGHEST station selectivity."""
    v6_3_1_cfg = dict(v6_3_1_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.2",
        description=(
            "V6.3.2 OOS Selectivity: V6.3.1 + extra +4c required edge and 0.35 market shrinkage "
            "on strictly pre-OOS (<= 2026-11-24) top-8 high-MAE HIGHEST stations while keeping LOWEST unpenalized"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_1_cfg,
            "high_mae_highest_stations": [
                "KATL",
                "KDAL",
                "KDEN",
                "KLGA",
                "KORD",
                "LSZH",
                "RJTT",
                "UUWW",
            ],
            "high_mae_highest_extra_edge": 0.04,
            "high_mae_highest_shrinkage": 0.35,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_3_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.3 ``kelly-multi-strict-v6.3.3``: V6.3.2 + 100% Pure Post-Only Maker (no IOC taker)."""
    v6_3_2_cfg = dict(v6_3_2_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.3",
        description=(
            "V6.3.3 Pure Post-Only Maker: V6.3.2 OOS station selectivity + enable_selective_taker=False "
            "(eliminates 10% weather_fees taker drag and negative taker CLV while keeping +2.3c maker CLV)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_2_cfg,
            "enable_selective_taker": False,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_4_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.4 ``kelly-multi-strict-v6.3.4``: V6.3.3 + forbid_intraday_buy_no=True (Premarket-First Pure Maker)."""
    v6_3_3_cfg = dict(v6_3_3_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.4",
        description=(
            "V6.3.4 Premarket-First Pure Maker: V6.3.3 + forbid_intraday_buy_no=True "
            "(eliminates intraday passive BUY NO adverse selection; cancels resting Premarket NO orders on intraday start)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_3_cfg,
            "forbid_intraday_buy_no": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_5_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.5 ``kelly-multi-strict-v6.3.5``: V6.3.3 + P0 execution/Kelly/log-pool fixes & active maker TP."""
    v6_3_3_cfg = dict(v6_3_3_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.5",
        description=(
            "V6.3.5 P0+LogPool Maker: V6.3.3 + passive tick-join/modal quote fix, log-opinion market shrinkage, "
            "open-inventory-aware Multi-Kelly ($6 event cap), and faster zero-fee Maker profit-take (+2c / <=1.5c rem)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_3_cfg,
            "fix_passive_limit_and_modal_quote": True,
            "use_log_opinion_market_shrinkage": True,
            "fix_multi_kelly_event_cap": True,
            "profit_take_min_profit": 0.02,
            "convergence_edge": 0.015,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_6_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.6 ``kelly-multi-strict-v6.3.6``: V6.3.5 (P0+LogPool+TP) + V6.3.4 forbid_intraday_buy_no=True."""
    v6_3_5_cfg = dict(v6_3_5_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.6",
        description=(
            "V6.3.6 Premarket-First LogPool Maker: V6.3.5 (tick-join/modal quote fix, log-opinion market shrinkage, "
            "open-inventory-aware Multi-Kelly, faster +2c Maker TP) + V6.3.4 forbid_intraday_buy_no=True"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_5_cfg,
            "forbid_intraday_buy_no": True,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_4_0_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.4.0 ``kelly-multi-strict-v6.4.0``: V6.3.3 + selective passive Maker BUY YES on LOWEST & Post-Peak Lock."""
    v6_3_3_cfg = dict(v6_3_3_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.4.0",
        description=(
            "V6.4.0 Selective Maker BUY YES: V6.3.3 Pure Post-Only Maker + passive BUY YES strictly on "
            "LOWEST polarity in [0.20, 0.55] and late intraday Post-Peak Lock in [0.45, 0.88] (raw >= 0.70)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_3_cfg,
            "enable_buy_yes_lowest": True,
            "lowest_buy_yes_min_price": 0.20,
            "lowest_buy_yes_max_price": 0.55,
            "enable_buy_yes_post_peak_lock": True,
            "post_peak_highest_local_hour": 16.5,
            "post_peak_lowest_local_hour": 10.0,
            "post_peak_min_raw_prob": 0.70,
            "post_peak_min_price": 0.45,
            "post_peak_max_price": 0.88,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_4_1_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.4.1 ``kelly-multi-strict-v6.4.1``: V6.3.5 + FLB NO band [0.20, 0.80], logit-AS edge & shoulder/lock YES."""
    v6_3_5_cfg = dict(v6_3_5_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.4.1",
        description=(
            "V6.4.1 FLB Pure Maker: V6.3.5 + expanded BUY NO [0.20, 0.80] capturing overpriced near-term favorites, "
            "logit-AS edge scaling, 3-10h pre-peak shoulder BUY YES [0.12, 0.35], and Post-Peak Lock BUY YES (>=0.78)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_5_cfg,
            "min_buy_no_price": 0.20,
            "max_buy_no_price": 0.80,
            "modal_no_kelly_multiplier": 0.70,
            "use_logit_as_edge": True,
            "enable_shoulder_buy_yes": True,
            "shoulder_yes_min_mode_mid": 0.50,
            "shoulder_yes_min_price": 0.12,
            "shoulder_yes_max_price": 0.35,
            "shoulder_yes_min_edge": 0.07,
            "shoulder_yes_min_hours_to_peak": 3.0,
            "shoulder_yes_max_hours_to_peak": 10.0,
            "enable_buy_yes_post_peak_lock": True,
            "post_peak_highest_local_hour": 16.5,
            "post_peak_lowest_local_hour": 10.0,
            "post_peak_min_raw_prob": 0.78,
            "post_peak_min_price": 0.50,
            "post_peak_max_price": 0.88,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_7_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.7 ``kelly-multi-strict-v6.3.7``: V6.3.6 + Logit-AS edge, Premarket FLB NO (0.78), Synoptic Cluster Cap & Compounding."""
    v6_3_6_cfg = dict(v6_3_6_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.7",
        description=(
            "V6.3.7 Premarket-FLB + Synoptic Risk: V6.3.6 (forbid_intraday_buy_no=True preserved) + "
            "logit-AS edge scaling, premarket FLB BUY NO <=0.78, station/synoptic cluster exposure caps ($8/$18), "
            "and realized-PnL bankroll compounding"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_6_cfg,
            "use_logit_as_edge": True,
            "premarket_flb_max_buy_no_price": 0.78,
            "enable_synoptic_cluster_cap": True,
            "max_station_exposure_usd": 8.0,
            "max_cluster_exposure_usd": 18.0,
            "enable_bankroll_compounding": True,
            "compounding_floor_usd": 50.0,
            "compounding_cap_usd": 500.0,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_8_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.8 ``kelly-multi-strict-v6.3.8``: LIVE V6.3.4 + open-inventory-aware Kelly, Synoptic Cluster Cap & Compounding."""
    v6_3_4_cfg = dict(v6_3_4_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.8",
        description=(
            "V6.3.8 V6.3.4+Risk+Compounding: LIVE V6.3.4 + open-inventory-aware Multi-Kelly, "
            "station/synoptic cluster exposure caps ($8/$18), and realized-PnL bankroll compounding"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_4_cfg,
            "fix_multi_kelly_event_cap": True,
            "enable_synoptic_cluster_cap": True,
            "max_station_exposure_usd": 8.0,
            "max_cluster_exposure_usd": 18.0,
            "enable_bankroll_compounding": True,
            "compounding_floor_usd": 50.0,
            "compounding_cap_usd": 500.0,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_4a_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.4a ``kelly-multi-strict-v6.3.4a``: V6.3.4 + anti-fishing, <=24h premarket lead, reprice/SELL hygiene & smart early exit (40% reserve)."""
    v6_3_4_cfg = dict(v6_3_4_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.4a",
        description=(
            "V6.3.4a Execution Hygiene: V6.3.4 (40% reserve) + reprice param fix & 3-tick SELL hysteresis, "
            "two-sided <=15c NO book filter (anti-fishing), <=24h premarket lead cap (no D+2), "
            "and smart EARLY_EXIT_METAR_EROSION (>=fair floor & no HIGHEST exit before 09:00 local)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_4_cfg,
            "fix_reprice_pass_params": True,
            "exit_reprice_hysteresis_ticks": 3,
            "require_two_sided_buy_no": True,
            "max_buy_no_spread": 0.15,
            "max_premarket_lead_hours": 24.0,
            "early_exit_min_fair_floor": True,
            "early_exit_min_local_hour_highest": 9.0,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_6a_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.6a ``kelly-multi-strict-v6.3.6a``: V6.3.6 + anti-fishing, <=24h premarket lead, reprice/SELL hygiene & smart early exit (40% reserve)."""
    v6_3_6_cfg = dict(v6_3_6_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.6a",
        description=(
            "V6.3.6a Execution Hygiene: V6.3.6 (40% reserve) + reprice param fix & 3-tick SELL hysteresis, "
            "two-sided <=15c NO book filter (anti-fishing), <=24h premarket lead cap (no D+2), "
            "and smart EARLY_EXIT_METAR_EROSION (>=fair floor & no HIGHEST exit before 09:00 local)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **v6_3_6_cfg,
            "fix_reprice_pass_params": True,
            "exit_reprice_hysteresis_ticks": 3,
            "require_two_sided_buy_no": True,
            "max_buy_no_spread": 0.15,
            "max_premarket_lead_hours": 24.0,
            "early_exit_min_fair_floor": True,
            "early_exit_min_local_hour_highest": 9.0,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_4b_f1_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.4b-F1 ``kelly-multi-strict-v6.3.4b-f1``: V6.3.4a + block BUY NO on market modal bucket (dist>=1)."""
    base_cfg = dict(v6_3_4a_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.4b-f1",
        description=(
            "V6.3.4b-F1 Mode Guard: V6.3.4a + blocks BUY NO directly on the market modal bucket (dist>=1) "
            "while preserving the 45-70c maker band and intraday exits"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **base_cfg,
            "min_buy_no_dist_from_market_mode_by_segment": {"ALL": 1},
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_4b_f4_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.4b-F4 ``kelly-multi-strict-v6.3.4b-f4``: V6.3.4a + US/EU outer flanks (dist>=2, |Δμ|<=0.8C) & LOWEST/INTL dist>=1."""
    base_cfg = dict(v6_3_4a_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.4b-f4",
        description=(
            "V6.3.4b-F4 Flank Selectivity: V6.3.4a + blocks market mode (dist>=1 on LOWEST/INTL, "
            "dist>=2 & |μ_mod-μ_mkt|<=0.8C on US/EU HIGHEST) with premarket FLB cap 0.88 for outer flanks"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **base_cfg,
            "min_buy_no_dist_from_market_mode_by_segment": {
                "US_HIGHEST": 2,
                "EU_HIGHEST": 2,
                "OTHER_INTL_HIGHEST": 1,
                "LOWEST": 1,
            },
            "max_buy_no_center_disagreement_c_by_segment": {
                "US_HIGHEST": 0.8,
                "EU_HIGHEST": 0.8,
            },
            "premarket_flb_max_buy_no_price": 0.88,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_4b_m4_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.3.4b-M4 ``kelly-multi-strict-v6.3.4b-m4``: V6.3.4a + US/EU market-center μ-anchor (preserving σ) & dist>=1."""
    base_cfg = dict(v6_3_4a_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.3.4b-m4",
        description=(
            "V6.3.4b-M4 Center-Anchored Flanks: V6.3.4a + premarket BUY NO center μ anchored to market on "
            "US/EU HIGHEST (1.0) and OTHER_INTL (0.25) with LOWEST untouched (0.0), preserving σ_model, "
            "blocking market modal bucket (dist>=1) with premarket FLB cap 0.88"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **base_cfg,
            "min_buy_no_dist_from_market_mode_by_segment": {"ALL": 1},
            "buy_no_market_center_anchor_by_segment": {
                "US_HIGHEST": 1.0,
                "EU_HIGHEST": 1.0,
                "OTHER_INTL_HIGHEST": 0.25,
                "LOWEST": 0.0,
            },
            "premarket_flb_max_buy_no_price": 0.88,
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_3_4b_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return canonical V6.3.4b ``kelly-multi-strict-v6.3.4b`` (proven F4 outer-flank winner on 10d 5m replay)."""
    f4 = v6_3_4b_f4_multi_kelly_strict_manifest(created_at_utc)
    return f4.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.3.4b",
            "description": (
                "V6.3.4b Flank Selectivity (canonical F4 winner): V6.3.4a (40% reserve) + blocks market modal bucket "
                "(dist>=1 on LOWEST/OTHER_INTL, dist>=2 & |μ_mod-μ_mkt|<=0.8C on US/EU HIGHEST) "
                "with premarket FLB BUY NO cap 0.88 for outer flanks"
            ),
        }
    )


def v6_5_0_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.5.0 ``kelly-multi-strict-v6.5.0``: V6.3.4b + no_tp, symF4 (US/EU LOWEST dist>=2) & 70-84c BUY NO band."""
    base_cfg = dict(v6_3_4b_multi_kelly_strict_manifest(created_at_utc).config_json)
    return StrategyVersionRecord(
        strategy_version="kelly-multi-strict-v6.5.0",
        description=(
            "V6.5.0 No-TP + SymF4 + 70-84c Maker: V6.3.4b (40% reserve, LIVE 30s stale limit) + "
            "disable_profit_take=True (keeps EARLY_EXIT), BUY NO price corridor [0.70, 0.84] across premarket & intraday, "
            "and symmetric US/EU LOWEST market-mode distance guard (dist>=2)"
        ),
        reference_bankroll=100.0,
        kelly_fraction=0.2,
        max_bucket_usd=5.0,
        max_city_exposure_usd=8.0,
        intraday_cash_reserve_ratio=0.4,
        min_edge=0.05,
        min_top_liquidity_usd=5.0,
        stale_feed_seconds=30,
        cutoff_minutes_before_settlement=30,
        config_json={
            **base_cfg,
            "disable_profit_take": True,
            "disable_early_exit": False,
            "min_buy_no_price": 0.70,
            "max_buy_no_price": 0.84,
            "premarket_flb_max_buy_no_price": 0.84,
            "min_buy_no_dist_from_market_mode_by_segment": {
                "US_HIGHEST": 2,
                "EU_HIGHEST": 2,
                "US_LOWEST": 2,
                "EU_LOWEST": 2,
                "OTHER_INTL_HIGHEST": 1,
                "OTHER_INTL_LOWEST": 1,
                "LOWEST": 1,
            },
        },
        is_active=False,
        created_at_utc=created_at_utc or datetime.now(timezone.utc),
    )


def v6_5_1_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.5.1 ``kelly-multi-strict-v6.5.1``: V6.5.0 + disable_early_exit_highest=True."""
    base = v6_5_0_multi_kelly_strict_manifest(created_at_utc)
    return base.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.5.1",
            "description": (
                "V6.5.1 No-TP + SymF4 + 70-84c + No-EE-HIGHEST Maker: V6.5.0 (40% reserve, LIVE 30s stale limit, "
                "disable_profit_take=True, [0.70, 0.84], symF4) + disable_early_exit_highest=True "
                "(keeps EARLY_EXIT on LOWEST only)"
            ),
            "config_json": {
                **dict(base.config_json),
                "disable_early_exit_highest": True,
            },
            "is_active": False,
        }
    )


def v6_5_2_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.5.2 ``kelly-multi-strict-v6.5.2``: V6.5.0 + full hold-to-settlement (disable_early_exit=True)."""
    base = v6_5_0_multi_kelly_strict_manifest(created_at_utc)
    return base.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.5.2",
            "description": (
                "V6.5.2 Full Hold-to-Settlement + SymF4 + 70-84c Maker: V6.5.0 (40% reserve, LIVE 30s stale limit, "
                "disable_profit_take=True, [0.70, 0.84], symF4) + disable_early_exit=True"
            ),
            "config_json": {
                **dict(base.config_json),
                "disable_early_exit": True,
                "disable_early_exit_highest": False,
            },
            "is_active": False,
        }
    )


def v6_5_3_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.5.3 ``kelly-multi-strict-v6.5.3``: V6.5.1 + uniform 0.8°C center-disagreement gate across all segments."""
    base = v6_5_1_multi_kelly_strict_manifest(created_at_utc)
    return base.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.5.3",
            "description": (
                "V6.5.3 Uniform Center-Gap Guard (0.8°C): V6.5.1 (No-TP + SymF4 + 70-84c + No-EE-HIGHEST Maker) + "
                "max_buy_no_center_disagreement_c_by_segment=0.8 across all segments (US/EU/OTHER_INTL/LOWEST)"
            ),
            "config_json": {
                **dict(base.config_json),
                "max_buy_no_center_disagreement_c_by_segment": {
                    "US_HIGHEST": 0.8,
                    "EU_HIGHEST": 0.8,
                    "OTHER_INTL_HIGHEST": 0.8,
                    "OTHER_INTL_LOWEST": 0.8,
                    "LOWEST": 0.8,
                },
            },
            "is_active": False,
        }
    )


def v6_5_4_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.5.4 ``kelly-multi-strict-v6.5.4``: V6.5.3 + empty ``high_mae_highest_stations`` for WN3 brains."""
    base = v6_5_3_multi_kelly_strict_manifest(created_at_utc)
    return base.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.5.4",
            "description": (
                "V6.5.4 WN3 Clear High-MAE List (0.8°C): V6.5.3 (No-TP + SymF4 + 70-84c + No-EE-HIGHEST + "
                "uniform 0.8°C center-gap) + high_mae_highest_stations=[] (WN3 eliminated legacy US MAE penalty)"
            ),
            "config_json": {
                **dict(base.config_json),
                "high_mae_highest_stations": [],
            },
            "is_active": False,
        }
    )


def v6_5_5_multi_kelly_strict_manifest(created_at_utc: datetime | None = None) -> StrategyVersionRecord:
    """Return V6.5.5 ``kelly-multi-strict-v6.5.5``: V6.5.4 + mass valid_book_dist & early D-2 WN3 wait."""
    base = v6_5_4_multi_kelly_strict_manifest(created_at_utc)
    return base.model_copy(
        update={
            "strategy_version": "kelly-multi-strict-v6.5.5",
            "description": (
                "V6.5.5 Structural Entry Safeguards: V6.5.4 + mass-based valid_book_dist (>=3 buckets & >=80% mass) "
                "and early D-2 WAIT_WN3_COVERAGE (>18h to local midnight)"
            ),
            "config_json": {
                **dict(base.config_json),
                "use_mass_valid_book_dist": True,
                "require_wn3_ready_early_premarket_hours": 18.0,
            },
            "is_active": False,
        }
    )


# --------------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------------
STRATEGY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS strategy_audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT,
    bucket_id TEXT,
    decision TEXT NOT NULL,
    reason_codes_json TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    model_version TEXT NOT NULL REFERENCES model_versions(model_version),
    strategy_version TEXT NOT NULL REFERENCES strategy_versions(strategy_version),
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS strategy_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_strategy_audit_decision_ts
    ON strategy_audit_log(decision, created_at_utc);
CREATE INDEX IF NOT EXISTS idx_strategy_audit_created_ts
    ON strategy_audit_log(created_at_utc DESC, audit_id DESC);
"""

PAUSE_KEY = "operator_paused"


class AuditEntry(BaseModel):
    """Structured decision-reason audit row."""

    audit_id: int
    event_id: str | None = None
    bucket_id: str | None = None
    decision: str
    reason_codes: list[str] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)
    model_version: str
    strategy_version: str
    created_at_utc: datetime


def _iso(ts: datetime) -> str:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat()


def _dt(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _col(row: Any, name: str, default: Any = None) -> Any:
    try:
        val = row[name]
        return default if val is None else val
    except (KeyError, IndexError):
        return default


class StrategyStore:
    """Async persistence for signals, orders, fills, positions, CLV, audit log and pause state."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._ensured_models: set[str] = set()

    async def ensure_schema(self) -> None:
        await self.db.conn.executescript(STRATEGY_SCHEMA_SQL)
        await self.db.conn.commit()

    # ---- versions -------------------------------------------------------------------------
    async def ensure_model_version(self, model_version: str, now: datetime) -> None:
        if model_version in self._ensured_models:
            return
        await self.db.conn.execute(
            """
            INSERT OR IGNORE INTO model_versions (
                model_version, model_type, description, feature_schema_hash,
                config_json, is_active, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (
                model_version,
                "external",
                f"Auto-registered Model Version {model_version}",
                "unknown",
                "{}",
                _iso(now),
            ),
        )
        await self.db.conn.commit()
        self._ensured_models.add(model_version)

    async def register_strategy_version(self, record: StrategyVersionRecord) -> StrategyVersionRecord:
        """Register an immutable Strategy Version; re-registering identical content is a no-op."""
        existing = {r.strategy_version: r for r in await self.db.list_strategy_versions()}
        prior = existing.get(record.strategy_version)
        if prior is not None:
            left = prior.model_dump(exclude={"created_at_utc", "is_active"})
            right = record.model_dump(exclude={"created_at_utc", "is_active"})
            if isinstance(left.get("config_json"), dict):
                left["config_json"] = {k: v for k, v in left["config_json"].items() if k != "ui_hidden"}
            if isinstance(right.get("config_json"), dict):
                right["config_json"] = {k: v for k, v in right["config_json"].items() if k != "ui_hidden"}
            if left != right:
                raise ValueError(
                    f"Strategy Version {record.strategy_version!r} is immutable; "
                    "register changed rules under a new strategy_version identifier."
                )
            return prior
        await self.db.conn.execute(
            """
            INSERT INTO strategy_versions (
                strategy_version, description, reference_bankroll, kelly_fraction,
                max_bucket_usd, max_city_exposure_usd, intraday_cash_reserve_ratio,
                min_edge, min_top_liquidity_usd, stale_feed_seconds,
                cutoff_minutes_before_settlement, config_json, is_active, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.strategy_version,
                record.description,
                record.reference_bankroll,
                record.kelly_fraction,
                record.max_bucket_usd,
                record.max_city_exposure_usd,
                record.intraday_cash_reserve_ratio,
                record.min_edge,
                record.min_top_liquidity_usd,
                record.stale_feed_seconds,
                record.cutoff_minutes_before_settlement,
                json.dumps(record.config_json),
                0,
                _iso(record.created_at_utc),
            ),
        )
        await self.db.conn.commit()
        return record

    # ---- pause state ----------------------------------------------------------------------
    async def is_paused(self) -> bool:
        async with self.db.conn.execute(
            "SELECT value FROM strategy_state WHERE key = ?", (PAUSE_KEY,)
        ) as cur:
            row = await cur.fetchone()
        return row is not None and row["value"] == "1"

    async def set_paused(self, paused: bool, now: datetime) -> None:
        await self.db.conn.execute(
            """
            INSERT INTO strategy_state (key, value, updated_at_utc) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at_utc = excluded.updated_at_utc
            """,
            (PAUSE_KEY, "1" if paused else "0", _iso(now)),
        )
        await self.db.conn.commit()

    # ---- audit ----------------------------------------------------------------------------
    async def add_audit(
        self,
        *,
        decision: str,
        reason_codes: list[str],
        model_version: str,
        strategy_version: str,
        now: datetime,
        event_id: str | None = None,
        bucket_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        await self.db.conn.execute(
            """
            INSERT INTO strategy_audit_log (
                event_id, bucket_id, decision, reason_codes_json, detail_json,
                model_version, strategy_version, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                bucket_id,
                decision,
                json.dumps(reason_codes),
                json.dumps(detail or {}, default=str),
                model_version,
                strategy_version,
                _iso(now),
            ),
        )
        await self.db.conn.commit()

    async def list_audit(self, *, limit: int = 200, event_id: str | None = None) -> list[AuditEntry]:
        sql = "SELECT * FROM strategy_audit_log"
        params: list[Any] = []
        if event_id is not None:
            sql += " WHERE event_id = ?"
            params.append(event_id)
        sql += " ORDER BY audit_id DESC LIMIT ?"
        params.append(limit)
        async with self.db.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [
            AuditEntry(
                audit_id=r["audit_id"],
                event_id=r["event_id"],
                bucket_id=r["bucket_id"],
                decision=r["decision"],
                reason_codes=json.loads(r["reason_codes_json"]),
                detail=json.loads(r["detail_json"]),
                model_version=r["model_version"],
                strategy_version=r["strategy_version"],
                created_at_utc=_dt(r["created_at_utc"]),
            )
            for r in rows
        ]

    # ---- signals --------------------------------------------------------------------------
    async def insert_signal(self, s: SignalCard) -> None:
        await self.db.conn.execute(
            """
            INSERT INTO signals (
                signal_id, event_id, station_icao, bucket_id, bucket_label, phase, side,
                outcome_side, fair_probability, limit_price, target_exit_price, edge,
                suggested_size_usd, reason_codes_json, model_version, strategy_version, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                s.signal_id,
                s.event_id,
                s.station_icao,
                s.bucket_id,
                s.bucket_label,
                s.phase,
                s.side,
                s.outcome_side,
                s.fair_probability,
                s.limit_price,
                s.target_exit_price,
                s.edge,
                s.suggested_size_usd,
                json.dumps(s.reason_codes),
                s.model_version,
                s.strategy_version,
                _iso(s.created_at_utc),
            ),
        )
        await self.db.conn.commit()

    async def list_signals(self, *, limit: int = 200) -> list[SignalCard]:
        async with self.db.conn.execute(
            "SELECT * FROM signals ORDER BY created_at_utc DESC, rowid DESC LIMIT ?", (limit,)
        ) as cur:
            rows = await cur.fetchall()
        return [
            SignalCard(
                signal_id=r["signal_id"],
                event_id=r["event_id"],
                station_icao=r["station_icao"],
                bucket_id=r["bucket_id"],
                bucket_label=r["bucket_label"],
                phase=r["phase"],
                side=r["side"],
                outcome_side=_col(r, "outcome_side", "YES"),
                fair_probability=r["fair_probability"],
                limit_price=r["limit_price"],
                target_exit_price=r["target_exit_price"],
                edge=r["edge"],
                suggested_size_usd=r["suggested_size_usd"],
                reason_codes=json.loads(r["reason_codes_json"]),
                model_version=r["model_version"],
                strategy_version=r["strategy_version"],
                created_at_utc=_dt(r["created_at_utc"]),
            )
            for r in rows
        ]

    async def latest_entry_fair(
        self,
        event_id: str,
        bucket_id: str,
        outcome_side: Literal["YES", "NO"] = "YES",
    ) -> float | None:
        async with self.db.conn.execute(
            """
            SELECT fair_probability FROM signals
            WHERE event_id = ? AND bucket_id = ? AND side = 'BUY' AND outcome_side = ?
            ORDER BY created_at_utc DESC, rowid DESC LIMIT 1
            """,
            (event_id, bucket_id, outcome_side),
        ) as cur:
            row = await cur.fetchone()
        return None if row is None else float(row["fair_probability"])

    # ---- orders ---------------------------------------------------------------------------
    async def insert_order(self, o: MakerOrder) -> None:
        await self.db.conn.execute(
            """
            INSERT OR REPLACE INTO orders (
                order_id, event_id, station_icao, bucket_id, token_id, side, outcome_side,
                limit_price, size_shares, size_usd, post_only, phase, status, expected_edge,
                model_version, strategy_version, created_at_utc, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                o.order_id,
                o.event_id,
                o.station_icao,
                o.bucket_id,
                o.token_id,
                o.side,
                o.outcome_side,
                o.limit_price,
                o.size_shares,
                o.size_usd,
                int(o.post_only),
                o.phase,
                o.status,
                o.expected_edge,
                o.model_version,
                o.strategy_version,
                _iso(o.created_at_utc),
                _iso(o.updated_at_utc),
            ),
        )
        await self.db.conn.commit()

    async def set_order_status(self, order_id: str, status: str, now: datetime) -> None:
        await self.db.conn.execute(
            "UPDATE orders SET status = ?, updated_at_utc = ? WHERE order_id = ?",
            (status, _iso(now), order_id),
        )
        await self.db.conn.commit()

    @staticmethod
    def _row_to_order(r: Any) -> MakerOrder:
        return MakerOrder(
            order_id=r["order_id"],
            event_id=r["event_id"],
            station_icao=r["station_icao"],
            bucket_id=r["bucket_id"],
            token_id=r["token_id"],
            side=r["side"],
            outcome_side=_col(r, "outcome_side", "YES"),
            limit_price=r["limit_price"],
            size_shares=r["size_shares"],
            size_usd=r["size_usd"],
            post_only=bool(r["post_only"]),
            phase=r["phase"],
            status=r["status"],
            expected_edge=_col(r, "expected_edge", None),
            model_version=r["model_version"],
            strategy_version=r["strategy_version"],
            created_at_utc=_dt(r["created_at_utc"]),
            updated_at_utc=_dt(r["updated_at_utc"]),
        )

    async def list_orders(
        self,
        *,
        status: str | None = None,
        event_id: str | None = None,
        limit: int = 500,
    ) -> list[MakerOrder]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if event_id is not None:
            clauses.append("event_id = ?")
            params.append(event_id)
        sql = "SELECT * FROM orders"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at_utc DESC, rowid DESC LIMIT ?"
        params.append(limit)
        async with self.db.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_order(r) for r in rows]

    async def list_resting_orders(self, event_id: str | None = None) -> list[MakerOrder]:
        sql = "SELECT * FROM orders WHERE status IN ('OPEN', 'PARTIAL')"
        params: list[Any] = []
        if event_id is not None:
            sql += " AND event_id = ?"
            params.append(event_id)
        sql += " ORDER BY created_at_utc, rowid"
        async with self.db.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_order(r) for r in rows]

    async def filled_shares_by_order(self) -> dict[str, float]:
        async with self.db.conn.execute(
            "SELECT order_id, SUM(fill_shares) AS filled FROM fills GROUP BY order_id"
        ) as cur:
            rows = await cur.fetchall()
        return {str(r["order_id"]): float(r["filled"]) for r in rows}

    # ---- fills / positions ----------------------------------------------------------------
    async def record_fill(self, fill: FillRecord, bucket_label: str) -> PositionRecord | None:
        """Persist a fill, roll into the Bucket position, and log expected vs realized edge."""
        pos = await self.get_open_position(fill.event_id, fill.bucket_id, outcome_side=fill.outcome_side)
        actual_edge_for_audit: float | None = None
        expected_edge_for_audit: float | None = fill.expected_edge

        if fill.side == "BUY":
            if pos is None:
                pos = PositionRecord(
                    position_id=f"pos-{uuid.uuid4().hex[:12]}",
                    event_id=fill.event_id,
                    station_icao=fill.station_icao,
                    bucket_id=fill.bucket_id,
                    bucket_label=bucket_label,
                    outcome_side=fill.outcome_side,
                    shares=0.0,
                    avg_entry_price=fill.fill_price,
                    cost_basis_usd=0.0,
                    mark_price=fill.fill_price,
                    expected_edge=fill.expected_edge,
                    model_version=fill.model_version,
                    strategy_version=fill.strategy_version,
                    updated_at_utc=fill.filled_at_utc,
                )
            prev_shares = pos.shares
            cost = pos.cost_basis_usd + fill.fill_usd
            shares = pos.shares + fill.fill_shares
            if fill.expected_edge is not None and shares > _EPS:
                prev_exp = pos.expected_edge if pos.expected_edge is not None else fill.expected_edge
                pos.expected_edge = round(
                    (prev_exp * prev_shares + fill.expected_edge * fill.fill_shares) / shares,
                    6,
                )
            pos.shares = shares
            pos.cost_basis_usd = cost
            pos.avg_entry_price = cost / shares if shares > 0 else fill.fill_price
            pos.realized_pnl_usd -= fill.fee_usd
            pos.mark_price = fill.fill_price
        else:
            if pos is None:
                await self.insert_fill(fill, commit=True)
                return None
            sold = min(fill.fill_shares, pos.shares)
            realized_delta = (fill.fill_price - pos.avg_entry_price) * sold - fill.fee_usd
            pos.realized_pnl_usd += realized_delta
            if sold > _EPS:
                actual_edge_for_audit = round(realized_delta / sold, 6)
                fill.realized_edge = actual_edge_for_audit
                pos.realized_edge = actual_edge_for_audit
            if pos.expected_edge is not None:
                expected_edge_for_audit = pos.expected_edge
                fill.expected_edge = pos.expected_edge
            pos.shares = max(0.0, pos.shares - sold)
            pos.cost_basis_usd = pos.avg_entry_price * pos.shares
            pos.mark_price = fill.fill_price
            if pos.shares <= _EPS:
                pos.shares = 0.0
                pos.cost_basis_usd = 0.0
                pos.status = "CLOSED"

        await self.insert_fill(fill, commit=False)
        if pos.status == "OPEN":
            upnl = round(pos.shares * pos.mark_price - pos.cost_basis_usd, 6)
            pos.unrealized_pnl_usd = 0.0 if abs(upnl) <= _EPS else upnl
        else:
            pos.unrealized_pnl_usd = 0.0
        pos.updated_at_utc = fill.filled_at_utc
        await self._upsert_position(pos)
        if fill.side == "SELL" and actual_edge_for_audit is not None:
            await self.db.conn.execute(
                """
                INSERT INTO strategy_audit_log (
                    event_id, bucket_id, decision, reason_codes_json, detail_json,
                    model_version, strategy_version, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fill.event_id,
                    fill.bucket_id,
                    R_TRADE_EDGE_REALIZED,
                    json.dumps([R_TRADE_EDGE_REALIZED]),
                    json.dumps(
                        {
                            "fill_id": fill.fill_id,
                            "order_id": fill.order_id,
                            "outcome_side": fill.outcome_side,
                            "entry_price": round(pos.avg_entry_price, 6),
                            "exit_price": round(fill.fill_price, 6),
                            "shares": round(fill.fill_shares, 6),
                            "expected_edge": expected_edge_for_audit,
                            "actual_edge": actual_edge_for_audit,
                            "edge_diff": (
                                round(actual_edge_for_audit - expected_edge_for_audit, 6)
                                if expected_edge_for_audit is not None
                                else None
                            ),
                            "is_maker": fill.is_maker,
                            "realized_pnl_usd": round(pos.realized_pnl_usd, 6),
                        }
                    ),
                    fill.model_version,
                    fill.strategy_version,
                    _iso(fill.filled_at_utc),
                ),
            )
        await self.db.conn.commit()
        return pos

    async def upsert_position(self, p: PositionRecord) -> None:
        await self.db.conn.execute(
            """
            INSERT INTO positions (
                position_id, event_id, station_icao, bucket_id, bucket_label, outcome_side,
                shares, avg_entry_price, cost_basis_usd, mark_price, unrealized_pnl_usd,
                realized_pnl_usd, expected_edge, realized_edge, status, model_version,
                strategy_version, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(position_id) DO UPDATE SET
                outcome_side = excluded.outcome_side,
                shares = excluded.shares,
                avg_entry_price = excluded.avg_entry_price,
                cost_basis_usd = excluded.cost_basis_usd,
                mark_price = excluded.mark_price,
                unrealized_pnl_usd = excluded.unrealized_pnl_usd,
                realized_pnl_usd = excluded.realized_pnl_usd,
                expected_edge = excluded.expected_edge,
                realized_edge = excluded.realized_edge,
                status = excluded.status,
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                p.position_id,
                p.event_id,
                p.station_icao,
                p.bucket_id,
                p.bucket_label,
                p.outcome_side,
                p.shares,
                p.avg_entry_price,
                p.cost_basis_usd,
                p.mark_price,
                p.unrealized_pnl_usd,
                p.realized_pnl_usd,
                p.expected_edge,
                p.realized_edge,
                p.status,
                p.model_version,
                p.strategy_version,
                _iso(p.updated_at_utc),
            ),
        )

    _upsert_position = upsert_position

    async def insert_fill(self, fill: FillRecord, *, commit: bool = True) -> None:
        """Persist an execution FillRecord via the StrategyStore seam."""
        await self.db.conn.execute(
            """
            INSERT OR REPLACE INTO fills (
                fill_id, order_id, event_id, station_icao, bucket_id, side, outcome_side,
                fill_price, fill_shares, fill_usd, fee_usd, is_maker, entry_midpoint,
                expected_edge, realized_edge, model_version, strategy_version, filled_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fill.fill_id,
                fill.order_id,
                fill.event_id,
                fill.station_icao,
                fill.bucket_id,
                fill.side,
                fill.outcome_side,
                fill.fill_price,
                fill.fill_shares,
                fill.fill_usd,
                fill.fee_usd,
                int(fill.is_maker),
                fill.entry_midpoint,
                fill.expected_edge,
                fill.realized_edge,
                fill.model_version,
                fill.strategy_version,
                _iso(fill.filled_at_utc),
            ),
        )
        if commit:
            await self.db.conn.commit()

    async def register_model_version(self, mv: ModelVersionRecord) -> ModelVersionRecord:
        """Insert a ModelVersionRecord idempotently without raw SQL in API handlers."""
        await self.db.conn.execute(
            """
            INSERT OR IGNORE INTO model_versions (
                model_version, model_type, description, feature_schema_hash,
                train_start_utc, train_end_utc, brier_score, pinball_loss,
                config_json, is_active, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mv.model_version,
                mv.model_type,
                mv.description,
                mv.feature_schema_hash,
                mv.train_start_utc.isoformat() if mv.train_start_utc else None,
                mv.train_end_utc.isoformat() if mv.train_end_utc else None,
                mv.brier_score,
                mv.pinball_loss,
                json.dumps(mv.config_json),
                int(mv.is_active),
                mv.created_at_utc.isoformat(),
            ),
        )
        await self.db.conn.commit()
        return mv

    @staticmethod
    def _row_to_position(r: Any) -> PositionRecord:
        return PositionRecord(
            position_id=r["position_id"],
            event_id=r["event_id"],
            station_icao=r["station_icao"],
            bucket_id=r["bucket_id"],
            bucket_label=r["bucket_label"],
            outcome_side=_col(r, "outcome_side", "YES"),
            shares=r["shares"],
            avg_entry_price=r["avg_entry_price"],
            cost_basis_usd=r["cost_basis_usd"],
            mark_price=r["mark_price"],
            unrealized_pnl_usd=r["unrealized_pnl_usd"],
            realized_pnl_usd=r["realized_pnl_usd"],
            expected_edge=_col(r, "expected_edge", None),
            realized_edge=_col(r, "realized_edge", None),
            status=r["status"],
            model_version=r["model_version"],
            strategy_version=r["strategy_version"],
            updated_at_utc=_dt(r["updated_at_utc"]),
        )

    async def get_open_position(
        self,
        event_id: str,
        bucket_id: str,
        outcome_side: Literal["YES", "NO"] = "YES",
    ) -> PositionRecord | None:
        async with self.db.conn.execute(
            """
            SELECT * FROM positions
            WHERE event_id = ? AND bucket_id = ? AND outcome_side = ? AND status = 'OPEN'
            LIMIT 1
            """,
            (event_id, bucket_id, outcome_side),
        ) as cur:
            row = await cur.fetchone()
        return None if row is None else self._row_to_position(row)

    async def list_positions(
        self, *, status: str | None = None, event_id: str | None = None
    ) -> list[PositionRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if event_id is not None:
            clauses.append("event_id = ?")
            params.append(event_id)
        sql = "SELECT * FROM positions"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY updated_at_utc DESC, rowid DESC"
        async with self.db.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_position(r) for r in rows]

    async def mark_position(self, pos: PositionRecord, mark_price: float, now: datetime) -> None:
        pos.mark_price = mark_price
        upnl = round(pos.shares * mark_price - pos.cost_basis_usd, 6)
        pos.unrealized_pnl_usd = 0.0 if abs(upnl) <= _EPS else upnl
        pos.updated_at_utc = now
        await self._upsert_position(pos)
        await self.db.conn.commit()

    async def list_fills(
        self,
        *,
        limit: int = 500,
        order_id: str | None = None,
        event_id: str | None = None,
        bucket_id: str | None = None,
        side: str | None = None,
    ) -> list[FillRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if order_id is not None:
            clauses.append("order_id = ?")
            params.append(order_id)
        if event_id is not None:
            clauses.append("event_id = ?")
            params.append(event_id)
        if bucket_id is not None:
            clauses.append("bucket_id = ?")
            params.append(bucket_id)
        if side is not None:
            clauses.append("side = ?")
            params.append(side)
        sql = "SELECT * FROM fills"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY filled_at_utc DESC, rowid DESC LIMIT ?"
        params.append(limit)
        async with self.db.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [
            FillRecord(
                fill_id=r["fill_id"],
                order_id=r["order_id"],
                event_id=r["event_id"],
                station_icao=r["station_icao"],
                bucket_id=r["bucket_id"],
                side=r["side"],
                outcome_side=_col(r, "outcome_side", "YES"),
                fill_price=r["fill_price"],
                fill_shares=r["fill_shares"],
                fill_usd=r["fill_usd"],
                fee_usd=r["fee_usd"],
                is_maker=bool(r["is_maker"]),
                entry_midpoint=_col(r, "entry_midpoint", None),
                expected_edge=_col(r, "expected_edge", None),
                realized_edge=_col(r, "realized_edge", None),
                model_version=r["model_version"],
                strategy_version=r["strategy_version"],
                filled_at_utc=_dt(r["filled_at_utc"]),
            )
            for r in rows
        ]

    async def last_buy_fill_time(
        self,
        event_id: str,
        bucket_id: str,
        outcome_side: Literal["YES", "NO"] = "YES",
    ) -> datetime | None:
        async with self.db.conn.execute(
            """
            SELECT MAX(filled_at_utc) AS ts FROM fills
            WHERE event_id = ? AND bucket_id = ? AND side = 'BUY' AND outcome_side = ?
            """,
            (event_id, bucket_id, outcome_side),
        ) as cur:
            row = await cur.fetchone()
        return None if row is None or row["ts"] is None else _dt(row["ts"])

    async def entry_fee_per_share(
        self,
        event_id: str,
        bucket_id: str,
        outcome_side: Literal["YES", "NO"] = "YES",
    ) -> float:
        """Compute average entry fee per share across BUY fills in the active position cycle."""
        async with self.db.conn.execute(
            """
            SELECT side, fill_shares, fee_usd FROM fills
            WHERE event_id = ? AND bucket_id = ? AND outcome_side = ?
            ORDER BY filled_at_utc, rowid
            """,
            (event_id, bucket_id, outcome_side),
        ) as cur:
            rows = await cur.fetchall()
        open_shares = 0.0
        buy_shares = 0.0
        buy_fees = 0.0
        for r in rows:
            sh = float(r["fill_shares"])
            if str(r["side"]) == "BUY":
                open_shares += sh
                buy_shares += sh
                buy_fees += float(r["fee_usd"])
            else:
                open_shares = max(0.0, open_shares - sh)
                if open_shares <= _EPS:
                    open_shares = 0.0
                    buy_shares = 0.0
                    buy_fees = 0.0
        return buy_fees / buy_shares if buy_shares > _EPS else 0.0

    # ---- CLV ------------------------------------------------------------------------------
    async def insert_clv(self, c: ClvSnapshot) -> bool:
        cur = await self.db.conn.execute(
            """
            INSERT OR IGNORE INTO clv_snapshots (
                clv_id, fill_id, event_id, bucket_id, outcome_side, entry_price,
                benchmark_midpoint, clv, horizon_minutes, model_version, strategy_version,
                captured_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                c.clv_id,
                c.fill_id,
                c.event_id,
                c.bucket_id,
                c.outcome_side,
                c.entry_price,
                c.benchmark_midpoint,
                c.clv,
                c.horizon_minutes,
                c.model_version,
                c.strategy_version,
                _iso(c.captured_at_utc),
            ),
        )
        await self.db.conn.commit()
        return (cur.rowcount or 0) > 0

    async def list_clv(self, *, limit: int = 500, fill_id: str | None = None) -> list[ClvSnapshot]:
        sql = "SELECT * FROM clv_snapshots"
        params: list[Any] = []
        if fill_id is not None:
            sql += " WHERE fill_id = ?"
            params.append(fill_id)
        sql += " ORDER BY captured_at_utc DESC, rowid DESC LIMIT ?"
        params.append(limit)
        async with self.db.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [
            ClvSnapshot(
                clv_id=r["clv_id"],
                fill_id=r["fill_id"],
                event_id=r["event_id"],
                bucket_id=r["bucket_id"],
                outcome_side=_col(r, "outcome_side", "YES"),
                entry_price=r["entry_price"],
                benchmark_midpoint=r["benchmark_midpoint"],
                clv=r["clv"],
                horizon_minutes=r["horizon_minutes"],
                model_version=r["model_version"],
                strategy_version=r["strategy_version"],
                captured_at_utc=_dt(r["captured_at_utc"]),
            )
            for r in rows
        ]

    # ---- exposure / cash ------------------------------------------------------------------
    async def resting_buy_usd_by_bucket(
        self,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> dict[tuple[str, str], float]:
        """Unfilled USD still committed by resting BUY Maker Orders, keyed by (event, bucket)."""
        filled = await self.filled_shares_by_order()
        out: dict[tuple[str, str], float] = {}
        for o in await self.list_resting_orders():
            if o.side != "BUY":
                continue
            if model_version is not None and o.model_version != model_version:
                continue
            if strategy_version is not None and o.strategy_version != strategy_version:
                continue
            remaining = max(0.0, o.size_shares - filled.get(o.order_id, 0.0))
            key = (o.event_id, o.bucket_id)
            out[key] = out.get(key, 0.0) + remaining * o.limit_price
        return out

    async def commitments(
        self,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> tuple[dict[tuple[str, str], float], float]:
        """Return (USD at risk per (event, bucket), total USD at risk) across positions + resting BUYs."""
        per_bucket = await self.resting_buy_usd_by_bucket(
            model_version=model_version,
            strategy_version=strategy_version,
        )
        for pos in await self.list_positions(status="OPEN"):
            if model_version is not None and pos.model_version != model_version:
                continue
            if strategy_version is not None and pos.strategy_version != strategy_version:
                continue
            key = (pos.event_id, pos.bucket_id)
            per_bucket[key] = per_bucket.get(key, 0.0) + pos.cost_basis_usd
        return per_bucket, sum(per_bucket.values())

    async def commitments_by_station(
        self,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> dict[str, float]:
        """Return USD committed across open/partial resting BUY orders + OPEN positions, grouped by station ICAO."""
        filled = await self.filled_shares_by_order()
        by_station: dict[str, float] = {}
        for o in await self.list_resting_orders():
            if o.side != "BUY":
                continue
            if model_version is not None and o.model_version != model_version:
                continue
            if strategy_version is not None and o.strategy_version != strategy_version:
                continue
            remaining = max(0.0, o.size_shares - filled.get(o.order_id, 0.0))
            if remaining <= _EPS:
                continue
            st_key = o.station_icao.strip().upper()
            by_station[st_key] = by_station.get(st_key, 0.0) + remaining * o.limit_price
        for pos in await self.list_positions(status="OPEN"):
            if model_version is not None and pos.model_version != model_version:
                continue
            if strategy_version is not None and pos.strategy_version != strategy_version:
                continue
            st_key = pos.station_icao.strip().upper()
            by_station[st_key] = by_station.get(st_key, 0.0) + pos.cost_basis_usd
        return by_station

    async def realized_pnl(
        self,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> float:
        clauses: list[str] = []
        params: list[Any] = []
        if model_version is not None:
            clauses.append("model_version = ?")
            params.append(model_version)
        if strategy_version is not None:
            clauses.append("strategy_version = ?")
            params.append(strategy_version)
        sql = "SELECT COALESCE(SUM(realized_pnl_usd), 0) AS v FROM positions"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        async with self.db.conn.execute(sql, params) as cur:
            row = await cur.fetchone()
        return float(row["v"])

    async def cash_balance(
        self,
        reference_bankroll: float,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> float:
        _, total = await self.commitments(
            model_version=model_version,
            strategy_version=strategy_version,
        )
        return reference_bankroll + await self.realized_pnl(
            model_version=model_version,
            strategy_version=strategy_version,
        ) - total

    async def portfolio_summary(
        self,
        manifest: StrategyVersionRecord,
        model_version: str,
        now: datetime,
        *,
        positions_override: Sequence[PositionRecord] | None = None,
    ) -> PortfolioSummary:
        sv = manifest.strategy_version
        per_bucket, total_committed = await self.commitments(
            model_version=model_version,
            strategy_version=sv,
        )
        realized = await self.realized_pnl(model_version=model_version, strategy_version=sv)
        source_positions = (
            positions_override
            if positions_override is not None
            else await self.list_positions(status="OPEN")
        )
        open_positions = [
            p
            for p in source_positions
            if p.status == "OPEN" and p.model_version == model_version and p.strategy_version == sv
        ]
        unrealized = round(sum(p.unrealized_pnl_usd for p in open_positions), 6)
        if abs(unrealized) <= _EPS:
            unrealized = 0.0
        cash = manifest.reference_bankroll + realized - total_committed
        reserve = manifest.intraday_cash_reserve_ratio * manifest.reference_bankroll
        async with self.db.conn.execute(
            "SELECT AVG(clv) AS v FROM clv_snapshots WHERE model_version = ? AND strategy_version = ?",
            (model_version, sv),
        ) as cur:
            row = await cur.fetchone()
        avg_clv = None if row is None or row["v"] is None else float(row["v"])
        return PortfolioSummary(
            reference_bankroll_usd=manifest.reference_bankroll,
            cash_balance_usd=round(cash, 6),
            equity_usd=round(manifest.reference_bankroll + realized + unrealized, 6),
            realized_pnl_usd=round(realized, 6),
            unrealized_pnl_usd=unrealized,
            total_city_exposure_usd=round(total_committed, 6),
            intraday_cash_reserve_usd=reserve,
            available_premarket_usd=round(max(0.0, cash - reserve), 6),
            avg_clv=avg_clv,
            active_model_version=model_version,
            active_strategy_version=sv,
            is_paused=await self.is_paused(),
            as_of_utc=now,
        )

    async def count_event_buy_entries(
        self,
        event_id: str,
        *,
        model_version: str | None = None,
        strategy_version: str | None = None,
    ) -> int:
        """Count distinct BUY entry order IDs (filled + currently resting) on *event_id*."""
        clauses_f = ["event_id = ?", "side = 'BUY'"]
        params_f: list[Any] = [event_id]
        clauses_o = ["event_id = ?", "side = 'BUY'", "status IN ('OPEN', 'PARTIALLY_FILLED', 'PARTIAL')"]
        params_o: list[Any] = [event_id]
        if model_version is not None:
            clauses_f.append("model_version = ?")
            params_f.append(model_version)
            clauses_o.append("model_version = ?")
            params_o.append(model_version)
        if strategy_version is not None:
            clauses_f.append("strategy_version = ?")
            params_f.append(strategy_version)
            clauses_o.append("strategy_version = ?")
            params_o.append(strategy_version)
        sql = (
            "SELECT COUNT(DISTINCT oid) AS c FROM ("
            f"SELECT order_id AS oid FROM fills WHERE {' AND '.join(clauses_f)} "
            "UNION "
            f"SELECT order_id AS oid FROM orders WHERE {' AND '.join(clauses_o)}"
            ")"
        )
        async with self.db.conn.execute(sql, (*params_f, *params_o)) as cur:
            row = await cur.fetchone()
        return int(row["c"]) if row is not None and row["c"] is not None else 0


# --------------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------------
@runtime_checkable
class SimulatedExecutor(OrderExecutorPort, Protocol):
    """Executor extension hooks used when fills are simulated against live books."""

    def register_event(self, event: WeatherEvent) -> None: ...

    async def on_book(self, book: OrderBookSnapshot) -> list[FillRecord]: ...

    async def capture_pre_settlement_clv(
        self, event_id: str, books: Mapping[str, OrderBookSnapshot]
    ) -> list[ClvSnapshot]: ...


@dataclass
class TickResult:
    """Outcome of one engine evaluation of a Weather Event."""

    signals: list[SignalCard] = field(default_factory=list)
    placed: list[MakerOrder] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    fills: list[FillRecord] = field(default_factory=list)
    skipped: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class _Candidate:
    bucket_id: str
    label: str
    token_id: str
    outcome_side: Literal["YES", "NO"]
    fair: float
    limit: float
    edge: float
    model_version: str
    post_only: bool = True


def _round_price(price: float) -> float:
    return round(price, 4)


def settlement_close_utc(event: WeatherEvent) -> datetime:
    """End of the Weather Event's local day at the Station (when the daily extreme is final)."""
    try:
        tz: Any = ZoneInfo(event.station.timezone)
    except ZoneInfoNotFoundError:
        tz = timezone.utc
    next_midnight = datetime(
        event.local_date.year, event.local_date.month, event.local_date.day, tzinfo=tz
    ) + timedelta(days=1)
    return next_midnight.astimezone(timezone.utc)


def _local_date(event: WeatherEvent, ts: datetime):
    try:
        tz: Any = ZoneInfo(event.station.timezone)
    except ZoneInfoNotFoundError:
        tz = timezone.utc
    return ts.astimezone(tz).date()


class StrategyEngine:
    """Autonomous two-phase maker decision engine behind the ``OrderExecutorPort`` seam."""

    def __init__(
        self,
        *,
        db: Database,
        executor: OrderExecutorPort,
        clock: Clock,
        manifest: StrategyVersionRecord | None = None,
        store: StrategyStore | None = None,
    ) -> None:
        self.db = db
        self.executor = executor
        self.clock = clock
        self._explicit_manifest = manifest is not None
        self.manifest = manifest or default_strategy_manifest(clock.now())
        self.params = StrategyParams.from_manifest(self.manifest)
        self.store = store or StrategyStore(db)
        self._last_skip: dict[tuple[str, str], tuple[str, ...]] = {}

    async def initialize(self) -> None:
        await self.store.ensure_schema()
        if not self._explicit_manifest:
            try:
                self.manifest = await self.db.get_active_strategy_version()
                self.params = StrategyParams.from_manifest(self.manifest)
                self._sync_executor_flags()
                return
            except RuntimeError:
                pass
        await self.store.register_strategy_version(self.manifest)
        self._sync_executor_flags()

    def _sync_executor_flags(self) -> None:
        if hasattr(self.executor, "strict_maker_fills"):
            self.executor.strict_maker_fills = self.params.strict_maker_fills
        if hasattr(self.executor, "stale_feed_seconds"):
            self.executor.stale_feed_seconds = (
                float(self.manifest.stale_feed_seconds)
                if self.params.enforce_fresh_executor_books
                else None
            )

    # ---- operator controls ----------------------------------------------------------------
    async def pause(self, model_version: str | None = None) -> None:
        await self.store.set_paused(True, self.clock.now())
        await self._audit("PAUSE", [R_PAUSED], model_version)

    async def resume(self, model_version: str | None = None) -> None:
        await self.store.set_paused(False, self.clock.now())
        await self._audit("RESUME", [], model_version)

    async def portfolio(self, model_version: str | None = None) -> PortfolioSummary:
        mv = model_version or (await self.db.get_active_model_version()).model_version
        return await self.store.portfolio_summary(self.manifest, mv, self.clock.now())

    async def _audit(
        self,
        decision: str,
        reasons: list[str],
        model_version: str | None,
        *,
        event_id: str | None = None,
        bucket_id: str | None = None,
        detail: dict[str, Any] | None = None,
        strategy_version: str | None = None,
    ) -> None:
        mv = model_version or (await self.db.get_active_model_version()).model_version
        await self.store.ensure_model_version(mv, self.clock.now())
        await self.store.add_audit(
            decision=decision,
            reason_codes=reasons,
            model_version=mv,
            strategy_version=strategy_version or self.manifest.strategy_version,
            now=self.clock.now(),
            event_id=event_id,
            bucket_id=bucket_id,
            detail=detail,
        )

    async def _skip(
        self,
        result: TickResult,
        event: WeatherEvent,
        bucket_id: str,
        reasons: list[str],
        model_version: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Record a skip decision once per distinct reason set (avoids audit spam each tick)."""
        result.skipped[bucket_id] = reasons
        key = (event.event_id, bucket_id)
        sig = tuple(reasons)
        if self._last_skip.get(key) == sig:
            return
        self._last_skip[key] = sig
        await self._audit(
            "SKIP",
            reasons,
            model_version,
            event_id=event.event_id,
            bucket_id=bucket_id,
            detail=detail,
        )

    def prune_stale_skips(self, active_event_ids: set[str] | frozenset[str]) -> int:
        """Evict cached skip signatures for settled/inactive events."""
        stale_keys = [k for k in self._last_skip if k[0] not in active_event_ids]
        for k in stale_keys:
            self._last_skip.pop(k, None)
        return len(stale_keys)

    # ---- helpers --------------------------------------------------------------------------
    def _is_stale(self, book: OrderBookSnapshot | None, now: datetime) -> bool:
        if book is None:
            return True
        if book.is_stale:
            return True
        age = (now - book.ingested_at_utc).total_seconds()
        return age > self.manifest.stale_feed_seconds

    def _candidate_score(self, cand: _Candidate) -> float:
        if self.params.rank_candidates_by_roi:
            return cand.edge / max(cand.limit, _EPS)
        return cand.edge

    def _resolve_modal_bucket_ids(
        self,
        event: WeatherEvent,
        raw_fair_by_bucket: Mapping[str, float],
        prob_by_bucket: Mapping[str, BucketFairProbability],
        books: Mapping[str, OrderBookSnapshot],
        now: datetime,
    ) -> set[str]:
        """Identify modal bucket IDs (model argmax & market midpoint argmax) for BUY NO guards."""
        if (
            self.params.modal_no_min_edge is None
            and self.params.modal_no_kelly_multiplier >= 1.0 - _EPS
        ) or not event.buckets:
            return set()

        ordered = sorted(event.buckets, key=lambda b: b.outcome_index)
        modal_indices: set[int] = set()

        best_model_idx = -1
        best_model_prob = 0.0
        best_mkt_idx = -1
        best_mkt_prob = 0.0
        for idx, b in enumerate(ordered):
            prob = prob_by_bucket.get(b.bucket_id)
            if prob is not None and prob.is_impossible:
                continue
            mf = raw_fair_by_bucket.get(b.bucket_id, 0.0)
            if mf > best_model_prob + _EPS:
                best_model_prob = mf
                best_model_idx = idx
            book = books.get(b.bucket_id)
            if book is not None and not self._is_stale(book, now) and book.midpoint is not None:
                if book.midpoint > best_mkt_prob + _EPS:
                    best_mkt_prob = book.midpoint
                    best_mkt_idx = idx

        for anchor_idx in (best_model_idx, best_mkt_idx):
            if anchor_idx < 0:
                continue
            modal_indices.add(anchor_idx)
            if self.params.modal_no_include_neighbors:
                for off in (-1, 1):
                    nb = anchor_idx + off
                    if 0 <= nb < len(ordered):
                        modal_indices.add(nb)

        out: set[str] = set()
        for idx in modal_indices:
            bid = ordered[idx].bucket_id
            prob = prob_by_bucket.get(bid)
            if prob is None or not prob.is_impossible:
                out.add(bid)
        return out

    def _required_no_edge(self, bucket_id: str, modal_bucket_ids: set[str], *, is_taker: bool) -> float:
        base = self.params.taker_min_net_edge if is_taker else self.manifest.min_edge
        if bucket_id in modal_bucket_ids and self.params.modal_no_min_edge is not None:
            return max(base, self.params.modal_no_min_edge)
        return base

    def _is_high_mae_highest_station(self, event: WeatherEvent) -> bool:
        return (
            event.polarity == Polarity.HIGHEST
            and bool(self.params.high_mae_highest_stations)
            and event.station.icao.strip().upper() in self.params.high_mae_highest_stations
        )

    def _effective_logit_edge(self, req_edge: float, limit_price: float) -> float:
        if not self.params.use_logit_as_edge:
            return req_edge
        mult = max(0.65, min(1.15, 4.0 * limit_price * (1.0 - limit_price)))
        return req_edge * mult

    def _resolve_selective_yes_policy(
        self,
        event: WeatherEvent,
        bucket_id: str,
        ordered_buckets: Sequence[Any],
        prob_by_bucket: Mapping[str, BucketFairProbability],
        raw_fair_yes: float,
        *,
        intraday: bool,
        now: datetime,
        books: Mapping[str, OrderBookSnapshot] | None = None,
    ) -> tuple[float, float, str] | None:
        """Return ``(min_price, max_price, mode)`` if BUY YES is enabled for this bucket, else ``None``."""
        if self.params.enable_buy_yes:
            return (self.params.min_buy_price, 1.0 - self.params.tick_size, "GLOBAL")

        try:
            tz = ZoneInfo(event.station.timezone)
        except (ZoneInfoNotFoundError, Exception):
            tz = timezone.utc
        local_dt = ensure_utc(now).astimezone(tz)
        b_idx = next(
            (i for i, bk in enumerate(ordered_buckets) if bk.bucket_id == bucket_id),
            -1,
        )

        if (
            self.params.enable_buy_yes_post_peak_lock
            and intraday
            and raw_fair_yes >= self.params.post_peak_min_raw_prob - _EPS
            and local_dt.date() == event.local_date
            and b_idx >= 0
        ):
            local_hour = local_dt.hour + local_dt.minute / 60.0
            if event.polarity == Polarity.HIGHEST and local_hour >= self.params.post_peak_highest_local_hour - _EPS:
                lower_ruled_out = all(
                    bool(prob_by_bucket.get(bk.bucket_id) and prob_by_bucket[bk.bucket_id].is_impossible)
                    for bk in ordered_buckets[:b_idx]
                )
                if lower_ruled_out:
                    return (
                        self.params.post_peak_min_price,
                        self.params.post_peak_max_price,
                        "POST_PEAK_LOCK",
                    )
            elif event.polarity == Polarity.LOWEST and local_hour >= self.params.post_peak_lowest_local_hour - _EPS:
                upper_ruled_out = all(
                    bool(prob_by_bucket.get(bk.bucket_id) and prob_by_bucket[bk.bucket_id].is_impossible)
                    for bk in ordered_buckets[b_idx + 1 :]
                )
                if upper_ruled_out:
                    return (
                        self.params.post_peak_min_price,
                        self.params.post_peak_max_price,
                        "POST_PEAK_LOCK",
                    )

        if self.params.enable_shoulder_buy_yes and b_idx >= 0 and books is not None:
            peak_hour = 15 if event.polarity == Polarity.HIGHEST else 6
            peak_local = datetime(
                event.local_date.year,
                event.local_date.month,
                event.local_date.day,
                peak_hour,
                0,
                tzinfo=tz,
            )
            hours_to_peak = (peak_local.astimezone(timezone.utc) - ensure_utc(now)).total_seconds() / 3600.0
            if (
                self.params.shoulder_yes_min_hours_to_peak - _EPS
                <= hours_to_peak
                <= self.params.shoulder_yes_max_hours_to_peak + _EPS
            ):
                mode_idx = -1
                mode_mid = -1.0
                for idx_m, bk in enumerate(ordered_buckets):
                    bk_book = books.get(bk.bucket_id)
                    if bk_book is not None and not self._is_stale(bk_book, now) and bk_book.midpoint is not None:
                        if float(bk_book.midpoint) > mode_mid:
                            mode_mid = float(bk_book.midpoint)
                            mode_idx = idx_m
                if (
                    mode_idx >= 0
                    and mode_mid >= self.params.shoulder_yes_min_mode_mid - _EPS
                    and abs(b_idx - mode_idx) == 1
                ):
                    return (
                        self.params.shoulder_yes_min_price,
                        self.params.shoulder_yes_max_price,
                        "SHOULDER",
                    )

        if self.params.enable_buy_yes_lowest and event.polarity == Polarity.LOWEST:
            return (
                self.params.lowest_buy_yes_min_price,
                self.params.lowest_buy_yes_max_price,
                "LOWEST",
            )
        return None

    def _passive_buy_limit(
        self,
        book: OrderBookSnapshot,
        fair: float,
        *,
        allow_spread_inside: bool = True,
        min_edge: float | None = None,
        max_price: float | None = None,
    ) -> float | None:
        tick = resolve_tick_size(book, self.params.tick_size)
        eff_min_edge = self.manifest.min_edge if min_edge is None else min_edge
        ceiling = math.floor((fair - eff_min_edge) / tick + _EPS) * tick
        upper = ceiling
        if max_price is not None:
            max_tick = math.floor(max_price / tick + _EPS) * tick
            upper = min(upper, max_tick)
        if book.best_ask is not None:
            upper = min(upper, book.best_ask - tick)
        if book.best_bid is not None:
            base_target = book.best_bid + tick
            if max_price is not None:
                max_tick = math.floor(max_price / tick + _EPS) * tick
                if book.best_bid <= max_tick + _EPS:
                    base_target = min(base_target, max_tick)
            if (
                allow_spread_inside
                and self.params.spread_inside_edge_share > _EPS
                and book.best_ask is not None
                and (book.best_ask - book.best_bid) >= self.params.spread_inside_min_spread - _EPS
                and upper > base_target + _EPS
            ):
                raw_edge_at_base = max(0.0, fair - base_target)
                improve = min(
                    max(0.0, self.params.spread_inside_max_improve),
                    max(0.0, self.params.spread_inside_edge_share) * raw_edge_at_base,
                )
                stepped = math.floor((base_target + improve) / tick + _EPS) * tick
                target = min(upper, max(base_target, stepped))
            else:
                target = min(upper, base_target)
            if target < book.best_bid - _EPS:
                return None
        else:
            target = upper
        return clamp_order_price(target, tick)

    def _evaluate_taker_buy(
        self,
        book: OrderBookSnapshot,
        fair: float,
        event: WeatherEvent,
        *,
        min_price: float,
        max_price: float,
        min_net_edge: float | None = None,
    ) -> tuple[float, float] | None:
        """Return ``(limit_price, net_edge_taker)`` when ask liquidity clears ``taker_min_net_edge``."""
        req_taker_edge = self.params.taker_min_net_edge if min_net_edge is None else min_net_edge
        if (
            not self.params.enable_selective_taker
            or book.best_ask is None
            or book.best_bid is None
            or book.best_bid <= 0.0
        ):
            return None
        tick = resolve_tick_size(book, self.params.tick_size)
        if (book.best_ask - book.best_bid) > self.params.taker_max_spread + _EPS:
            return None
        asks = sorted(
            (lvl for lvl in book.asks if 0.0 < lvl.price < 1.0 and lvl.size > _EPS),
            key=lambda lvl: lvl.price,
        )
        if not asks:
            return None
        if asks[0].price < min_price - _EPS or asks[0].price > max_price + _EPS:
            return None

        # Only sweep ask levels whose worst-case share still clears taker_min_net_edge after weather_fees.
        min_req_shares = max(self.params.min_order_shares, self.params.min_entry_shares)
        acceptable: list[OrderLevel] = []
        for lvl in asks:
            if lvl.price > max_price + _EPS:
                break
            lvl_edge = calculate_net_edge(fair, lvl.price, side="BUY", is_maker=False, event=event)
            if lvl_edge < req_taker_edge - _EPS:
                break
            acceptable.append(lvl)
        if not acceptable:
            return None

        avail_shares = sum(lvl.size for lvl in acceptable)
        avail_usd = sum(lvl.price * lvl.size for lvl in acceptable)
        if avail_shares < min_req_shares - _EPS or avail_usd < self.manifest.min_top_liquidity_usd - _EPS:
            return None

        # Compute net edge at VWAP across a realistic entry chunk (up to max_bucket_usd).
        target_usd = min(self.manifest.max_bucket_usd, avail_usd)
        rem_usd = target_usd
        filled_s = 0.0
        spent_usd = 0.0
        for lvl in acceptable:
            take_s = min(lvl.size, rem_usd / max(lvl.price, tick))
            filled_s += take_s
            spent_usd += take_s * lvl.price
            rem_usd -= take_s * lvl.price
            if rem_usd <= 1e-6:
                break
        if filled_s <= _EPS:
            return None
        vwap_ask = spent_usd / filled_s
        net_edge = calculate_net_edge(fair, vwap_ask, side="BUY", is_maker=False, event=event)
        if net_edge < req_taker_edge - _EPS:
            return None
        limit_px = clamp_order_price(acceptable[-1].price, tick)
        if limit_px is None:
            return None
        return limit_px, net_edge

    def _passive_sell_limit(self, book: OrderBookSnapshot) -> float | None:
        tick = resolve_tick_size(book, self.params.tick_size)
        if book.best_bid is None or book.best_bid < tick - _EPS:
            return None
        if book.best_ask is None:
            return clamp_order_price(book.best_bid + tick, tick)
        if book.best_ask - tick > book.best_bid + _EPS:
            candidate = book.best_ask - tick
        else:
            candidate = book.best_ask
        return clamp_order_price(candidate, tick)

    def _dynamic_take_profit_limit(
        self,
        book: OrderBookSnapshot,
        avg_entry_price: float,
        current_fair: float,
    ) -> float | None:
        """Compute Pre-Resolution Take-Profit Post-Only SELL price.

        Formula: ``max(entry + min_profit, current_fair + premium)`` snapped upward to tick grid
        and guaranteed strictly passive (``>= best_bid + tick``) within ``[tick, 1 - tick]``.
        """
        tick = resolve_tick_size(book, self.params.tick_size)
        raw_target = max(
            avg_entry_price + self.params.take_profit_min_profit,
            current_fair + self.params.take_profit_premium,
        )
        snapped = math.ceil(raw_target / tick - _EPS) * tick
        if book.best_bid is not None:
            snapped = max(snapped, book.best_bid + tick)
        return clamp_order_price(snapped, tick)

    @staticmethod
    def _effective_book_for_side(
        yes_book: OrderBookSnapshot | None,
        outcome_side: Literal["YES", "NO"],
        no_token_id: str | None = None,
    ) -> OrderBookSnapshot | None:
        if yes_book is None:
            return None
        if outcome_side == "NO":
            return derive_no_book(yes_book, no_token_id=no_token_id)
        return yes_book

    @staticmethod
    def _depth_usd(book: OrderBookSnapshot) -> float:
        total = 0.0
        if book.bids:
            total += book.bids[0].price * book.bids[0].size
        if book.asks:
            total += book.asks[0].price * book.asks[0].size
        return total

    @staticmethod
    def _event_segment_key(event: WeatherEvent) -> str:
        if event.polarity == Polarity.LOWEST:
            return "LOWEST"
        reg = region_of_station(event.station)
        if reg == "US":
            return "US_HIGHEST"
        if reg == "EU":
            return "EU_HIGHEST"
        return "OTHER_INTL_HIGHEST"

    @staticmethod
    def _lookup_segment_value(
        mapping: Mapping[str, Any] | None,
        segment_key: str,
        *,
        region_segment_key: str | None = None,
    ) -> Any:
        if not mapping:
            return None
        if region_segment_key is not None and region_segment_key in mapping:
            return mapping[region_segment_key]
        if segment_key in mapping:
            return mapping[segment_key]
        return mapping.get("ALL")

    def _compute_buy_no_market_context(
        self,
        event: WeatherEvent,
        ordered_buckets: Sequence[Any],
        raw_fair_by_bucket: Mapping[str, float],
        prob_by_bucket: Mapping[str, BucketFairProbability],
        books: Mapping[str, OrderBookSnapshot],
        now: datetime,
        *,
        intraday: bool,
    ) -> dict[str, Any]:
        """Compute market modal bucket distance, center disagreement and optional μ-anchored BUY NO fairs.

        No-op (empty dict) unless at least one Patch-B BUY NO flag is enabled.
        """
        need_dist = bool(self.params.min_buy_no_dist_from_market_mode_by_segment)
        need_gap = bool(self.params.max_buy_no_center_disagreement_c_by_segment)
        need_anchor = bool(self.params.buy_no_market_center_anchor_by_segment) and not intraday
        need_fresh_gate = bool(self.params.enable_us_eu_fresh_cycle_gate)
        if not (need_dist or need_gap or need_anchor or need_fresh_gate) or not ordered_buckets:
            return {}

        seg_key = self._event_segment_key(event)
        reg_seg_key: str | None = None
        if event.polarity == Polarity.LOWEST:
            reg = region_of_station(event.station)
            if reg == "US":
                reg_seg_key = "US_LOWEST"
            elif reg == "EU":
                reg_seg_key = "EU_LOWEST"
            else:
                reg_seg_key = "OTHER_INTL_LOWEST"
        req_dist_raw = self._lookup_segment_value(
            self.params.min_buy_no_dist_from_market_mode_by_segment,
            seg_key,
            region_segment_key=reg_seg_key,
        )
        max_gap_raw = self._lookup_segment_value(
            self.params.max_buy_no_center_disagreement_c_by_segment,
            seg_key,
            region_segment_key=reg_seg_key,
        )
        anchor_alpha_raw = (
            self._lookup_segment_value(
                self.params.buy_no_market_center_anchor_by_segment,
                seg_key,
                region_segment_key=reg_seg_key,
            )
            if not intraday
            else None
        )
        req_dist = int(req_dist_raw) if req_dist_raw is not None and int(req_dist_raw) > 0 else None
        max_gap_c = float(max_gap_raw) if max_gap_raw is not None and float(max_gap_raw) > 0.0 else None
        anchor_alpha = (
            max(0.0, min(1.0, float(anchor_alpha_raw)))
            if anchor_alpha_raw is not None and float(anchor_alpha_raw) > 0.0
            else 0.0
        )
        fresh_gate_active = (
            need_fresh_gate and seg_key in {"US_HIGHEST", "EU_HIGHEST"}
        )
        if req_dist is None and max_gap_c is None and anchor_alpha <= _EPS and not fresh_gate_active:
            return {}

        n_b = len(ordered_buckets)
        pos_by_id = {b.bucket_id: idx for idx, b in enumerate(ordered_buckets)}
        mids: list[float | None] = []
        valid_count = 0
        mid_sum = 0.0
        for b in ordered_buckets:
            bk = books.get(b.bucket_id)
            if (
                bk is not None
                and not self._is_stale(bk, now)
                and bk.midpoint is not None
                and bk.best_bid is not None
                and bk.best_ask is not None
                and bk.spread is not None
                and float(bk.spread) <= 0.25 + _EPS
                and float(bk.midpoint) >= 0.0
            ):
                mv_f = float(bk.midpoint)
                mids.append(mv_f)
                valid_count += 1
                mid_sum += mv_f
            else:
                mids.append(None)

        min_req_covered = max(3, int(0.60 * n_b))
        covered_ok = valid_count >= min_req_covered or (
            self.params.use_mass_valid_book_dist
            and valid_count >= 3
            and mid_sum >= 0.80 - _EPS
        )
        valid_book_dist = covered_ok and (0.80 - _EPS <= mid_sum <= 1.35 + _EPS)

        mkt_mode_idx: int | None = None
        if valid_book_dist:
            mkt_mode_idx = max(
                (i for i, m in enumerate(mids) if m is not None),
                key=lambda i: float(mids[i]),  # type: ignore[arg-type]
            )
        elif valid_count >= 1:
            # Fallback mode index for pure mode-distance guard when at least one clear leader exists
            best_i = max(
                (i for i, m in enumerate(mids) if m is not None),
                key=lambda i: float(mids[i]),  # type: ignore[arg-type]
            )
            if float(mids[best_i]) >= 0.25 - _EPS:  # type: ignore[arg-type]
                mkt_mode_idx = best_i

        mu_mkt: float | None = None
        mu_mod: float | None = None
        sig_mod: float | None = None
        anchored_yes_by_bucket: dict[str, float] = {}

        if valid_book_dist and (max_gap_c is not None or anchor_alpha > _EPS or fresh_gate_active):
            bounds_c = [bucket_effective_bounds_c(b) for b in ordered_buckets]
            finite_widths = [
                hi - lo for lo, hi, _ in bounds_c if math.isfinite(lo) and math.isfinite(hi)
            ]
            if finite_widths:
                finite_widths.sort()
                step_c = finite_widths[len(finite_widths) // 2]
            else:
                step_c = 1.0
            centers_c: list[float] = []
            for lo, hi, _ in bounds_c:
                if math.isfinite(lo) and math.isfinite(hi):
                    centers_c.append(0.5 * (lo + hi))
                elif math.isfinite(hi):
                    centers_c.append(hi - 0.5 * step_c)
                elif math.isfinite(lo):
                    centers_c.append(lo + 0.5 * step_c)
                else:
                    centers_c.append(0.0)

            p_mkt_raw = [max(1e-4, float(m) / mid_sum) if m is not None else 1e-4 for m in mids]
            s_mkt = sum(p_mkt_raw)
            p_mkt = [x / s_mkt for x in p_mkt_raw]
            mu_mkt = sum(p * c for p, c in zip(p_mkt, centers_c))

            p_mod_raw = [
                max(0.0, float(raw_fair_by_bucket.get(b.bucket_id, 0.0))) for b in ordered_buckets
            ]
            s_mod = sum(p_mod_raw)
            if s_mod > _EPS:
                p_mod = [x / s_mod for x in p_mod_raw]
                mu_mod = sum(p * c for p, c in zip(p_mod, centers_c))
                var_mod = sum(p * ((c - mu_mod) ** 2) for p, c in zip(p_mod, centers_c))
                sig_mod = math.sqrt(max(0.0, var_mod))

            if anchor_alpha > _EPS and mu_mkt is not None and mu_mod is not None and sig_mod is not None:
                mu_eff = (1.0 - anchor_alpha) * mu_mod + anchor_alpha * mu_mkt
                impossible_mask = [
                    bool(prob_by_bucket.get(b.bucket_id) is not None and prob_by_bucket[b.bucket_id].is_impossible)
                    for b in ordered_buckets
                ]
                anchored_probs = map_student_t_cdf_to_probabilities(
                    mu_c=mu_eff,
                    sigma_c=max(0.35, sig_mod),
                    nu=max(2.5, float(self.params.buy_no_market_center_anchor_nu)),
                    bounds_c=bounds_c,
                    impossible_mask=impossible_mask,
                )
                for b, ap in zip(ordered_buckets, anchored_probs):
                    anchored_yes_by_bucket[b.bucket_id] = ap

        return {
            "segment": seg_key,
            "pos_by_id": pos_by_id,
            "mkt_mode_idx": mkt_mode_idx,
            "req_dist": req_dist,
            "max_gap_c": max_gap_c,
            "mu_mkt": mu_mkt,
            "mu_mod": mu_mod,
            "anchored_yes_by_bucket": anchored_yes_by_bucket,
        }

    def _is_intraday(self, event: WeatherEvent, metar: MetarObservation | None, now: datetime) -> bool:
        if metar is None or not metar.is_routine or metar.observed_at_utc > now:
            return False
        return _local_date(event, metar.observed_at_utc) == event.local_date

    # ---- main tick ------------------------------------------------------------------------
    async def tick_event(
        self,
        event: WeatherEvent,
        probabilities: EventProbabilitySnapshot,
        books: Mapping[str, OrderBookSnapshot],
        latest_metar: MetarObservation | None = None,
        speci_alert: SpeciCancelAlert | None = None,
        ensemble_ingested_at_utc: datetime | None = None,
        wn3_overlay_enabled: bool = False,
        wn3_coverage_ready: bool | None = None,
    ) -> TickResult:
        """Evaluate one Weather Event: advance fills, manage exits, then place new entries.

        ``books`` is keyed by ``bucket_id``.
        """
        now = self.clock.now()
        self._sync_executor_flags()
        mv = probabilities.model_version
        await self.store.ensure_model_version(mv, now)
        result = TickResult()

        if probabilities.computed_at_utc > now:
            await self._skip(result, event, "*", [R_FUTURE_PROB], mv)
            return result

        executor = self.executor
        sim = executor if isinstance(executor, SimulatedExecutor) else None
        prob_by_bucket: dict[str, BucketFairProbability] = {b.bucket_id: b for b in probabilities.buckets}
        raw_fair_by_bucket: dict[str, float] = {
            b.bucket_id: (0.0 if b.is_impossible else b.fair_probability)
            for b in probabilities.buckets
        }
        label_by_bucket = {b.bucket_id: b.label for b in event.buckets}
        bucket_by_id = {b.bucket_id: b for b in event.buckets}
        intraday = self._is_intraday(event, latest_metar, now)
        high_mae_guard = self._is_high_mae_highest_station(event)
        station_extra_edge = self.params.high_mae_highest_extra_edge if high_mae_guard else 0.0

        # Optional V2 Bayesian shrinkage toward de-vigged two-sided CLOB midpoints
        market_shrinkage_valid = True
        if self.params.enable_market_shrinkage and event.buckets:
            raw_probs = [
                0.0 if (prob_by_bucket.get(b.bucket_id) is None or prob_by_bucket[b.bucket_id].is_impossible)
                else prob_by_bucket[b.bucket_id].fair_probability
                for b in event.buckets
            ]
            mids = [books[b.bucket_id].midpoint if b.bucket_id in books and not self._is_stale(books[b.bucket_id], now) else None for b in event.buckets]
            spreads = [books[b.bucket_id].spread if b.bucket_id in books and not self._is_stale(books[b.bucket_id], now) else None for b in event.buckets]
            lam = (
                self.params.market_shrinkage_us
                if event.station.country.strip().upper() == "US"
                else self.params.market_shrinkage_intl
            )
            if (
                not intraday
                and event.polarity == Polarity.HIGHEST
                and self.params.market_shrinkage_premarket_highest is not None
            ):
                lam = max(lam, self.params.market_shrinkage_premarket_highest)
            if high_mae_guard and self.params.high_mae_highest_shrinkage is not None:
                lam = max(lam, self.params.high_mae_highest_shrinkage)
            valid_shrink_idx = [
                i
                for i in range(len(event.buckets))
                if mids[i] is not None
                and spreads[i] is not None
                and float(spreads[i]) <= 0.06 + _EPS  # type: ignore[arg-type]
                and float(mids[i]) >= 0.0  # type: ignore[arg-type]
            ]
            valid_mid_sum = sum(float(mids[i]) for i in valid_shrink_idx)  # type: ignore[arg-type]
            if len(valid_shrink_idx) < 2 or valid_mid_sum <= _EPS:
                market_shrinkage_valid = False
            elif len(valid_shrink_idx) == len(event.buckets) and (
                valid_mid_sum < 0.95 or valid_mid_sum > 1.08
            ):
                market_shrinkage_valid = False
            shrunk = shrink_probabilities_to_market(
                raw_probs,
                mids,
                spreads,
                lambda_mkt=lam,
                use_log_opinion_pool=self.params.use_log_opinion_market_shrinkage,
            )
            for idx, b in enumerate(event.buckets):
                if b.bucket_id in prob_by_bucket and not prob_by_bucket[b.bucket_id].is_impossible:
                    prob_by_bucket[b.bucket_id] = prob_by_bucket[b.bucket_id].model_copy(
                        update={"fair_probability": shrunk[idx]}
                    )

        modal_bucket_ids = self._resolve_modal_bucket_ids(
            event, raw_fair_by_bucket, prob_by_bucket, books, now
        )
        ordered_buckets_all = sorted(event.buckets, key=lambda b: b.outcome_index)
        buy_no_mkt_ctx = self._compute_buy_no_market_context(
            event,
            ordered_buckets_all,
            raw_fair_by_bucket,
            prob_by_bucket,
            books,
            now,
            intraday=intraday,
        )

        close_at = settlement_close_utc(event)
        in_cutoff = now >= close_at - timedelta(minutes=self.manifest.cutoff_minutes_before_settlement)
        paused = await self.store.is_paused()
        speci_triggered = (
            speci_alert is not None
            and speci_alert.station_icao.strip().upper() == event.station.icao.strip().upper()
            and (
                latest_metar is None
                or abs(speci_alert.temp_c - latest_metar.temp_c) >= 1.0 - _EPS
            )
        )
        in_blackout, blackout_reason = (
            is_metar_or_nwp_blackout(
                now,
                event.station.country,
                metar_blackout_enabled=intraday,
                nwp_blackout_enabled=True,
            )
            if self.params.enable_blackout_windows
            else (False, None)
        )

        # Cancel invalid, ZEROED, edge-lost, or crash-hit resting orders BEFORE simulating fills
        # so stale passive BUY orders never get adversely filled on a dead/ZEROED bucket crash.
        resting = await self.store.list_resting_orders(event.event_id)
        for order in resting:
            yes_book = books.get(order.bucket_id)
            b_meta = bucket_by_id.get(order.bucket_id)
            book = self._effective_book_for_side(
                yes_book, order.outcome_side, b_meta.no_token_id if b_meta else None
            )
            prob = prob_by_bucket.get(order.bucket_id)
            tick = resolve_tick_size(book, self.params.tick_size)
            is_zeroed = bool(prob is not None and prob.is_impossible)
            price_invalid = clamp_order_price(order.limit_price, tick) is None

            if order.side != "BUY":
                side_zeroed = is_zeroed and order.outcome_side == "YES"
                no_guaranteed_win = (
                    self.params.cancel_stale_exit_orders
                    and is_zeroed
                    and order.outcome_side == "NO"
                )
                exit_underpriced = False
                eff_fair_exit: float | None = None
                if self.params.cancel_stale_exit_orders and prob is not None:
                    eff_fair_exit = (
                        (1.0 if is_zeroed else (1.0 - prob.fair_probability))
                        if order.outcome_side == "NO"
                        else (0.0 if is_zeroed else prob.fair_probability)
                    )
                    exit_underpriced = (
                        eff_fair_exit > order.limit_price + self.params.convergence_edge + _EPS
                    )
                no_valid_bid = book is not None and (
                    book.best_bid is None or book.best_bid < tick - _EPS
                )
                if price_invalid or side_zeroed or no_valid_bid or no_guaranteed_win or exit_underpriced:
                    await executor.cancel_order(order.order_id)
                    result.cancelled.append(order.order_id)
                    cancel_reason = (
                        R_STALE_EXIT_CANCEL
                        if (no_guaranteed_win or exit_underpriced) and not (price_invalid or side_zeroed or no_valid_bid)
                        else R_SKIP_EXIT_NO_BID
                    )
                    await self._audit(
                        "CANCEL_EXIT",
                        [cancel_reason],
                        order.model_version,
                        event_id=event.event_id,
                        bucket_id=order.bucket_id,
                        strategy_version=order.strategy_version,
                        detail={
                            "order_id": order.order_id,
                            "outcome_side": order.outcome_side,
                            "limit_price": order.limit_price,
                            "is_impossible": side_zeroed,
                            "no_guaranteed_win": no_guaranteed_win,
                            "eff_fair": round(eff_fair_exit, 6) if eff_fair_exit is not None else None,
                            "best_bid": book.best_bid if book is not None else None,
                            "tick_size": tick,
                        },
                    )
                continue

            reasons: list[str] = []
            max_age_min = self.params.max_order_age_minutes
            order_age_exceeded = (
                max_age_min is not None
                and (ensure_utc(now) - ensure_utc(order.created_at_utc)).total_seconds()
                > max_age_min * 60.0 + _EPS
            )
            if price_invalid:
                reasons = [R_EDGE_LOST_CANCEL]
            elif speci_triggered:
                reasons = [R_SPECI_CANCEL]
            elif in_blackout and blackout_reason is not None and self.params.cancel_resting_on_blackout:
                reasons = [blackout_reason]
            elif in_cutoff:
                reasons = [R_CUTOFF]
            elif paused:
                reasons = [R_PAUSED]
            elif is_zeroed and order.outcome_side == "YES":
                reasons = [R_EDGE_LOST_CANCEL]
            elif intraday and self.params.forbid_intraday_buy_no and order.outcome_side == "NO":
                reasons = [R_INTRADAY_NO_GUARD]
            elif order_age_exceeded:
                reasons = [R_TTL_EXPIRED]
            elif book is not None and prob is not None and (
                not self._is_stale(book, now) or self.params.enforce_fresh_executor_books
            ):
                if order.outcome_side == "NO":
                    anchored_yes_rest = buy_no_mkt_ctx.get("anchored_yes_by_bucket", {}).get(order.bucket_id)
                    eff_yes_for_no = anchored_yes_rest if anchored_yes_rest is not None else prob.fair_probability
                    eff_fair = 1.0 if prob.is_impossible else (1.0 - eff_yes_for_no)
                    intraday_extra = self.params.intraday_buy_no_extra_edge if intraday else 0.0
                    req_buy_edge = (
                        self._required_no_edge(order.bucket_id, modal_bucket_ids, is_taker=False)
                        + station_extra_edge
                        + intraday_extra
                    )
                else:
                    eff_fair = 0.0 if prob.is_impossible else prob.fair_probability
                    req_buy_edge = self.manifest.min_edge + station_extra_edge
                req_buy_edge = self._effective_logit_edge(req_buy_edge, order.limit_price)
                edge = calculate_net_edge(eff_fair, order.limit_price, side="BUY", is_maker=True, event=event)
                # Patch B: check resting BUY NO against market-mode distance & center disagreement guards
                resting_no_mode_blocked = False
                resting_no_center_blocked = False
                if order.outcome_side == "NO" and buy_no_mkt_ctx:
                    req_dist_r = buy_no_mkt_ctx.get("req_dist")
                    mode_idx_r = buy_no_mkt_ctx.get("mkt_mode_idx")
                    b_pos_r = buy_no_mkt_ctx.get("pos_by_id", {}).get(order.bucket_id)
                    if req_dist_r is not None and mode_idx_r is not None and b_pos_r is not None:
                        if abs(b_pos_r - mode_idx_r) < req_dist_r:
                            resting_no_mode_blocked = True
                    max_gap_r = buy_no_mkt_ctx.get("max_gap_c")
                    mu_m_r = buy_no_mkt_ctx.get("mu_mod")
                    mu_k_r = buy_no_mkt_ctx.get("mu_mkt")
                    if max_gap_r is not None and mu_m_r is not None and mu_k_r is not None:
                        if abs(mu_m_r - mu_k_r) > max_gap_r + _EPS:
                            resting_no_center_blocked = True
                # Adverse-selection crash guard: cancel if ask collapsed to floor or dropped sharply vs limit.
                crash_thr = self.params.crash_cancel_ask_threshold
                drop_ratio = self.params.crash_cancel_drop_ratio
                is_crash_ask = book.best_ask is not None and (
                    (order.limit_price >= 0.06 - _EPS and book.best_ask <= crash_thr + _EPS)
                    or (drop_ratio is not None and book.best_ask <= order.limit_price * drop_ratio + _EPS)
                )
                no_book_wide_or_one_sided = (
                    order.outcome_side == "NO"
                    and order.post_only
                    and not self._is_stale(book, now)
                    and (
                        (
                            self.params.require_two_sided_buy_no
                            and (book.best_bid is None or book.best_ask is None)
                        )
                        or (
                            self.params.max_buy_no_spread is not None
                            and (
                                book.spread is None
                                or book.spread > self.params.max_buy_no_spread + _EPS
                            )
                        )
                    )
                )
                if is_crash_ask:
                    reasons = [R_CRASH_CANCEL]
                elif resting_no_mode_blocked:
                    reasons = [R_BUY_NO_TOO_CLOSE_TO_MODE]
                elif resting_no_center_blocked:
                    reasons = [R_BUY_NO_CENTER_DISAGREEMENT]
                elif edge < req_buy_edge - _EPS:
                    reasons = [R_EDGE_LOST_CANCEL]
                elif no_book_wide_or_one_sided:
                    reasons = [R_WIDE_SPREAD_NO]
                elif (
                    self.params.spread_inside_reprice_ticks > 0
                    and order.post_only
                    and order.status == "OPEN"
                    and not in_blackout
                    and not self._is_stale(book, now)
                ):
                    if self.params.fix_reprice_pass_params:
                        # Only reprice on liquid two-sided books with the exact placement params
                        if book.best_bid is not None and book.best_ask is not None:
                            eff_reprice_max: float | None = None
                            if order.outcome_side == "NO":
                                if (
                                    not intraday
                                    and event.polarity == Polarity.LOWEST
                                    and self.params.lowest_premarket_max_buy_no_price is not None
                                ):
                                    eff_reprice_max = self.params.lowest_premarket_max_buy_no_price
                                elif not intraday and self.params.premarket_flb_max_buy_no_price is not None:
                                    eff_reprice_max = self.params.premarket_flb_max_buy_no_price
                                else:
                                    eff_reprice_max = self.params.max_buy_no_price
                            new_limit = self._passive_buy_limit(
                                book,
                                eff_fair,
                                allow_spread_inside=(
                                    self.params.spread_inside_buy_no
                                    if order.outcome_side == "NO"
                                    else self.params.spread_inside_buy_yes
                                ),
                                min_edge=req_buy_edge,
                                max_price=eff_reprice_max,
                            )
                            if (
                                new_limit is not None
                                and abs(new_limit - order.limit_price)
                                >= self.params.spread_inside_reprice_ticks * tick - _EPS
                                and new_limit < book.best_ask - _EPS
                            ):
                                reasons = [R_REPRICE_SPREAD]
                    else:
                        new_limit = self._passive_buy_limit(book, eff_fair)
                        if (
                            new_limit is not None
                            and abs(new_limit - order.limit_price)
                            >= self.params.spread_inside_reprice_ticks * tick - _EPS
                            and (book.best_ask is None or new_limit < book.best_ask - _EPS)
                        ):
                            reasons = [R_REPRICE_SPREAD]
            if reasons:
                await executor.cancel_order(order.order_id)
                result.cancelled.append(order.order_id)
                await self._audit(
                    "CANCEL_ENTRY",
                    reasons,
                    order.model_version,
                    event_id=event.event_id,
                    bucket_id=order.bucket_id,
                    detail={
                        "order_id": order.order_id,
                        "outcome_side": order.outcome_side,
                        "limit_price": order.limit_price,
                        "best_ask": book.best_ask if book is not None else None,
                    },
                )

        if sim is not None:
            sim.register_event(event)
            on_books_fn = getattr(sim, "on_books", None)
            if callable(on_books_fn):
                result.fills.extend(await on_books_fn(event.event_id, books.values()))
            else:
                for book in books.values():
                    result.fills.extend(await sim.on_book(book))

        # mark open positions to liquidation value (YES ZEROED -> 0.0; NO on ZEROED -> guaranteed 1.0/best_bid)
        open_positions = await self.store.list_positions(status="OPEN", event_id=event.event_id)
        for pos in open_positions:
            prob = prob_by_bucket.get(pos.bucket_id)
            is_impossible = bool(prob is not None and prob.is_impossible)
            yes_book = books.get(pos.bucket_id)
            b_meta = bucket_by_id.get(pos.bucket_id)
            eff_book = self._effective_book_for_side(
                yes_book, pos.outcome_side, b_meta.no_token_id if b_meta else None
            )
            if pos.outcome_side == "YES" and is_impossible:
                mark, _ = calculate_liquidation_mark_and_upnl(
                    shares=pos.shares,
                    cost_basis_usd=pos.cost_basis_usd,
                    best_bid=None,
                    is_impossible=True,
                )
                await self.store.mark_position(pos, mark, now)
            elif pos.outcome_side == "NO" and is_impossible:
                no_bid = eff_book.best_bid if (eff_book is not None and eff_book.best_bid and eff_book.best_bid > 0) else 1.0
                mark, _ = calculate_liquidation_mark_and_upnl(
                    shares=pos.shares,
                    cost_basis_usd=pos.cost_basis_usd,
                    best_bid=no_bid,
                    is_impossible=False,
                )
                await self.store.mark_position(pos, mark, now)
            elif eff_book is not None and (now - eff_book.ingested_at_utc).total_seconds() >= -_EPS:
                mark, _ = calculate_liquidation_mark_and_upnl(
                    shares=pos.shares,
                    cost_basis_usd=pos.cost_basis_usd,
                    best_bid=eff_book.best_bid,
                    is_impossible=False,
                )
                await self.store.mark_position(pos, mark, now)

        if in_cutoff and sim is not None:
            await sim.capture_pre_settlement_clv(event.event_id, books)

        # Phase 2: exits (always permitted, including while paused or in cutoff: they cut risk)
        open_positions_after_fills = await self.store.list_positions(status="OPEN", event_id=event.event_id)
        open_sides_by_bucket: dict[str, set[str]] = {}
        for pos in open_positions_after_fills:
            open_sides_by_bucket.setdefault(pos.bucket_id, set()).add(pos.outcome_side)
            await self._manage_exit(
                event, pos, prob_by_bucket.get(pos.bucket_id), books.get(pos.bucket_id),
                latest_metar, now, result, mv,
            )

        # entries
        if paused:
            await self._skip(result, event, "*", [R_PAUSED], mv)
            return result
        if in_cutoff:
            await self._skip(result, event, "*", [R_CUTOFF], mv)
            return result
        if speci_triggered:
            await self._skip(result, event, "*", [R_SPECI_CANCEL], mv)
            return result
        if in_blackout and blackout_reason is not None:
            await self._skip(result, event, "*", [blackout_reason], mv)
            return result
        if (
            not intraday
            and self.params.require_wn3_ready_early_premarket_hours is not None
            and wn3_overlay_enabled
            and wn3_coverage_ready is False
        ):
            try:
                tz_wn3 = ZoneInfo(event.station.timezone)
            except (ZoneInfoNotFoundError, Exception):
                tz_wn3 = timezone.utc
            day_start_wn3 = datetime(
                event.local_date.year,
                event.local_date.month,
                event.local_date.day,
                0,
                0,
                tzinfo=tz_wn3,
            ).astimezone(timezone.utc)
            hrs_to_midnight = (day_start_wn3 - ensure_utc(now)).total_seconds() / 3600.0
            if hrs_to_midnight > self.params.require_wn3_ready_early_premarket_hours + _EPS:
                await self._skip(
                    result,
                    event,
                    "*",
                    [R_WAIT_WN3_COVERAGE],
                    mv,
                    {
                        "hours_to_local_midnight": round(hrs_to_midnight, 3),
                        "threshold_hours": self.params.require_wn3_ready_early_premarket_hours,
                    },
                )
                return result
        if (
            self.params.event_level_anomaly_kill_switch
            and self.params.max_anomaly_divergence is not None
            and (not intraday or self.params.anomaly_divergence_intraday)
        ):
            worst_anomaly: tuple[float, str, float, float, float, str] | None = None
            for ab in event.buckets:
                aprob = prob_by_bucket.get(ab.bucket_id)
                abook = books.get(ab.bucket_id)
                if (
                    aprob is None
                    or aprob.is_impossible
                    or abook is None
                    or self._is_stale(abook, now)
                    or (abook.best_bid is None and abook.best_ask is None)
                    or self._depth_usd(abook) < self.manifest.min_top_liquidity_usd - _EPS
                    or abook.midpoint is None
                ):
                    continue
                afair = aprob.fair_probability
                araw = raw_fair_by_bucket.get(ab.bucket_id, afair)
                adiff = abs(araw - abook.midpoint)
                if adiff > self.params.max_anomaly_divergence + _EPS:
                    if worst_anomaly is None or adiff > worst_anomaly[0]:
                        worst_anomaly = (
                            adiff,
                            ab.bucket_id,
                            araw,
                            afair,
                            float(abook.midpoint),
                            aprob.model_version,
                        )
            if worst_anomaly is not None:
                adiff, abid, araw, afair, amid, amv = worst_anomaly
                await self._skip(
                    result,
                    event,
                    "*",
                    [R_ANOMALY_DIVERGENCE],
                    amv,
                    {
                        "trigger_bucket_id": abid,
                        "raw_fair": araw,
                        "shrunk_fair": afair,
                        "midpoint": amid,
                        "divergence": round(adiff, 6),
                        "scope": "event",
                    },
                )
                return result
        phase = PHASE_INTRADAY if intraday else PHASE_PREMARKET
        ordered_buckets = sorted(event.buckets, key=lambda b: b.outcome_index)
        candidates: list[_Candidate] = []
        for bucket in event.buckets:
            if R_SKIP_EXIT_NO_BID in result.skipped.get(bucket.bucket_id, ()):
                continue
            book = books.get(bucket.bucket_id)
            prob = prob_by_bucket.get(bucket.bucket_id)
            if prob is None:
                await self._skip(result, event, bucket.bucket_id, [R_NO_PROBABILITY], mv)
                continue
            if book is None:
                await self._skip(result, event, bucket.bucket_id, [R_NO_BOOK], prob.model_version)
                continue
            if self._is_stale(book, now):
                await self._skip(result, event, bucket.bucket_id, [R_STALE_FEED], prob.model_version)
                continue
            if book.best_bid is None and book.best_ask is None:
                await self._skip(result, event, bucket.bucket_id, [R_EMPTY_BOOK], prob.model_version)
                continue
            if self._depth_usd(book) < self.manifest.min_top_liquidity_usd - _EPS:
                await self._skip(
                    result, event, bucket.bucket_id, [R_DEPTH], prob.model_version,
                    {"depth_usd": self._depth_usd(book)},
                )
                continue

            held_sides = open_sides_by_bucket.get(bucket.bucket_id, set())
            bucket_cands: list[_Candidate] = []
            skip_reason: str | None = None
            skip_detail: dict[str, Any] = {}

            # 1) Evaluate BUY YES (feature flag: enable_buy_yes)
            fair_yes = 0.0 if prob.is_impossible else prob.fair_probability
            raw_fair_yes = raw_fair_by_bucket.get(bucket.bucket_id, fair_yes)
            if (
                self.params.max_anomaly_divergence is not None
                and not prob.is_impossible
                and book.midpoint is not None
                and abs(raw_fair_yes - book.midpoint) > self.params.max_anomaly_divergence + _EPS
                and (not intraday or self.params.anomaly_divergence_intraday)
            ):
                await self._skip(
                    result,
                    event,
                    bucket.bucket_id,
                    [R_ANOMALY_DIVERGENCE],
                    prob.model_version,
                    {"raw_fair": raw_fair_yes, "shrunk_fair": fair_yes, "midpoint": book.midpoint},
                )
                continue
            taker_shrinkage_ok = (
                market_shrinkage_valid
                or not self.params.require_valid_market_shrinkage_for_taker
                or not self.params.enable_market_shrinkage
            )
            taker_phase_ok = not (
                self.params.taker_forbid_premarket_highest
                and not intraday
                and event.polarity == Polarity.HIGHEST
            )
            yes_policy = (
                self._resolve_selective_yes_policy(
                    event,
                    bucket.bucket_id,
                    ordered_buckets,
                    prob_by_bucket,
                    raw_fair_yes,
                    intraday=intraday,
                    now=now,
                    books=books,
                )
                if not prob.is_impossible
                else None
            )
            if yes_policy is not None:
                yes_min_px, yes_max_px, yes_mode = yes_policy
                allow_taker_yes = (
                    yes_mode == "GLOBAL"
                    and "NO" not in held_sides
                    and not in_blackout
                    and not speci_triggered
                    and not self.params.taker_no_only
                    and taker_shrinkage_ok
                    and taker_phase_ok
                )
                yes_extra_edge = 0.0 if yes_mode == "POST_PEAK_LOCK" else station_extra_edge
                req_taker_yes_edge = self.params.taker_min_net_edge + yes_extra_edge
                req_maker_yes_edge = self.manifest.min_edge + yes_extra_edge
                if yes_mode == "SHOULDER":
                    req_maker_yes_edge = max(req_maker_yes_edge, self.params.shoulder_yes_min_edge)
                eff_yes_min_edge_for_quote = req_maker_yes_edge
                if self.params.use_logit_as_edge and book.best_bid is not None:
                    tick_y = resolve_tick_size(book, self.params.tick_size)
                    est_lim_y = min(yes_max_px, book.best_bid + tick_y)
                    eff_yes_min_edge_for_quote = self._effective_logit_edge(req_maker_yes_edge, est_lim_y)
                taker_yes = (
                    self._evaluate_taker_buy(
                        book,
                        fair_yes,
                        event,
                        min_price=yes_min_px,
                        max_price=min(yes_max_px, 1.0 - resolve_tick_size(book, self.params.tick_size)),
                        min_net_edge=req_taker_yes_edge,
                    )
                    if allow_taker_yes
                    else None
                )
                if taker_yes is not None:
                    t_lim, t_edge = taker_yes
                    bucket_cands.append(
                        _Candidate(
                            bucket_id=bucket.bucket_id,
                            label=label_by_bucket.get(bucket.bucket_id, bucket.bucket_id),
                            token_id=bucket.token_id,
                            outcome_side="YES",
                            fair=fair_yes,
                            limit=t_lim,
                            edge=t_edge,
                            model_version=prob.model_version,
                            post_only=False,
                        )
                    )
                else:
                    limit_yes = self._passive_buy_limit(
                        book,
                        fair_yes,
                        allow_spread_inside=self.params.spread_inside_buy_yes,
                        min_edge=eff_yes_min_edge_for_quote,
                        max_price=yes_max_px if self.params.fix_passive_limit_and_modal_quote else None,
                    )
                    if "NO" in held_sides:
                        limit_yes = None
                    if limit_yes is None:
                        base_limit_yes = (
                            self._passive_buy_limit(
                                book,
                                fair_yes,
                                allow_spread_inside=self.params.spread_inside_buy_yes,
                                min_edge=self.manifest.min_edge,
                            )
                            if (high_mae_guard and yes_extra_edge > _EPS and "NO" not in held_sides)
                            else None
                        )
                        skip_reason = (
                            R_HIGH_MAE_STATION_GUARD
                            if base_limit_yes is not None
                            else R_BELOW_EDGE
                        )
                        skip_detail = {
                            "fair": fair_yes,
                            "best_bid": book.best_bid,
                            "best_ask": book.best_ask,
                            "required_edge": eff_yes_min_edge_for_quote,
                        }
                    elif limit_yes < yes_min_px - _EPS or limit_yes > yes_max_px + _EPS:
                        skip_reason = R_CHEAP_TAIL
                        skip_detail = {
                            "limit_price": limit_yes,
                            "min_buy_price": yes_min_px,
                            "max_buy_price": yes_max_px,
                            "yes_mode": yes_mode,
                            "fair": fair_yes,
                        }
                    else:
                        edge_yes = calculate_net_edge(fair_yes, limit_yes, side="BUY", is_maker=True, event=event)
                        eff_req_yes = self._effective_logit_edge(req_maker_yes_edge, limit_yes)
                        if edge_yes >= eff_req_yes - _EPS:
                            bucket_cands.append(
                                _Candidate(
                                    bucket_id=bucket.bucket_id,
                                    label=label_by_bucket.get(bucket.bucket_id, bucket.bucket_id),
                                    token_id=bucket.token_id,
                                    outcome_side="YES",
                                    fair=fair_yes,
                                    limit=limit_yes,
                                    edge=edge_yes,
                                    model_version=prob.model_version,
                                )
                            )
                        else:
                            skip_reason = (
                                R_HIGH_MAE_STATION_GUARD
                                if (high_mae_guard and edge_yes >= self.manifest.min_edge - _EPS)
                                else R_BELOW_EDGE
                            )
                            skip_detail = {"edge": edge_yes, "required_edge": eff_req_yes}

            # 2) Symmetric BUY NO on overheated buckets (feature flag: enable_buy_no)
            if self.params.enable_buy_no and not prob.is_impossible and "YES" not in held_sides:
                premarket_too_far = False
                if not intraday and self.params.max_premarket_lead_hours is not None:
                    try:
                        tz_lead: Any = ZoneInfo(event.station.timezone)
                    except (ZoneInfoNotFoundError, Exception):
                        tz_lead = timezone.utc
                    day_start_lead = datetime(
                        event.local_date.year,
                        event.local_date.month,
                        event.local_date.day,
                        0,
                        0,
                        tzinfo=tz_lead,
                    ).astimezone(timezone.utc)
                    hrs_before_day = (day_start_lead - ensure_utc(now)).total_seconds() / 3600.0
                    if hrs_before_day > self.params.max_premarket_lead_hours + _EPS:
                        premarket_too_far = True

                no_book: OrderBookSnapshot | None = None
                mode_dist_blocked = False
                center_gap_blocked = False
                stale_cycle_center_blocked = False
                stale_cycle_age_h: float | None = None
                b_dist_from_mode: int | None = None
                if buy_no_mkt_ctx:
                    req_dist_e = buy_no_mkt_ctx.get("req_dist")
                    mode_idx_e = buy_no_mkt_ctx.get("mkt_mode_idx")
                    b_pos_e = buy_no_mkt_ctx.get("pos_by_id", {}).get(bucket.bucket_id)
                    if mode_idx_e is not None and b_pos_e is not None:
                        b_dist_from_mode = abs(b_pos_e - mode_idx_e)
                        if req_dist_e is not None and b_dist_from_mode < req_dist_e:
                            mode_dist_blocked = True
                    max_gap_e = buy_no_mkt_ctx.get("max_gap_c")
                    mu_m_e = buy_no_mkt_ctx.get("mu_mod")
                    mu_k_e = buy_no_mkt_ctx.get("mu_mkt")
                    if max_gap_e is not None and mu_m_e is not None and mu_k_e is not None:
                        if abs(mu_m_e - mu_k_e) > max_gap_e + _EPS:
                            center_gap_blocked = True
                    if (
                        self.params.enable_us_eu_fresh_cycle_gate
                        and buy_no_mkt_ctx.get("segment") in {"US_HIGHEST", "EU_HIGHEST"}
                        and ensemble_ingested_at_utc is not None
                        and mu_m_e is not None
                        and mu_k_e is not None
                    ):
                        stale_cycle_age_h = (
                            ensure_utc(now) - ensure_utc(ensemble_ingested_at_utc)
                        ).total_seconds() / 3600.0
                        if (
                            stale_cycle_age_h > float(self.params.us_eu_fresh_cycle_max_age_hours) + _EPS
                            and abs(mu_m_e - mu_k_e) > float(self.params.us_eu_fresh_cycle_max_gap_c) + _EPS
                        ):
                            stale_cycle_center_blocked = True

                if self.params.forbid_lowest_buy_no and event.polarity == Polarity.LOWEST:
                    if not bucket_cands and skip_reason is None:
                        skip_reason = "LOWEST_BUY_NO_DISABLED"
                        skip_detail = {"polarity": event.polarity.value}
                elif intraday and self.params.forbid_intraday_buy_no:
                    if not bucket_cands and skip_reason is None:
                        skip_reason = R_INTRADAY_NO_GUARD
                        skip_detail = {"phase": PHASE_INTRADAY}
                elif premarket_too_far:
                    if not bucket_cands and skip_reason is None:
                        skip_reason = R_PREMARKET_LEAD_TOO_FAR
                        skip_detail = {"max_premarket_lead_hours": self.params.max_premarket_lead_hours}
                elif mode_dist_blocked:
                    if not bucket_cands and skip_reason is None:
                        skip_reason = R_BUY_NO_TOO_CLOSE_TO_MODE
                        skip_detail = {
                            "dist_from_market_mode": b_dist_from_mode,
                            "min_dist": buy_no_mkt_ctx.get("req_dist"),
                            "segment": buy_no_mkt_ctx.get("segment"),
                        }
                elif center_gap_blocked:
                    if not bucket_cands and skip_reason is None:
                        skip_reason = R_BUY_NO_CENTER_DISAGREEMENT
                        skip_detail = {
                            "mu_model_c": round(float(buy_no_mkt_ctx["mu_mod"]), 3),
                            "mu_market_c": round(float(buy_no_mkt_ctx["mu_mkt"]), 3),
                            "max_gap_c": buy_no_mkt_ctx.get("max_gap_c"),
                            "segment": buy_no_mkt_ctx.get("segment"),
                        }
                elif stale_cycle_center_blocked:
                    if not bucket_cands and skip_reason is None:
                        skip_reason = R_STALE_CYCLE_CENTER_GAP
                        skip_detail = {
                            "ens_age_h": round(float(stale_cycle_age_h or 0.0), 3),
                            "max_age_h": float(self.params.us_eu_fresh_cycle_max_age_hours),
                            "mu_model_c": round(float(buy_no_mkt_ctx["mu_mod"]), 3),
                            "mu_market_c": round(float(buy_no_mkt_ctx["mu_mkt"]), 3),
                            "max_gap_c": float(self.params.us_eu_fresh_cycle_max_gap_c),
                            "segment": buy_no_mkt_ctx.get("segment"),
                        }
                else:
                    cand_no_book = derive_no_book(book, no_token_id=bucket.no_token_id)
                    no_book_blocked = (
                        self.params.require_two_sided_buy_no
                        and (cand_no_book.best_bid is None or cand_no_book.best_ask is None)
                    ) or (
                        self.params.max_buy_no_spread is not None
                        and (
                            cand_no_book.spread is None
                            or cand_no_book.spread > self.params.max_buy_no_spread + _EPS
                        )
                    )
                    if no_book_blocked:
                        if not bucket_cands and skip_reason is None:
                            skip_reason = R_WIDE_SPREAD_NO
                            skip_detail = {
                                "best_bid_no": cand_no_book.best_bid,
                                "best_ask_no": cand_no_book.best_ask,
                                "spread_no": cand_no_book.spread,
                                "max_buy_no_spread": self.params.max_buy_no_spread,
                            }
                    else:
                        no_book = cand_no_book
                if no_book is not None:
                    anchored_yes_entry = buy_no_mkt_ctx.get("anchored_yes_by_bucket", {}).get(bucket.bucket_id)
                    eff_yes_for_entry_no = (
                        anchored_yes_entry if anchored_yes_entry is not None else prob.fair_probability
                    )
                    fair_no = max(0.0, min(1.0, 1.0 - eff_yes_for_entry_no))
                    intraday_no_extra = self.params.intraday_buy_no_extra_edge if intraday else 0.0
                    effective_min_no_price = self.params.min_buy_no_price
                    cheap_flb_active = False
                    if (
                        self.params.enable_cheap_flb_buy_no
                        and no_book.best_bid is not None
                        and no_book.best_ask is not None
                    ):
                        try:
                            tz_flb: Any = ZoneInfo(event.station.timezone)
                        except (ZoneInfoNotFoundError, Exception):
                            tz_flb = timezone.utc
                        peak_hr_flb = 15 if event.polarity == Polarity.HIGHEST else 6
                        peak_utc_flb = datetime(
                            event.local_date.year,
                            event.local_date.month,
                            event.local_date.day,
                            peak_hr_flb,
                            0,
                            tzinfo=tz_flb,
                        ).astimezone(timezone.utc)
                        hrs_to_peak_flb = (peak_utc_flb - ensure_utc(now)).total_seconds() / 3600.0
                        if 1.0 - _EPS <= hrs_to_peak_flb <= self.params.cheap_flb_max_hours_to_peak + _EPS:
                            effective_min_no_price = min(
                                effective_min_no_price, self.params.cheap_flb_min_buy_no_price
                            )
                            cheap_flb_active = True
                    if (
                        not intraday
                        and event.polarity == Polarity.LOWEST
                        and self.params.lowest_premarket_max_buy_no_price is not None
                    ):
                        effective_max_no_price = (
                            max(
                                self.params.lowest_premarket_max_buy_no_price,
                                self.params.premarket_flb_max_buy_no_price,
                            )
                            if self.params.premarket_flb_max_buy_no_price is not None
                            else self.params.lowest_premarket_max_buy_no_price
                        )
                    elif not intraday and self.params.premarket_flb_max_buy_no_price is not None:
                        effective_max_no_price = self.params.premarket_flb_max_buy_no_price
                    else:
                        effective_max_no_price = self.params.max_buy_no_price
                    base_req_maker_no_edge = self._required_no_edge(
                        bucket.bucket_id, modal_bucket_ids, is_taker=False
                    )
                    req_taker_no_edge = (
                        self._required_no_edge(bucket.bucket_id, modal_bucket_ids, is_taker=True)
                        + station_extra_edge
                        + intraday_no_extra
                    )
                    req_maker_no_edge = base_req_maker_no_edge + station_extra_edge + intraday_no_extra
                    taker_no = (
                        self._evaluate_taker_buy(
                            no_book,
                            fair_no,
                            event,
                            min_price=self.params.min_buy_no_price,
                            max_price=effective_max_no_price,
                            min_net_edge=req_taker_no_edge,
                        )
                        if (not in_blackout and not speci_triggered and taker_shrinkage_ok and taker_phase_ok)
                        else None
                    )
                    if taker_no is not None:
                        t_lim_no, t_edge_no = taker_no
                        bucket_cands.append(
                            _Candidate(
                                bucket_id=bucket.bucket_id,
                                label=label_by_bucket.get(bucket.bucket_id, bucket.bucket_id),
                                token_id=no_book.token_id,
                                outcome_side="NO",
                                fair=fair_no,
                                limit=t_lim_no,
                                edge=t_edge_no,
                                model_version=prob.model_version,
                                post_only=False,
                            )
                        )
                    else:
                        quote_min_edge = (
                            req_maker_no_edge
                            if self.params.fix_passive_limit_and_modal_quote
                            else (self.manifest.min_edge + station_extra_edge + intraday_no_extra)
                        )
                        if self.params.use_logit_as_edge and no_book.best_bid is not None:
                            tick_no = resolve_tick_size(no_book, self.params.tick_size)
                            est_lim_no = min(effective_max_no_price, no_book.best_bid + tick_no)
                            quote_min_edge = self._effective_logit_edge(quote_min_edge, est_lim_no)
                        limit_no = self._passive_buy_limit(
                            no_book,
                            fair_no,
                            allow_spread_inside=self.params.spread_inside_buy_no,
                            min_edge=quote_min_edge,
                            max_price=effective_max_no_price if self.params.fix_passive_limit_and_modal_quote else None,
                        )
                        if limit_no is not None:
                            if (
                                limit_no < effective_min_no_price - _EPS
                                or limit_no > effective_max_no_price + _EPS
                            ):
                                if not bucket_cands and skip_reason is None:
                                    skip_reason = R_NO_PRICE_BOUNDS
                                    skip_detail = {
                                        "limit_no": limit_no,
                                        "min_buy_no_price": effective_min_no_price,
                                        "max_buy_no_price": effective_max_no_price,
                                        "fair_no": fair_no,
                                    }
                            else:
                                edge_no = calculate_net_edge(fair_no, limit_no, side="BUY", is_maker=True, event=event)
                                eff_req_no = self._effective_logit_edge(req_maker_no_edge, limit_no)
                                if cheap_flb_active and limit_no < self.params.min_buy_no_price - _EPS:
                                    eff_req_no = max(eff_req_no, self.params.cheap_flb_min_edge)
                                if edge_no >= eff_req_no - _EPS:
                                    bucket_cands.append(
                                        _Candidate(
                                            bucket_id=bucket.bucket_id,
                                            label=label_by_bucket.get(bucket.bucket_id, bucket.bucket_id),
                                            token_id=no_book.token_id,
                                            outcome_side="NO",
                                            fair=fair_no,
                                            limit=limit_no,
                                            edge=edge_no,
                                            model_version=prob.model_version,
                                        )
                                    )
                                elif (
                                    intraday_no_extra > _EPS
                                    and edge_no >= base_req_maker_no_edge + station_extra_edge - _EPS
                                    and not bucket_cands
                                    and skip_reason is None
                                ):
                                    skip_reason = R_INTRADAY_NO_GUARD
                                    skip_detail = {
                                        "edge_no": edge_no,
                                        "required_edge": req_maker_no_edge,
                                        "limit_no": limit_no,
                                        "fair_no": fair_no,
                                    }
                                elif (
                                    high_mae_guard
                                    and station_extra_edge > _EPS
                                    and edge_no >= base_req_maker_no_edge - _EPS
                                    and not bucket_cands
                                    and skip_reason is None
                                ):
                                    skip_reason = R_HIGH_MAE_STATION_GUARD
                                    skip_detail = {
                                        "edge_no": edge_no,
                                        "required_edge": req_maker_no_edge,
                                        "limit_no": limit_no,
                                        "fair_no": fair_no,
                                    }
                                elif (
                                    bucket.bucket_id in modal_bucket_ids
                                    and edge_no >= self.manifest.min_edge - _EPS
                                    and not bucket_cands
                                    and skip_reason is None
                                ):
                                    skip_reason = R_MODAL_NO_GUARD
                                    skip_detail = {
                                        "edge_no": edge_no,
                                        "required_modal_edge": req_maker_no_edge,
                                        "limit_no": limit_no,
                                        "fair_no": fair_no,
                                    }
                        elif (
                            intraday_no_extra > _EPS
                            and not bucket_cands
                            and skip_reason is None
                        ):
                            base_limit_no = self._passive_buy_limit(
                                no_book,
                                fair_no,
                                allow_spread_inside=self.params.spread_inside_buy_no,
                                min_edge=self.manifest.min_edge + station_extra_edge,
                            )
                            if base_limit_no is not None:
                                skip_reason = R_INTRADAY_NO_GUARD
                                skip_detail = {
                                    "fair_no": fair_no,
                                    "best_bid_no": no_book.best_bid,
                                    "best_ask_no": no_book.best_ask,
                                    "required_edge": req_maker_no_edge,
                                }
                        elif (
                            high_mae_guard
                            and station_extra_edge > _EPS
                            and not bucket_cands
                            and skip_reason is None
                        ):
                            base_limit_no = self._passive_buy_limit(
                                no_book,
                                fair_no,
                                allow_spread_inside=self.params.spread_inside_buy_no,
                                min_edge=self.manifest.min_edge,
                            )
                            if base_limit_no is not None:
                                skip_reason = R_HIGH_MAE_STATION_GUARD
                                skip_detail = {
                                    "fair_no": fair_no,
                                    "best_bid_no": no_book.best_bid,
                                    "best_ask_no": no_book.best_ask,
                                    "required_edge": req_maker_no_edge,
                                }

            if bucket_cands:
                best_cand = max(bucket_cands, key=self._candidate_score)
                candidates.append(best_cand)
            else:
                await self._skip(
                    result,
                    event,
                    bucket.bucket_id,
                    [skip_reason or R_BELOW_EDGE],
                    prob.model_version,
                    skip_detail,
                )

        if self.params.enable_bankroll_compounding:
            realized_total = await self.store.realized_pnl(
                model_version=mv,
                strategy_version=self.manifest.strategy_version,
            )
            eff_bankroll = max(
                _EPS,
                min(
                    self.params.compounding_cap_usd,
                    max(
                        self.params.compounding_floor_usd,
                        self.manifest.reference_bankroll + realized_total,
                    ),
                ),
            )
        else:
            eff_bankroll = max(self.manifest.reference_bankroll, _EPS)

        multi_kelly_usd: dict[tuple[str, str], float] = {}
        if self.params.enable_multi_kelly and candidates:
            b_idx_map = {b.bucket_id: i for i, b in enumerate(event.buckets)}
            post_probs = [
                0.0 if (prob_by_bucket.get(b.bucket_id) is None or prob_by_bucket[b.bucket_id].is_impossible)
                else prob_by_bucket[b.bucket_id].fair_probability
                for b in event.buckets
            ]
            yes_px: list[float | None] = [None] * len(event.buckets)
            no_px: list[float | None] = [None] * len(event.buckets)
            for c in candidates:
                pos_i = b_idx_map.get(c.bucket_id)
                if pos_i is not None:
                    eff_kelly_px = c.limit
                    if self.params.account_fees_in_kelly and not c.post_only:
                        fee_per_sh = calculate_order_fee_usd(
                            c.limit, 1.0, is_maker=False, event=event
                        )
                        eff_kelly_px = min(0.99, c.limit + fee_per_sh)
                    if c.outcome_side == "YES":
                        yes_px[pos_i] = eff_kelly_px
                    else:
                        no_px[pos_i] = eff_kelly_px
            bankroll = eff_bankroll
            kelly_cap_usd = (
                min(self.manifest.max_city_exposure_usd, self.params.max_event_exposure_usd)
                if (self.params.fix_multi_kelly_event_cap and self.params.max_event_exposure_usd is not None)
                else self.manifest.max_city_exposure_usd
            )
            open_yes_pay: list[float] | None = None
            open_no_pay: list[float] | None = None
            open_cost_frac = 0.0
            if self.params.fix_multi_kelly_event_cap and open_positions_after_fills:
                open_yes_pay = [0.0] * len(event.buckets)
                open_no_pay = [0.0] * len(event.buckets)
                for op in open_positions_after_fills:
                    pos_i = b_idx_map.get(op.bucket_id)
                    if pos_i is None or op.shares <= _EPS:
                        continue
                    open_cost_frac += max(0.0, op.cost_basis_usd) / bankroll
                    if op.outcome_side == "YES":
                        open_yes_pay[pos_i] += op.shares / bankroll
                    else:
                        open_no_pay[pos_i] += op.shares / bankroll
            yes_fracs, no_fracs = solve_multi_outcome_kelly(
                post_probs,
                yes_px,
                no_px if self.params.enable_buy_no else None,
                kelly_fraction=self.manifest.kelly_fraction,
                max_total_fraction=min(
                    0.25,
                    kelly_cap_usd / bankroll,
                ),
                model_prob_std=self.params.model_prob_std,
                open_yes_payouts=open_yes_pay,
                open_no_payouts=open_no_pay,
                open_total_cost=open_cost_frac,
            )
            for idx, b in enumerate(event.buckets):
                multi_kelly_usd[(b.bucket_id, "YES")] = yes_fracs[idx] * bankroll
                multi_kelly_usd[(b.bucket_id, "NO")] = no_fracs[idx] * bankroll

        candidates.sort(key=self._candidate_score, reverse=True)
        for cand in candidates:
            override_usd = (
                multi_kelly_usd.get((cand.bucket_id, cand.outcome_side))
                if self.params.enable_multi_kelly
                else None
            )
            size_mult = (
                max(0.0, min(1.0, self.params.modal_no_kelly_multiplier))
                if (cand.outcome_side == "NO" and cand.bucket_id in modal_bucket_ids)
                else 1.0
            )
            if override_usd is not None and size_mult < 1.0 - _EPS:
                override_usd *= size_mult
            await self._try_entry(
                event,
                cand,
                phase,
                now,
                result,
                kelly_usd_override=override_usd,
                kelly_multiplier=size_mult,
                effective_bankroll=eff_bankroll,
            )
        return result

    async def _try_entry(
        self,
        event: WeatherEvent,
        cand: _Candidate,
        phase: Literal["PREMARKET_ENTRY", "INTRADAY_REPRICING"],
        now: datetime,
        result: TickResult,
        *,
        kelly_usd_override: float | None = None,
        kelly_multiplier: float = 1.0,
        effective_bankroll: float | None = None,
    ) -> None:
        m = self.manifest
        resting = [
            o
            for o in await self.store.list_resting_orders(event.event_id)
            if o.bucket_id == cand.bucket_id
            and o.side == "BUY"
            and o.model_version == cand.model_version
            and o.strategy_version == m.strategy_version
        ]
        if resting:
            await self._skip(result, event, cand.bucket_id, [R_RESTING], cand.model_version)
            return

        if self.params.max_trades_per_event is not None:
            event_buy_count = await self.store.count_event_buy_entries(
                event.event_id,
                model_version=cand.model_version,
                strategy_version=m.strategy_version,
            )
            if event_buy_count >= self.params.max_trades_per_event:
                await self._skip(
                    result,
                    event,
                    cand.bucket_id,
                    [R_CITY_CAP],
                    cand.model_version,
                    {
                        "event_trades": event_buy_count,
                        "max_trades_per_event": self.params.max_trades_per_event,
                    },
                )
                return

        per_bucket, total = await self.store.commitments(
            model_version=cand.model_version,
            strategy_version=m.strategy_version,
        )
        bucket_committed = per_bucket.get((event.event_id, cand.bucket_id), 0.0)
        city_committed = sum(v for (eid, _), v in per_bucket.items() if eid == event.event_id)
        realized = await self.store.realized_pnl(
            model_version=cand.model_version,
            strategy_version=m.strategy_version,
        )
        eff_bankroll = (
            effective_bankroll
            if effective_bankroll is not None
            else (
                max(
                    _EPS,
                    min(
                        self.params.compounding_cap_usd,
                        max(
                            self.params.compounding_floor_usd,
                            m.reference_bankroll + realized,
                        ),
                    ),
                )
                if self.params.enable_bankroll_compounding
                else m.reference_bankroll
            )
        )
        cash = m.reference_bankroll + realized - total
        reserve = m.intraday_cash_reserve_ratio * (
            eff_bankroll if self.params.enable_bankroll_compounding else m.reference_bankroll
        )

        f_star = max(0.0, (cand.fair - cand.limit) / (1.0 - cand.limit))
        kelly_target_usd = (
            kelly_usd_override
            if kelly_usd_override is not None
            else (m.kelly_fraction * f_star * eff_bankroll * max(0.0, min(1.0, kelly_multiplier)))
        )
        eff_event_cap_usd = (
            min(m.max_city_exposure_usd, self.params.max_event_exposure_usd)
            if self.params.max_event_exposure_usd is not None
            else m.max_city_exposure_usd
        )
        city_cap_rem = eff_event_cap_usd - city_committed
        caps = {
            R_KELLY_SMALL: kelly_target_usd,
            R_BUCKET_CAP: m.max_bucket_usd - bucket_committed,
            R_CITY_CAP: city_cap_rem,
        }
        if self.params.enable_synoptic_cluster_cap:
            station_comm = await self.store.commitments_by_station(
                model_version=cand.model_version,
                strategy_version=m.strategy_version,
            )
            icao_u = event.station.icao.strip().upper()
            if self.params.max_station_exposure_usd is not None:
                caps[R_CITY_CAP] = min(
                    caps[R_CITY_CAP],
                    self.params.max_station_exposure_usd - station_comm.get(icao_u, 0.0),
                )
            if self.params.max_cluster_exposure_usd is not None:
                cluster = SYNOPTIC_CLUSTER_BY_STATION.get(icao_u)
                if cluster is not None:
                    cluster_comm = sum(
                        v
                        for st_code, v in station_comm.items()
                        if SYNOPTIC_CLUSTER_BY_STATION.get(st_code) == cluster
                    )
                else:
                    cluster_comm = station_comm.get(icao_u, 0.0)
                caps[R_CLUSTER_CAP] = self.params.max_cluster_exposure_usd - cluster_comm
        if phase == PHASE_PREMARKET:
            caps[R_RESERVE] = cash - reserve
        else:
            caps[R_RESERVE] = cash
        binding = min(caps, key=lambda k: caps[k])
        size_usd = caps[binding]
        shares = math.floor(max(0.0, size_usd) / cand.limit * 100.0 + _EPS) / 100.0
        notional = round(shares * cand.limit, 6)
        if notional < self.params.min_order_usd - _EPS:
            await self._skip(
                result, event, cand.bucket_id, [binding], cand.model_version,
                {"caps": {k: round(v, 4) for k, v in caps.items()}},
            )
            return
        min_entry_shares = max(self.params.min_order_shares, self.params.min_entry_shares)
        if shares < min_entry_shares - _EPS:
            await self._skip(
                result,
                event,
                cand.bucket_id,
                [R_MIN_SHARES],
                cand.model_version,
                {
                    "shares": shares,
                    "min_entry_shares": min_entry_shares,
                    "limit_price": cand.limit,
                    "size_usd": notional,
                    "binding": binding,
                },
            )
            return

        reason = R_ENTRY_EDGE if phase == PHASE_PREMARKET else R_INTRADAY_ENTRY_EDGE
        reason_codes = [reason, f"BINDING_{binding}"]
        if cand.outcome_side == "NO":
            reason_codes.append(R_BUY_NO_EDGE)
        if not cand.post_only:
            reason_codes.append(R_TAKER_EDGE)
        signal = SignalCard(
            signal_id=f"sig-{uuid.uuid4().hex[:12]}",
            event_id=event.event_id,
            station_icao=event.station.icao,
            bucket_id=cand.bucket_id,
            bucket_label=cand.label,
            phase=phase,
            side="BUY",
            outcome_side=cand.outcome_side,
            fair_probability=cand.fair,
            limit_price=cand.limit,
            target_exit_price=None,
            edge=cand.edge,
            suggested_size_usd=notional,
            reason_codes=reason_codes,
            model_version=cand.model_version,
            strategy_version=m.strategy_version,
            created_at_utc=now,
        )
        await self.store.insert_signal(signal)
        result.signals.append(signal)
        order = MakerOrder(
            order_id=f"ord-{uuid.uuid4().hex[:12]}",
            event_id=event.event_id,
            station_icao=event.station.icao,
            bucket_id=cand.bucket_id,
            token_id=cand.token_id,
            side="BUY",
            outcome_side=cand.outcome_side,
            limit_price=cand.limit,
            size_shares=shares,
            size_usd=notional,
            post_only=cand.post_only,
            phase=phase,
            status="OPEN",
            expected_edge=round(cand.edge, 6),
            model_version=cand.model_version,
            strategy_version=m.strategy_version,
            created_at_utc=now,
            updated_at_utc=now,
        )
        placed = await self.executor.place_order(order)
        await self._record_placement(event, placed, signal, result)

    async def _record_placement(
        self, event: WeatherEvent, placed: MakerOrder, signal: SignalCard, result: TickResult
    ) -> None:
        self._last_skip.pop((event.event_id, placed.bucket_id), None)
        if placed.status == "CANCELLED":
            reject_reason = R_POST_ONLY_REJECT if placed.post_only else R_TAKER_UNFILLED
            await self._audit(
                "ORDER_REJECTED",
                [reject_reason],
                placed.model_version,
                event_id=event.event_id,
                bucket_id=placed.bucket_id,
                strategy_version=placed.strategy_version,
                detail={
                    "order_id": placed.order_id,
                    "outcome_side": placed.outcome_side,
                    "limit_price": placed.limit_price,
                    "post_only": placed.post_only,
                },
            )
            return
        result.placed.append(placed)
        if not placed.post_only:
            order_fills = [
                f
                for f in await self.store.list_fills(limit=100, event_id=event.event_id, side=placed.side)
                if f.order_id == placed.order_id
            ]
            if order_fills:
                existing_ids = {f.fill_id for f in result.fills}
                result.fills.extend(f for f in order_fills if f.fill_id not in existing_ids)
        await self._audit(
            "ORDER_PLACED",
            signal.reason_codes,
            placed.model_version,
            event_id=event.event_id,
            bucket_id=placed.bucket_id,
            strategy_version=placed.strategy_version,
            detail={
                "order_id": placed.order_id,
                "signal_id": signal.signal_id,
                "side": placed.side,
                "outcome_side": placed.outcome_side,
                "phase": placed.phase,
                "limit_price": placed.limit_price,
                "size_shares": placed.size_shares,
                "size_usd": placed.size_usd,
                "edge": signal.edge,
                "expected_edge": placed.expected_edge if placed.expected_edge is not None else signal.edge,
                "fair_probability": signal.fair_probability,
                "post_only": placed.post_only,
            },
        )

    async def _manage_exit(
        self,
        event: WeatherEvent,
        pos: PositionRecord,
        prob: BucketFairProbability | None,
        yes_book: OrderBookSnapshot | None,
        metar: MetarObservation | None,
        now: datetime,
        result: TickResult,
        default_mv: str,
    ) -> None:
        if pos.shares <= _EPS:
            return
        b_meta = next((b for b in event.buckets if b.bucket_id == pos.bucket_id), None)
        book = self._effective_book_for_side(
            yes_book,
            pos.outcome_side,
            b_meta.no_token_id if b_meta is not None else None,
        )
        tick = resolve_tick_size(book, self.params.tick_size)
        is_zeroed = bool(prob is not None and prob.is_impossible)
        side_zeroed = is_zeroed and pos.outcome_side == "YES"
        no_valid_bid = book is not None and (book.best_bid is None or book.best_bid < tick - _EPS)
        if side_zeroed or no_valid_bid:
            existing_active = [
                o
                for o in await self.store.list_resting_orders(pos.event_id)
                if o.bucket_id == pos.bucket_id and o.outcome_side == pos.outcome_side
            ]
            for o in existing_active:
                await self.executor.cancel_order(o.order_id)
                result.cancelled.append(o.order_id)
            await self._skip(
                result,
                event,
                pos.bucket_id,
                [R_SKIP_EXIT_NO_BID],
                (prob.model_version if prob is not None else None) or default_mv,
                {
                    "outcome_side": pos.outcome_side,
                    "is_impossible": side_zeroed,
                    "best_bid": book.best_bid if book is not None else None,
                    "tick_size": tick,
                    "cancelled_orders": [o.order_id for o in existing_active],
                },
            )
            return
        if self.params.hold_to_expiry:
            return
        if prob is None or book is None or self._is_stale(book, now):
            return
        fair = (1.0 - prob.fair_probability) if pos.outcome_side == "NO" else prob.fair_probability
        passive_sell = self._passive_sell_limit(book)
        if passive_sell is None:
            return
        residual = fair - passive_sell  # expected value left by holding instead of exiting here
        entry_fair = await self.store.latest_entry_fair(
            pos.event_id, pos.bucket_id, outcome_side=pos.outcome_side
        )
        if entry_fair is None:
            entry_fair = pos.avg_entry_price + self.manifest.min_edge
        last_buy = await self.store.last_buy_fill_time(
            pos.event_id, pos.bucket_id, outcome_side=pos.outcome_side
        )
        metar_fresh = (
            metar is not None
            and metar.is_routine
            and metar.observed_at_utc <= now
            and (now - metar.observed_at_utc) <= timedelta(minutes=self.params.metar_fresh_minutes)
            and (last_buy is None or metar.observed_at_utc > last_buy)
        )

        reasons: list[str] = []
        exit_limit: float | None = passive_sell
        fair_below_market = book.best_bid is not None and fair < book.best_bid - _EPS
        early_exit_time_ok = True
        if (
            self.params.early_exit_min_local_hour_highest is not None
            and event.polarity == Polarity.HIGHEST
        ):
            try:
                tz_ex: Any = ZoneInfo(event.station.timezone)
            except (ZoneInfoNotFoundError, Exception):
                tz_ex = timezone.utc
            local_dt_ex = ensure_utc(now).astimezone(tz_ex)
            if local_dt_ex.date() < event.local_date:
                early_exit_time_ok = False
            elif local_dt_ex.date() == event.local_date:
                local_hr_ex = local_dt_ex.hour + local_dt_ex.minute / 60.0
                if local_hr_ex < self.params.early_exit_min_local_hour_highest - _EPS:
                    early_exit_time_ok = False
        if (
            not self.params.disable_early_exit
            and not (self.params.disable_early_exit_highest and event.polarity == Polarity.HIGHEST)
            and early_exit_time_ok
            and metar_fresh
            and (
                (
                    (entry_fair - fair) >= self.params.erosion_threshold - _EPS
                    and residual < self.manifest.min_edge - _EPS
                )
                or fair_below_market
            )
        ):
            reasons = [R_EARLY_EXIT]
            exit_limit = passive_sell
            if self.params.early_exit_min_fair_floor and not is_zeroed and exit_limit is not None:
                fair_floor = math.ceil(fair / tick - _EPS) * tick
                if book.best_bid is not None:
                    fair_floor = max(fair_floor, book.best_bid + tick)
                floored = clamp_order_price(min(max(exit_limit, fair_floor), 1.0 - tick), tick)
                if floored is not None:
                    exit_limit = floored
        elif not self.params.disable_profit_take and self.params.enable_dynamic_take_profit:
            tp_limit = self._dynamic_take_profit_limit(book, pos.avg_entry_price, fair)
            if tp_limit is not None:
                reasons = [R_DYNAMIC_TAKE_PROFIT]
                exit_limit = tp_limit
        elif not self.params.disable_profit_take:
            fee_per_share = (
                await self.store.entry_fee_per_share(
                    pos.event_id, pos.bucket_id, outcome_side=pos.outcome_side
                )
                if self.params.account_entry_fee_in_profit_take
                else 0.0
            )
            min_sell_floor = pos.avg_entry_price + fee_per_share + max(0.0, self.params.profit_take_min_profit)
            if (
                residual <= self.params.convergence_edge + _EPS
                and passive_sell > min_sell_floor + _EPS
            ):
                reasons = [R_PROFIT_TAKE]
                exit_limit = passive_sell

        exit_sv = pos.strategy_version or self.manifest.strategy_version
        if self.params.cancel_stale_exit_orders and is_zeroed and pos.outcome_side == "NO":
            existing_no_sells = [
                o
                for o in await self.store.list_resting_orders(pos.event_id)
                if o.bucket_id == pos.bucket_id
                and o.side == "SELL"
                and o.outcome_side == pos.outcome_side
            ]
            for o in existing_no_sells:
                await self.executor.cancel_order(o.order_id)
                result.cancelled.append(o.order_id)
                await self._audit(
                    "CANCEL_EXIT",
                    [R_STALE_EXIT_CANCEL],
                    (prob.model_version if prob is not None else None) or default_mv,
                    event_id=event.event_id,
                    bucket_id=pos.bucket_id,
                    strategy_version=exit_sv,
                    detail={
                        "order_id": o.order_id,
                        "outcome_side": pos.outcome_side,
                        "limit_price": o.limit_price,
                        "no_guaranteed_win": True,
                    },
                )
            return

        if not reasons or exit_limit is None:
            if self.params.cancel_stale_exit_orders:
                stale_sells = [
                    o
                    for o in await self.store.list_resting_orders(pos.event_id)
                    if o.bucket_id == pos.bucket_id
                    and o.side == "SELL"
                    and o.outcome_side == pos.outcome_side
                ]
                for o in stale_sells:
                    await self.executor.cancel_order(o.order_id)
                    result.cancelled.append(o.order_id)
                    await self._audit(
                        "CANCEL_EXIT",
                        [R_STALE_EXIT_CANCEL],
                        prob.model_version or default_mv,
                        event_id=event.event_id,
                        bucket_id=pos.bucket_id,
                        strategy_version=exit_sv,
                        detail={
                            "order_id": o.order_id,
                            "outcome_side": pos.outcome_side,
                            "limit_price": o.limit_price,
                            "fair_probability": round(fair, 6),
                            "passive_sell": passive_sell,
                        },
                    )
            return

        existing = [
            o
            for o in await self.store.list_resting_orders(pos.event_id)
            if o.bucket_id == pos.bucket_id
            and o.side == "SELL"
            and o.outcome_side == pos.outcome_side
        ]

        # Polymarket CLOB V2 rejects limit SELL orders < 5 shares (HTTP 400).
        # Explicitly handle dust (< min_order_shares): never post a limit SELL; either
        # close via taker market exit when a valid bid exists, or hold to settlement.
        if pos.shares < self.params.min_order_shares - _EPS:
            for o in existing:
                await self.executor.cancel_order(o.order_id)
                result.cancelled.append(o.order_id)
            taker_exit_fn = getattr(self.executor, "execute_taker_exit", None)
            taker_exit_fee_per_share = (
                calculate_order_fee_usd(book.best_bid, 1.0, is_maker=False, event=event)
                if book.best_bid is not None
                else 0.0
            )
            dust_profit_floor = (
                pos.avg_entry_price
                + taker_exit_fee_per_share
                + max(0.0, self.params.profit_take_min_profit)
            )
            can_market_exit = (
                callable(taker_exit_fn)
                and book.best_bid is not None
                and book.best_bid >= tick - _EPS
                and (
                    R_EARLY_EXIT in reasons
                    or book.best_bid > dust_profit_floor + _EPS
                )
            )
            if can_market_exit:
                _taker_order, taker_fills = await taker_exit_fn(
                    event=event,
                    bucket_id=pos.bucket_id,
                    shares=pos.shares,
                    book=book,
                    model_version=prob.model_version or default_mv,
                    strategy_version=exit_sv,
                    limit_price=tick,
                    phase=PHASE_INTRADAY,
                    outcome_side=pos.outcome_side,
                )
                result.fills.extend(taker_fills)
                await self._audit(
                    "DUST_TAKER_EXIT",
                    [R_EXIT_DUST_HOLD, *reasons],
                    prob.model_version or default_mv,
                    event_id=event.event_id,
                    bucket_id=pos.bucket_id,
                    strategy_version=exit_sv,
                    detail={
                        "outcome_side": pos.outcome_side,
                        "shares": pos.shares,
                        "best_bid": book.best_bid,
                        "fills_count": len(taker_fills),
                    },
                )
            else:
                await self._skip(
                    result,
                    event,
                    pos.bucket_id,
                    [R_EXIT_DUST_HOLD],
                    prob.model_version or default_mv,
                    {
                        "outcome_side": pos.outcome_side,
                        "shares": pos.shares,
                        "min_order_shares": self.params.min_order_shares,
                        "best_bid": book.best_bid,
                        "action": "hold_to_settlement",
                    },
                )
            return

        exit_tol = (
            max(_EPS, self.params.exit_reprice_hysteresis_ticks * tick - _EPS)
            if self.params.exit_reprice_hysteresis_ticks > 0
            else _EPS
        )
        if any(abs(o.limit_price - exit_limit) < exit_tol and o.size_shares >= pos.shares - _EPS for o in existing):
            return
        for o in existing:
            await self.executor.cancel_order(o.order_id)
            result.cancelled.append(o.order_id)

        signal = SignalCard(
            signal_id=f"sig-{uuid.uuid4().hex[:12]}",
            event_id=pos.event_id,
            station_icao=pos.station_icao,
            bucket_id=pos.bucket_id,
            bucket_label=pos.bucket_label,
            phase=PHASE_INTRADAY,
            side="SELL",
            outcome_side=pos.outcome_side,
            fair_probability=fair,
            limit_price=exit_limit,
            target_exit_price=exit_limit,
            edge=round(exit_limit - fair, 6),
            suggested_size_usd=round(pos.shares * exit_limit, 6),
            reason_codes=reasons,
            model_version=prob.model_version or default_mv,
            strategy_version=exit_sv,
            created_at_utc=now,
        )
        await self.store.insert_signal(signal)
        result.signals.append(signal)
        if pos.outcome_side == "NO":
            token_id = (b_meta.no_token_id if b_meta and b_meta.no_token_id else book.token_id)
        else:
            token_id = (b_meta.token_id if b_meta is not None else book.token_id)
        order = MakerOrder(
            order_id=f"ord-{uuid.uuid4().hex[:12]}",
            event_id=pos.event_id,
            station_icao=pos.station_icao,
            bucket_id=pos.bucket_id,
            token_id=token_id,
            side="SELL",
            outcome_side=pos.outcome_side,
            limit_price=exit_limit,
            size_shares=pos.shares,
            size_usd=round(pos.shares * exit_limit, 6),
            post_only=True,
            phase=PHASE_INTRADAY,
            status="OPEN",
            expected_edge=pos.expected_edge,
            model_version=signal.model_version,
            strategy_version=exit_sv,
            created_at_utc=now,
            updated_at_utc=now,
        )
        placed = await self.executor.place_order(order)
        await self._record_placement(event, placed, signal, result)

    # ---- live wiring ----------------------------------------------------------------------
    async def run_cycle(
        self,
        events: list[WeatherEvent],
        stream: Any,
        latest_metars: Mapping[str, MetarObservation] | None = None,
        model_version: str | None = None,
        speci_alerts: Mapping[str, SpeciCancelAlert] | None = None,
        wn3_overlay_enabled: bool = False,
        wn3_coverage_ready_by_event: Mapping[str, bool] | None = None,
    ) -> list[TickResult]:
        """Evaluate events against the latest persisted probabilities and live ``ClobOrderBookStream``."""
        from weather_quant.probability.engine import get_latest_event_probability_snapshot

        now = self.clock.now()
        ensure_fresh_fn = getattr(stream, "ensure_fresh_snapshots", None)
        if callable(ensure_fresh_fn) and events:
            active_tokens = [
                bucket.token_id
                for event in events
                if settlement_close_utc(event) > now
                for bucket in event.buckets
            ]
            if active_tokens:
                try:
                    await ensure_fresh_fn(
                        token_ids=active_tokens,
                        now=now,
                        stale_threshold_seconds=self.manifest.stale_feed_seconds,
                    )
                except Exception:
                    pass
        out: list[TickResult] = []
        ticked_event_ids: set[str] = set()
        for event in events:
            snap = await get_latest_event_probability_snapshot(self.db, event.event_id, model_version)
            if snap is None:
                continue
            books: dict[str, OrderBookSnapshot] = {}
            for bucket in event.buckets:
                book = stream.get_snapshot(
                    bucket.token_id, now=now, stale_threshold_seconds=self.manifest.stale_feed_seconds
                )
                if book is not None:
                    books[bucket.bucket_id] = book
            metar = (latest_metars or {}).get(event.station.icao)
            speci = (speci_alerts or {}).get(event.station.icao.upper())
            wn3_ready = (
                wn3_coverage_ready_by_event.get(event.event_id)
                if wn3_coverage_ready_by_event is not None
                else None
            )
            out.append(
                await self.tick_event(
                    event,
                    snap,
                    books,
                    metar,
                    speci_alert=speci,
                    wn3_overlay_enabled=wn3_overlay_enabled,
                    wn3_coverage_ready=wn3_ready,
                )
            )
            ticked_event_ids.add(event.event_id)

        # Ensure any remaining OPEN positions (e.g. inactive/expired events) still reflect ZEROED losses
        for pos in await self.store.list_positions(status="OPEN"):
            if pos.event_id in ticked_event_ids:
                continue
            snap = await get_latest_event_probability_snapshot(
                self.db, pos.event_id, model_version or pos.model_version
            )
            if snap is None:
                continue
            prob = next((b for b in snap.buckets if b.bucket_id == pos.bucket_id), None)
            if prob is not None and prob.is_impossible:
                mark, _ = calculate_liquidation_mark_and_upnl(
                    shares=pos.shares,
                    cost_basis_usd=pos.cost_basis_usd,
                    best_bid=None,
                    is_impossible=True,
                )
                await self.store.mark_position(pos, mark, now)
        return out
