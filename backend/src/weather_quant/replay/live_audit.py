"""Fast read-only Live BUY NO Edge, Exit & Station-vs-Market Audit service.

Computes decision-aligned live trading analytics strictly from SQLite (`positions`,
`fills`, `clv_snapshots`, `weather_events`) in < 100 ms, plus an optional on-demand
`vs Polymarket` premarket benchmark (`Model MAE` vs `Polymarket MAE` and `ΔLL`)
against archived orderbooks and Routine METAR settlement ground truth.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from weather_quant.archive.parquet_store import ParquetArchiveStore
from weather_quant.domain.clock import ensure_utc
from weather_quant.domain.models import Bucket, Polarity, WeatherEvent
from weather_quant.probability.engine import (
    EnsembleProbabilityEngine,
    bucket_distance,
    bucket_effective_bounds,
    bucket_effective_bounds_c,
    round_half_away,
    to_event_unit,
)
from weather_quant.probability.student_t_emos import region_of_station
from weather_quant.storage.database import Database

_PROB_FLOOR = 1e-4

AlphaTier = Literal["ALPHA", "WATCH", "DRAG"]


class LiveBandAuditRow(BaseModel):
    """Performance & calibration summary for one BUY NO entry price band."""

    band: str
    trades: int = 0
    wins: int = 0
    losses: int = 0
    realized_wr: float = 0.0
    avg_fair_no: float | None = None
    overconfidence: float | None = None
    cost_usd: float = 0.0
    realized_pnl_usd: float = 0.0
    roi_pct: float = 0.0


class LiveSegmentAuditRow(BaseModel):
    """Performance summary for one market segment."""

    segment: str
    trades: int = 0
    wins: int = 0
    losses: int = 0
    realized_wr: float = 0.0
    realized_pnl_usd: float = 0.0
    pnl_per_trade_usd: float = 0.0


class LiveExitAuditRow(BaseModel):
    """Performance breakdown by exit outcome type."""

    exit_kind: str
    trades: int = 0
    realized_pnl_usd: float = 0.0
    avg_pnl_usd: float = 0.0


class LiveStationAlphaRow(BaseModel):
    """Per-station live PnL paired with optional Model-vs-Polymarket premarket benchmark."""

    station_icao: str
    city: str
    segment: str
    trades: int = 0
    wins: int = 0
    losses: int = 0
    realized_wr: float = 0.0
    realized_pnl_usd: float = 0.0
    pnl_per_trade_usd: float = 0.0
    avg_mk_clv_30m: float | None = None
    eval_days: int = 0
    model_mae_c: float | None = None
    market_mae_c: float | None = None
    dll_vs_market: float | None = None
    alpha_tier: AlphaTier = "WATCH"


class LiveBuyNoAuditReport(BaseModel):
    """Complete read-only live BUY NO edge, exit, and station-alpha audit."""

    generated_at_utc: datetime
    model_version: str
    strategy_version: str
    filter_by_model: bool = False
    include_market_benchmark: bool = False
    first_trade_at_utc: datetime | None = None
    last_trade_at_utc: datetime | None = None
    trading_days: int = 0
    total_closed_trades: int = 0
    open_positions_count: int = 0
    wins: int = 0
    losses: int = 0
    realized_wr: float = 0.0
    total_realized_pnl_usd: float = 0.0
    total_unrealized_pnl_usd: float = 0.0
    avg_mk_clv_30m: float | None = None
    bands: list[LiveBandAuditRow] = Field(default_factory=list)
    segments: list[LiveSegmentAuditRow] = Field(default_factory=list)
    exits: list[LiveExitAuditRow] = Field(default_factory=list)
    stations: list[LiveStationAlphaRow] = Field(default_factory=list)


def _segment_of(ev: WeatherEvent | None) -> str:
    if ev is None:
        return "UNKNOWN"
    if ev.polarity == Polarity.LOWEST:
        return "LOWEST"
    reg = region_of_station(ev.station)
    if reg == "US":
        return "US_HIGHEST"
    if reg == "EU":
        return "EU_HIGHEST"
    return "OTHER_INTL_HIGHEST"


def _band_of(entry_price: float) -> str:
    if entry_price < 0.45:
        return "<45c"
    if entry_price < 0.65:
        return "45-65c"
    if entry_price < 0.75:
        return "65-75c"
    if entry_price < 0.82:
        return "75-82c"
    if entry_price <= 0.88 + 1e-6:
        return "82-88c"
    return ">88c"


def _classify_alpha_tier(
    *,
    trades: int,
    realized_pnl_usd: float,
    dll_vs_market: float | None,
    eval_days: int,
) -> AlphaTier:
    if trades >= 5 and realized_pnl_usd > 0.0:
        if dll_vs_market is None or dll_vs_market >= -0.15:
            return "ALPHA"
    if eval_days >= 5 and dll_vs_market is not None and dll_vs_market > 0.01:
        if trades == 0 or realized_pnl_usd >= 0.0:
            return "ALPHA"
    if (trades >= 5 and realized_pnl_usd < -2.0) or (
        eval_days >= 5
        and dll_vs_market is not None
        and dll_vs_market <= -0.15
        and (trades == 0 or realized_pnl_usd < 0.0)
    ):
        return "DRAG"
    return "WATCH"


def _resolve_winning_bucket_id(ev: WeatherEvent, actual_c: float) -> str | None:
    if not ev.buckets:
        return None
    actual_u = to_event_unit(actual_c, ev.unit)
    bounds = [bucket_effective_bounds(b) for b in ev.buckets]
    is_int = any(b[2] for b in bounds)
    test_val = float(round_half_away(actual_u)) if is_int else actual_u
    for b, (lo, hi, _) in zip(ev.buckets, bounds):
        if lo <= test_val < hi:
            return b.bucket_id
    best_i = min(range(len(bounds)), key=lambda i: bucket_distance(test_val, bounds[i][0], bounds[i][1]))
    return ev.buckets[best_i].bucket_id


def _bucket_centers_c(ordered: list[Bucket]) -> list[float]:
    bounds = [bucket_effective_bounds_c(b) for b in ordered]
    widths = sorted(hi - lo for lo, hi, _ in bounds if math.isfinite(lo) and math.isfinite(hi))
    step = widths[len(widths) // 2] if widths else 1.0
    centers: list[float] = []
    for lo, hi, _ in bounds:
        if math.isfinite(lo) and math.isfinite(hi):
            centers.append(0.5 * (lo + hi))
        elif math.isfinite(hi):
            centers.append(hi - 0.5 * step)
        elif math.isfinite(lo):
            centers.append(lo + 0.5 * step)
        else:
            centers.append(0.0)
    return centers


def _compute_market_benchmark_sync(
    *,
    archive_store: ParquetArchiveStore,
    events: list[WeatherEvent],
    preds_by_event: dict[str, dict[str, float]],
    metars_by_station: dict[str, list[tuple[datetime, float, bool]]],
    lookback_days: int,
    now_utc: datetime,
) -> dict[str, dict[str, Any]]:
    """Compare stored model premarket predictions vs archived CLOB midpoints against settled METAR truth."""
    min_date = (now_utc - timedelta(days=max(1, lookback_days))).date()
    today_utc = now_utc.date()

    # Build target premarket cutoff (h=1h before local midnight) for completed events
    target_events: list[tuple[WeatherEvent, float, str, float]] = []
    target_ts_by_eid: dict[str, float] = {}
    min_ts = float("inf")
    max_ts = float("-inf")

    for ev in events:
        if ev.local_date < min_date or ev.local_date >= today_utc:
            continue
        if ev.event_id not in preds_by_event:
            continue
        icao = ev.station.icao.upper()
        tz = ZoneInfo(ev.station.timezone)
        day_temps = [
            temp_c
            for obs_utc, temp_c, has_tenths in metars_by_station.get(icao, ())
            if obs_utc.astimezone(tz).date() == ev.local_date
        ]
        if len(day_temps) < 6:
            continue
        actual_c = max(day_temps) if ev.polarity == Polarity.HIGHEST else min(day_temps)
        win_bid = _resolve_winning_bucket_id(ev, actual_c)
        if win_bid is None:
            continue
        d0_utc = datetime(ev.local_date.year, ev.local_date.month, ev.local_date.day, 0, 0, tzinfo=tz).astimezone(
            timezone.utc
        )
        t_lim = (d0_utc - timedelta(hours=1)).timestamp()
        target_events.append((ev, t_lim, win_bid, actual_c))
        target_ts_by_eid[ev.event_id] = t_lim
        min_ts = min(min_ts, t_lim - 7200.0)
        max_ts = max(max_ts, t_lim)

    if not target_events:
        return {}

    # Scan only relevant orderbook partitions strictly within [min_ts, max_ts]
    best_mids: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    ob_root = archive_store.base_dir / "orderbook"
    try:
        if ob_root.exists():
            for part_dir in sorted(ob_root.glob("dt=*")):
                dt_str = part_dir.name.removeprefix("dt=")
                try:
                    dp = date.fromisoformat(dt_str)
                    p_start = datetime(dp.year, dp.month, dp.day, tzinfo=timezone.utc).timestamp()
                    if p_start + 86400.0 < min_ts or p_start > max_ts:
                        continue
                except ValueError:
                    continue
                for pfile in sorted(part_dir.glob("*.parquet")):
                    try:
                        tbl = pq.read_table(
                            pfile,
                            columns=["event_id", "bucket_id", "midpoint", "best_bid", "best_ask", "ingested_at_utc", "is_stale"],
                            use_threads=False,
                        )
                    except Exception:
                        continue
                    eids = tbl.column("event_id").to_pylist()
                    bids = tbl.column("bucket_id").to_pylist()
                    mids = tbl.column("midpoint").to_pylist()
                    bbs = tbl.column("best_bid").to_pylist()
                    bas = tbl.column("best_ask").to_pylist()
                    tss = tbl.column("ingested_at_utc").to_pylist()
                    stales = tbl.column("is_stale").to_pylist()
                    del tbl
                    for eid, bid, mid, bb, ba, raw_ts, stale in zip(eids, bids, mids, bbs, bas, tss, stales):
                        t_lim = target_ts_by_eid.get(eid)
                        if t_lim is None or stale or mid is None or bb is None or ba is None:
                            continue
                        if (ba - bb) > 0.25:
                            continue
                        if isinstance(raw_ts, datetime):
                            ts_f = ensure_utc(raw_ts).timestamp()
                        else:
                            try:
                                ts_f = ensure_utc(datetime.fromisoformat(str(raw_ts))).timestamp()
                            except ValueError:
                                continue
                        if t_lim - 7200.0 <= ts_f < t_lim:
                            bmap = best_mids[eid]
                            prev = bmap.get(bid)
                            if prev is None or ts_f > prev[0]:
                                bmap[bid] = (ts_f, float(mid))
    finally:
        archive_store.release_unused_memory()

    agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"err_mod": [], "err_mkt": [], "dll": []})
    for ev, _t_lim, win_bid, actual_c in target_events:
        bmap = best_mids.get(ev.event_id)
        if not bmap or len(bmap) < max(3, int(0.60 * len(ev.buckets))):
            continue
        raw_sum = sum(v[1] for v in bmap.values())
        if not (0.75 <= raw_sum <= 1.40):
            continue
        ordered = sorted(ev.buckets, key=lambda b: b.outcome_index)
        centers = _bucket_centers_c(ordered)
        p_mod_raw = preds_by_event[ev.event_id]
        s_mod = sum(max(_PROB_FLOOR, float(p_mod_raw.get(b.bucket_id, _PROB_FLOOR))) for b in ordered)
        p_mod = {b.bucket_id: max(_PROB_FLOOR, float(p_mod_raw.get(b.bucket_id, _PROB_FLOOR))) / s_mod for b in ordered}

        s_mkt = sum(max(_PROB_FLOOR, bmap.get(b.bucket_id, (0.0, _PROB_FLOOR))[1]) for b in ordered)
        p_mkt = {b.bucket_id: max(_PROB_FLOOR, bmap.get(b.bucket_id, (0.0, _PROB_FLOOR))[1]) / s_mkt for b in ordered}

        mu_mod = sum(p_mod[b.bucket_id] * c for b, c in zip(ordered, centers))
        mu_mkt = sum(p_mkt[b.bucket_id] * c for b, c in zip(ordered, centers))
        dll = math.log(p_mod.get(win_bid, _PROB_FLOOR)) - math.log(p_mkt.get(win_bid, _PROB_FLOOR))

        icao = ev.station.icao.upper()
        agg[icao]["err_mod"].append(abs(mu_mod - actual_c))
        agg[icao]["err_mkt"].append(abs(mu_mkt - actual_c))
        agg[icao]["dll"].append(dll)

    out: dict[str, dict[str, Any]] = {}
    for icao, vals in agg.items():
        n = len(vals["dll"])
        if n > 0:
            out[icao] = {
                "eval_days": n,
                "model_mae_c": round(sum(vals["err_mod"]) / n, 3),
                "market_mae_c": round(sum(vals["err_mkt"]) / n, 3),
                "dll_vs_market": round(sum(vals["dll"]) / n, 4),
            }
    return out


async def build_live_buy_no_audit(
    db: Database,
    archive_store: ParquetArchiveStore | None = None,
    *,
    strategy_version: str | None = None,
    model_version: str | None = None,
    filter_by_model: bool = False,
    include_market_benchmark: bool = False,
    lookback_days: int = 21,
    now_utc: datetime | None = None,
) -> LiveBuyNoAuditReport:
    """Build a fast read-only Live BUY NO Edge, Exit & Station-vs-Market audit report."""
    now_utc = ensure_utc(now_utc) if now_utc is not None else datetime.now(timezone.utc)
    resolved_sv = strategy_version
    if not resolved_sv:
        try:
            resolved_sv = (await db.get_active_strategy_version()).strategy_version
        except RuntimeError:
            resolved_sv = "kelly-multi-strict-v6.3.4b"
    resolved_mv = model_version
    if not resolved_mv:
        try:
            resolved_mv = (await db.get_active_model_version()).model_version
        except RuntimeError:
            resolved_mv = "emos-phys-ai-v4.6.2b"

    events = await db.list_weather_events(active_only=False)
    ev_by_id = {e.event_id: e for e in events}
    station_meta: dict[str, tuple[str, str]] = {}
    for e in events:
        icao = e.station.icao.upper()
        if icao not in station_meta:
            station_meta[icao] = (e.station.city, _segment_of(e))

    # Read positions, fills, and 30m CLV snapshots strictly read-only via db.conn
    pos_sql = """
        SELECT position_id, event_id, station_icao, bucket_id, outcome_side,
               shares, avg_entry_price, cost_basis_usd, unrealized_pnl_usd,
               realized_pnl_usd, status, expected_edge, updated_at_utc
        FROM positions
        WHERE strategy_version = ?
    """
    pos_params: list[Any] = [resolved_sv]
    if filter_by_model:
        pos_sql += " AND model_version = ?"
        pos_params.append(resolved_mv)
    pos_rows = await (await db.conn.execute(pos_sql, tuple(pos_params))).fetchall()

    fill_sql = """
        SELECT event_id, bucket_id, outcome_side, side, fill_price, fill_shares,
               fill_usd, is_maker, expected_edge, filled_at_utc
        FROM fills
        WHERE strategy_version = ?
    """
    fill_params: list[Any] = [resolved_sv]
    if filter_by_model:
        fill_sql += " AND model_version = ?"
        fill_params.append(resolved_mv)
    fill_rows = await (await db.conn.execute(fill_sql, tuple(fill_params))).fetchall()

    clv_sql = """
        SELECT f.station_icao, c.clv
        FROM clv_snapshots c
        JOIN fills f ON f.fill_id = c.fill_id
        WHERE c.strategy_version = ?
          AND c.horizon_minutes = 30
          AND f.side = 'BUY'
          AND f.is_maker = 1
    """
    clv_params: list[Any] = [resolved_sv]
    if filter_by_model:
        clv_sql += " AND c.model_version = ?"
        clv_params.append(resolved_mv)
    clv_rows = await (await db.conn.execute(clv_sql, tuple(clv_params))).fetchall()

    # Collect trade timestamps to compute inclusive active trading span in days
    trade_timestamps: list[datetime] = []
    for r in fill_rows:
        if r[9]:
            try:
                trade_timestamps.append(ensure_utc(datetime.fromisoformat(str(r[9]))))
            except ValueError:
                pass
    if not trade_timestamps:
        for r in pos_rows:
            if r[12]:
                try:
                    trade_timestamps.append(ensure_utc(datetime.fromisoformat(str(r[12]))))
                except ValueError:
                    pass

    # Group fills by (event_id, bucket_id, outcome_side) to reconstruct cost & exit kind
    fills_by_key: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"buy_usd": 0.0, "buy_sh": 0.0, "sell_usd": 0.0, "sell_sh": 0.0, "exp_edges": []}
    )
    for r in fill_rows:
        key = (str(r[0]), str(r[1]), str(r[2] or "YES"))
        grp = fills_by_key[key]
        if str(r[3]) == "BUY":
            grp["buy_usd"] += float(r[6] or 0.0)
            grp["buy_sh"] += float(r[5] or 0.0)
            if r[8] is not None:
                grp["exp_edges"].append(float(r[8]))
        elif str(r[3]) == "SELL":
            grp["sell_usd"] += float(r[6] or 0.0)
            grp["sell_sh"] += float(r[5] or 0.0)

    clv_by_station: dict[str, list[float]] = defaultdict(list)
    all_clv_30m: list[float] = []
    for st_icao, clv_val in clv_rows:
        if clv_val is not None and math.isfinite(float(clv_val)):
            v = float(clv_val)
            clv_by_station[str(st_icao).upper()].append(v)
            all_clv_30m.append(v)

    band_order = ("45-65c", "65-75c", "75-82c", "82-88c")
    band_agg: dict[str, dict[str, Any]] = {
        b: {"trades": 0, "wins": 0, "losses": 0, "cost": 0.0, "pnl": 0.0, "fairs": []} for b in band_order
    }
    seg_agg: dict[str, dict[str, Any]] = defaultdict(lambda: {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0})
    exit_agg: dict[str, dict[str, Any]] = defaultdict(lambda: {"trades": 0, "pnl": 0.0})
    st_agg: dict[str, dict[str, Any]] = defaultdict(lambda: {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0})

    open_count = 0
    total_upnl = 0.0
    total_realized = 0.0
    total_closed = 0
    total_wins = 0
    total_losses = 0

    closed_count_by_key: dict[tuple[str, str, str], int] = defaultdict(int)
    for row in pos_rows:
        if str(row[10]) != "OPEN":
            closed_count_by_key[(str(row[1]), str(row[3]), str(row[4] or "YES"))] += 1

    for row in pos_rows:
        eid = str(row[1])
        icao = str(row[2]).upper()
        bid = str(row[3])
        oside = str(row[4] or "YES")
        avg_entry = float(row[6] or 0.0)
        upnl = float(row[8] or 0.0)
        rpnl = float(row[9] or 0.0)
        status = str(row[10])
        pos_exp_edge = float(row[11]) if row[11] is not None else None

        if status == "OPEN":
            open_count += 1
            total_upnl += upnl
            continue

        total_closed += 1
        total_realized += rpnl
        is_win = rpnl > 0.0
        if is_win:
            total_wins += 1
        else:
            total_losses += 1

        ev = ev_by_id.get(eid)
        seg = _segment_of(ev)
        if icao not in station_meta and ev is not None:
            station_meta[icao] = (ev.station.city, seg)

        key = (eid, bid, oside)
        fg = fills_by_key.get(key)
        pos_count_for_key = max(1, closed_count_by_key.get(key, 1))
        if fg and fg["buy_usd"] > 0.0:
            cost_usd = fg["buy_usd"] / pos_count_for_key
        else:
            cost_usd = float(row[7] or 0.0)
        if cost_usd <= 0.0 and avg_entry > 0.0:
            cost_usd = 5.0  # safe fallback for legacy rows without fill_usd

        # Reconstruct entry fair probability from avg_entry + expected_edge
        exp_edge = pos_exp_edge
        if exp_edge is None and fg and fg["exp_edges"]:
            exp_edge = sum(fg["exp_edges"]) / len(fg["exp_edges"])
        est_fair = min(0.999, max(0.001, avg_entry + exp_edge)) if exp_edge is not None else None

        # Classify exit kind
        if status == "SETTLED":
            exit_kind = "SETTLED_WIN" if is_win else "SETTLED_LOSS"
        else:
            exit_kind = "TAKE_PROFIT" if is_win else "EARLY_EXIT"

        band = _band_of(avg_entry)
        if band not in band_agg:
            band_agg[band] = {"trades": 0, "wins": 0, "losses": 0, "cost": 0.0, "pnl": 0.0, "fairs": []}
        ba = band_agg[band]
        ba["trades"] += 1
        ba["wins"] += 1 if is_win else 0
        ba["losses"] += 0 if is_win else 1
        ba["cost"] += cost_usd
        ba["pnl"] += rpnl
        if est_fair is not None:
            ba["fairs"].append(est_fair)

        sa = seg_agg[seg]
        sa["trades"] += 1
        sa["wins"] += 1 if is_win else 0
        sa["losses"] += 0 if is_win else 1
        sa["pnl"] += rpnl

        ea = exit_agg[exit_kind]
        ea["trades"] += 1
        ea["pnl"] += rpnl

        sta = st_agg[icao]
        sta["trades"] += 1
        sta["wins"] += 1 if is_win else 0
        sta["losses"] += 0 if is_win else 1
        sta["pnl"] += rpnl

    # Optional on-demand vs Polymarket premarket benchmark
    bench_by_station: dict[str, dict[str, Any]] = {}
    if include_market_benchmark and archive_store is not None:
        min_date_iso = (now_utc - timedelta(days=max(1, lookback_days))).date().isoformat()
        # Load latest premarket prediction (strictly <= h1 cutoff) per (event_id, bucket_id)
        cutoff_by_eid: dict[str, float] = {}
        for ev in events:
            tz = ZoneInfo(ev.station.timezone)
            d0_utc = datetime(
                ev.local_date.year, ev.local_date.month, ev.local_date.day, 0, 0, tzinfo=tz
            ).astimezone(timezone.utc)
            cutoff_by_eid[ev.event_id] = (d0_utc - timedelta(hours=1)).timestamp()

        pred_rows = await (
            await db.conn.execute(
                """
                SELECT p.event_id, p.bucket_id, p.fair_probability, p.computed_at_utc
                FROM predictions p
                JOIN weather_events w ON w.event_id = p.event_id
                WHERE p.model_version = ? AND w.local_date >= ?
                ORDER BY p.computed_at_utc ASC
                """,
                (resolved_mv, min_date_iso),
            )
        ).fetchall()
        preds_by_event: dict[str, dict[str, float]] = defaultdict(dict)
        for eid, bid, fp, ts_s in pred_rows:
            eid_str = str(eid)
            t_lim = cutoff_by_eid.get(eid_str)
            if t_lim is not None:
                try:
                    pred_ts = ensure_utc(datetime.fromisoformat(str(ts_s))).timestamp()
                    if pred_ts > t_lim:
                        continue
                except ValueError:
                    continue
            preds_by_event[eid_str][str(bid)] = float(fp)

        met_rows = await (
            await db.conn.execute(
                """
                SELECT station_icao, observed_at_utc, temp_c, remark_tenths_c, has_remark_tenths, whole_temp_c
                FROM metar_observations
                WHERE is_routine = 1 AND observed_at_utc >= ?
                """,
                ((now_utc - timedelta(days=max(1, lookback_days) + 2)).isoformat(),),
            )
        ).fetchall()
        metars_by_station: dict[str, list[tuple[datetime, float, bool]]] = defaultdict(list)
        for icao_m, obs_s, temp_c, rmk_c, has_rmk, whole_c in met_rows:
            obs_dt = ensure_utc(datetime.fromisoformat(str(obs_s)))
            val_c = float(rmk_c) if (has_rmk and rmk_c is not None) else float(temp_c if temp_c is not None else whole_c)
            metars_by_station[str(icao_m).upper()].append((obs_dt, val_c, bool(has_rmk)))

        bench_by_station = await asyncio.to_thread(
            _compute_market_benchmark_sync,
            archive_store=archive_store,
            events=events,
            preds_by_event=preds_by_event,
            metars_by_station=metars_by_station,
            lookback_days=lookback_days,
            now_utc=now_utc,
        )

    # Assemble sorted output rows
    bands_out: list[LiveBandAuditRow] = []
    for b_key in list(band_order) + [k for k in band_agg if k not in band_order]:
        ba = band_agg[b_key]
        if b_key not in band_order and ba["trades"] == 0:
            continue
        wr = ba["wins"] / ba["trades"] if ba["trades"] else 0.0
        avg_f = sum(ba["fairs"]) / len(ba["fairs"]) if ba["fairs"] else None
        overc = (avg_f - wr) if (avg_f is not None and ba["trades"] > 0) else None
        roi = (ba["pnl"] / ba["cost"] * 100.0) if ba["cost"] > 1e-6 else 0.0
        bands_out.append(
            LiveBandAuditRow(
                band=b_key,
                trades=ba["trades"],
                wins=ba["wins"],
                losses=ba["losses"],
                realized_wr=round(wr, 4),
                avg_fair_no=round(avg_f, 4) if avg_f is not None else None,
                overconfidence=round(overc, 4) if overc is not None else None,
                cost_usd=round(ba["cost"], 2),
                realized_pnl_usd=round(ba["pnl"], 2),
                roi_pct=round(roi, 1),
            )
        )

    seg_order = ("OTHER_INTL_HIGHEST", "LOWEST", "EU_HIGHEST", "US_HIGHEST")
    segments_out: list[LiveSegmentAuditRow] = []
    for s_key in list(seg_order) + [k for k in seg_agg if k not in seg_order]:
        sa = seg_agg.get(s_key)
        if not sa or sa["trades"] == 0:
            continue
        segments_out.append(
            LiveSegmentAuditRow(
                segment=s_key,
                trades=sa["trades"],
                wins=sa["wins"],
                losses=sa["losses"],
                realized_wr=round(sa["wins"] / sa["trades"], 4),
                realized_pnl_usd=round(sa["pnl"], 2),
                pnl_per_trade_usd=round(sa["pnl"] / sa["trades"], 2),
            )
        )

    exits_out: list[LiveExitAuditRow] = []
    for e_key in ("SETTLED_WIN", "TAKE_PROFIT", "EARLY_EXIT", "SETTLED_LOSS"):
        ea = exit_agg.get(e_key)
        if not ea or ea["trades"] == 0:
            continue
        exits_out.append(
            LiveExitAuditRow(
                exit_kind=e_key,
                trades=ea["trades"],
                realized_pnl_usd=round(ea["pnl"], 2),
                avg_pnl_usd=round(ea["pnl"] / ea["trades"], 2),
            )
        )

    all_station_icaos = set(st_agg.keys()) | set(bench_by_station.keys())
    stations_out: list[LiveStationAlphaRow] = []
    for icao in all_station_icaos:
        sta = st_agg.get(icao, {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0})
        bm = bench_by_station.get(icao, {})
        city, seg = station_meta.get(icao, (icao, "UNKNOWN"))
        clvs = clv_by_station.get(icao, [])
        avg_clv = round(sum(clvs) / len(clvs), 4) if clvs else None
        tr = int(sta["trades"])
        rp = float(sta["pnl"])
        tier = _classify_alpha_tier(
            trades=tr,
            realized_pnl_usd=rp,
            dll_vs_market=bm.get("dll_vs_market"),
            eval_days=int(bm.get("eval_days", 0)),
        )
        stations_out.append(
            LiveStationAlphaRow(
                station_icao=icao,
                city=city,
                segment=seg,
                trades=tr,
                wins=int(sta["wins"]),
                losses=int(sta["losses"]),
                realized_wr=round(sta["wins"] / tr, 4) if tr else 0.0,
                realized_pnl_usd=round(rp, 2),
                pnl_per_trade_usd=round(rp / tr, 2) if tr else 0.0,
                avg_mk_clv_30m=avg_clv,
                eval_days=int(bm.get("eval_days", 0)),
                model_mae_c=bm.get("model_mae_c"),
                market_mae_c=bm.get("market_mae_c"),
                dll_vs_market=bm.get("dll_vs_market"),
                alpha_tier=tier,
            )
        )

    tier_rank = {"ALPHA": 0, "WATCH": 1, "DRAG": 2}
    stations_out.sort(
        key=lambda r: (
            tier_rank[r.alpha_tier],
            -r.realized_pnl_usd,
            -(r.dll_vs_market if r.dll_vs_market is not None else -99.0),
            r.station_icao,
        )
    )

    first_trade_dt = min(trade_timestamps) if trade_timestamps else None
    last_trade_dt = max(trade_timestamps) if trade_timestamps else None
    if first_trade_dt is not None:
        end_dt = max(now_utc, last_trade_dt) if (open_count > 0 and last_trade_dt is not None) else (last_trade_dt or now_utc)
        elapsed_hours = max(0.0, (end_dt - first_trade_dt).total_seconds() / 3600.0)
        trading_days = max(1, int(round(elapsed_hours / 24.0)))
    else:
        trading_days = 0

    return LiveBuyNoAuditReport(
        generated_at_utc=now_utc,
        model_version=resolved_mv,
        strategy_version=resolved_sv,
        filter_by_model=filter_by_model,
        include_market_benchmark=include_market_benchmark,
        first_trade_at_utc=first_trade_dt,
        last_trade_at_utc=last_trade_dt,
        trading_days=trading_days,
        total_closed_trades=total_closed,
        open_positions_count=open_count,
        wins=total_wins,
        losses=total_losses,
        realized_wr=round(total_wins / total_closed, 4) if total_closed else 0.0,
        total_realized_pnl_usd=round(total_realized, 2),
        total_unrealized_pnl_usd=round(total_upnl, 2),
        avg_mk_clv_30m=round(sum(all_clv_30m) / len(all_clv_30m), 4) if all_clv_30m else None,
        bands=bands_out,
        segments=segments_out,
        exits=exits_out,
        stations=stations_out,
    )
