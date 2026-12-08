"""Re-run one Experiment Replay window and print a per-position trade audit (entry/exit/settlement PnL).

Read-only against SQLite/Parquet: uses ``execute_replay_isolated`` (isolated in-memory DB).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ab_test_v6_1_2_strategy import build_v6_1_2_variants  # noqa: E402

from weather_quant.archive.parquet_store import ParquetArchiveStore  # noqa: E402
from weather_quant.replay.runner import (  # noqa: E402
    _resolve_winning_bucket_index,
    execute_replay_isolated,
    load_replay_archive_inputs,
)
from weather_quant.storage.database import Database  # noqa: E402


def _utc(raw: str) -> datetime:
    d = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)


async def main_async(args: argparse.Namespace) -> None:
    start, end = _utc(args.start_utc), _utc(args.end_utc)
    variants = {rec.strategy_version: rec for _, rec in build_v6_1_2_variants()}
    strat = variants[args.strategy]

    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        models = {m.model_version: m for m in await db.list_model_versions()}
        model_rec = models[args.model]
        events = await db.list_weather_events(active_only=False)
    finally:
        await db.close()
    ev_by_id = {e.event_id: e for e in events}
    event_ids = set(ev_by_id)

    store = ParquetArchiveStore(ROOT / "data" / "archive")
    book_scan, ens, metars, prior_e, prior_m, start_utc, resolved_end = load_replay_archive_inputs(
        archive_store=store,
        events=events,
        model_rec=model_rec,
        dataset_start_utc=start,
        dataset_end_utc=end,
        load_prior_history=True,
    )
    res = await execute_replay_isolated(
        events=events,
        model_rec=model_rec,
        strategy_rec=strat,
        ensembles=ens,
        metars=metars,
        dataset_start_utc=start_utc,
        dataset_end_utc=resolved_end,
        decision_times=None,
        strict_temporal=True,
        mos_model=None,
        recent_bias_by_station=None,
        prior_ensembles=prior_e,
        prior_metars=prior_m,
        progress_cb=None,
        prob_cache=None,
        book_scan=book_scan,
        book_chunk_iter_fn=lambda t: store.iter_orderbook_tick_chunks(
            ticks=t,
            file_ranges=book_scan.file_ranges,
            start_utc=start,
            end_utc=None,
            event_ids=event_ids or None,
        ),
    )
    s = res.summary
    print(f"\nSUMMARY {args.model} + {args.strategy}: trades={s.trade_count} PnL=${s.net_pnl_usd:+.2f}")

    groups: dict[tuple[str, str, str], list] = defaultdict(list)
    for t in res.trade_log:
        groups[(t.event_id, t.bucket_id, t.outcome_side)].append(t)

    print("\nPER-POSITION AUDIT (chronological by first fill)")
    print("station  date        bucket        side  buy_px  shares  mkr/tkr  exit                    settle  net_pnl")
    rows = []
    for (eid, bid, side), fills in groups.items():
        fills.sort(key=lambda f: f.filled_at_utc)
        ev = ev_by_id.get(eid)
        label = next((b.label for b in ev.buckets if b.bucket_id == bid), bid) if ev else bid
        buys = [f for f in fills if f.side == "BUY"]
        sells = [f for f in fills if f.side == "SELL"]
        buy_sh = sum(f.fill_shares for f in buys)
        buy_usd = sum(f.fill_usd for f in buys)
        fees = sum(f.fee_usd for f in fills)
        sell_sh = sum(f.fill_shares for f in sells)
        sell_usd = sum(f.fill_usd for f in sells)
        rem = max(0.0, buy_sh - sell_sh)
        settle_txt, settle_usd = "-", 0.0
        if rem > 1e-6 and ev is not None:
            win_idx = _resolve_winning_bucket_index(ev, metars, resolved_end)
            if win_idx is None:
                settle_txt = "OPEN"
            else:
                b_idx = next((i for i, b in enumerate(ev.buckets) if b.bucket_id == bid), -1)
                yes_wins = b_idx == win_idx
                wins = (yes_wins and side == "YES") or ((not yes_wins) and side == "NO")
                settle_usd = rem * (1.0 if wins else 0.0)
                settle_txt = "WIN" if wins else "LOSS"
        pnl = sell_usd + settle_usd - buy_usd - fees
        mk = "MAKER" if all(f.is_maker for f in buys) else "TAKER"
        exit_txt = (
            ", ".join(f"{f.fill_price:.2f}@{f.filled_at_utc:%H:%M}" for f in sells) if sells else "hold"
        )
        avg_px = buy_usd / buy_sh if buy_sh else 0.0
        first = buys[0].filled_at_utc if buys else fills[0].filled_at_utc
        local = ""
        if ev is not None:
            try:
                local = f"{first.astimezone(ZoneInfo(ev.station.timezone)):%d %H:%M}"
            except Exception:
                local = ""
        rows.append(
            (
                first,
                f"{(ev.station.icao if ev else '?'):7s}  {str(ev.local_date) if ev else '?'}  {label[:12]:12s}  {side:4s}  "
                f"{avg_px:6.3f}  {buy_sh:6.2f}  {mk:6s}  {exit_txt[:22]:22s}  {settle_txt:6s}  {pnl:+7.2f}  (entry local {local})",
            )
        )
    for _, line in sorted(rows, key=lambda x: x[0]):
        print(line)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="emos-phys-ai-v4.2")
    p.add_argument("--strategy", default="kelly-multi-strict-v6.1.2")
    p.add_argument("--start-utc", default="2026-12-02T11:30:53+00:00")
    p.add_argument("--end-utc", default="2026-12-04T11:30:53+00:00")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
